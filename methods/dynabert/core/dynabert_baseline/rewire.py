"""Importance-based in-place rewiring for elastic Transformer blocks.

The local elastic adapters execute smaller widths by taking prefix attention
heads and prefix FFN neurons. Rewiring permutes full-size weights so that those
prefixes contain the highest-scoring heads/neurons while preserving the full
model function.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class RewireReport:
    mode: str
    blocks_seen: int
    attention_blocks_rewired: int
    ffn_blocks_rewired: int
    importance_batches: int = 0


def _block_list(model: nn.Module) -> list[nn.Module]:
    stack_handle = getattr(model, "stack_handle", None)
    if stack_handle is not None and getattr(stack_handle, "blocks", None) is not None:
        return list(stack_handle.blocks)
    blocks = getattr(model, "blocks", None)
    if blocks is not None:
        return list(blocks)
    return []


def _head_order_from_qkv(
    *,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    out_weight: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    head_dim = int(q_weight.shape[0] // num_heads)
    scores = []
    for head in range(num_heads):
        start = head * head_dim
        end = (head + 1) * head_dim
        score = (
            q_weight[start:end].norm(p=1)
            + k_weight[start:end].norm(p=1)
            + v_weight[start:end].norm(p=1)
            + out_weight[:, start:end].norm(p=1)
        )
        scores.append(score)
    return torch.stack(scores).argsort(descending=True)


def _expanded_head_index(order: torch.Tensor, *, head_dim: int) -> torch.Tensor:
    return (
        torch.arange(int(order.numel()) * head_dim, device=order.device)
        .reshape(int(order.numel()), head_dim)[order]
        .reshape(-1)
        .contiguous()
    )


@torch.no_grad()
def _rewire_torch_attention(mha: nn.MultiheadAttention, order: torch.Tensor | None = None) -> None:
    if not mha._qkv_same_embed_dim:
        return
    embed_dim = int(mha.embed_dim)
    num_heads = int(mha.num_heads)
    head_dim = embed_dim // num_heads
    q_weight, k_weight, v_weight = mha.in_proj_weight.detach().split(embed_dim, dim=0)
    if order is None:
        order = _head_order_from_qkv(
            q_weight=q_weight,
            k_weight=k_weight,
            v_weight=v_weight,
            out_weight=mha.out_proj.weight.detach(),
            num_heads=num_heads,
        )
    order = order.to(mha.in_proj_weight.device)
    index = _expanded_head_index(order, head_dim=head_dim)

    reordered_weight = torch.cat(
        [
            q_weight.index_select(0, index),
            k_weight.index_select(0, index),
            v_weight.index_select(0, index),
        ],
        dim=0,
    )
    mha.in_proj_weight.copy_(reordered_weight)
    if mha.in_proj_bias is not None:
        q_bias, k_bias, v_bias = mha.in_proj_bias.detach().split(embed_dim, dim=0)
        mha.in_proj_bias.copy_(
            torch.cat(
                [
                    q_bias.index_select(0, index),
                    k_bias.index_select(0, index),
                    v_bias.index_select(0, index),
                ],
                dim=0,
            )
        )
    mha.out_proj.weight.copy_(mha.out_proj.weight.detach().index_select(1, index))


@torch.no_grad()
def _rewire_qkv_attention(attn: nn.Module, order: torch.Tensor | None = None) -> None:
    num_heads = int(attn.num_heads)
    head_dim = int(attn.q.out_features // num_heads)
    if order is None:
        order = _head_order_from_qkv(
            q_weight=attn.q.weight.detach(),
            k_weight=attn.k.weight.detach(),
            v_weight=attn.v.weight.detach(),
            out_weight=attn.proj.weight.detach(),
            num_heads=num_heads,
        )
    order = order.to(attn.q.weight.device)
    index = _expanded_head_index(order, head_dim=head_dim)
    for name in ("q", "k", "v"):
        linear = getattr(attn, name)
        linear.weight.copy_(linear.weight.detach().index_select(0, index))
        if linear.bias is not None:
            linear.bias.copy_(linear.bias.detach().index_select(0, index))
    attn.proj.weight.copy_(attn.proj.weight.detach().index_select(1, index))


@torch.no_grad()
def _rewire_perceiver_attention(attn: nn.Module, order: torch.Tensor | None = None) -> None:
    num_heads = int(attn.heads)
    head_dim = int(attn.to_q.out_features // num_heads)
    k_weight, v_weight = attn.to_kv.weight.detach().chunk(2, dim=0)
    if order is None:
        order = _head_order_from_qkv(
            q_weight=attn.to_q.weight.detach(),
            k_weight=k_weight,
            v_weight=v_weight,
            out_weight=attn.to_out.weight.detach(),
            num_heads=num_heads,
        )
    order = order.to(attn.to_q.weight.device)
    index = _expanded_head_index(order, head_dim=head_dim)
    attn.to_q.weight.copy_(attn.to_q.weight.detach().index_select(0, index))
    if attn.to_q.bias is not None:
        attn.to_q.bias.copy_(attn.to_q.bias.detach().index_select(0, index))
    attn.to_kv.weight.copy_(
        torch.cat(
            (
                k_weight.to(attn.to_kv.weight.device).index_select(0, index),
                v_weight.to(attn.to_kv.weight.device).index_select(0, index),
            ),
            dim=0,
        )
    )
    attn.to_out.weight.copy_(attn.to_out.weight.detach().index_select(1, index))


@torch.no_grad()
def _rewire_ffn(fc1: nn.Linear, fc2: nn.Linear, order: torch.Tensor | None = None) -> None:
    if order is None:
        scores = fc1.weight.detach().norm(p=1, dim=1) + fc2.weight.detach().norm(p=1, dim=0)
        if fc1.bias is not None:
            scores = scores + fc1.bias.detach().abs()
        order = scores.argsort(descending=True)
    order = order.to(fc1.weight.device)
    fc1.weight.copy_(fc1.weight.detach().index_select(0, order))
    if fc1.bias is not None:
        fc1.bias.copy_(fc1.bias.detach().index_select(0, order))
    fc2.weight.copy_(fc2.weight.detach().index_select(1, order))


@torch.no_grad()
def _rewire_geglu_ffn(fc1: nn.Linear, fc2: nn.Linear, order: torch.Tensor | None = None) -> None:
    value_weight, gate_weight = fc1.weight.detach().chunk(2, dim=0)
    value_bias = gate_bias = None
    if fc1.bias is not None:
        value_bias, gate_bias = fc1.bias.detach().chunk(2, dim=0)
    if order is None:
        scores = (
            value_weight.norm(p=1, dim=1)
            + gate_weight.norm(p=1, dim=1)
            + fc2.weight.detach().norm(p=1, dim=0)
        )
        if value_bias is not None and gate_bias is not None:
            scores = scores + value_bias.abs() + gate_bias.abs()
        order = scores.argsort(descending=True)
    order = order.to(fc1.weight.device)
    fc1.weight.copy_(
        torch.cat(
            (
                value_weight.to(fc1.weight.device).index_select(0, order),
                gate_weight.to(fc1.weight.device).index_select(0, order),
            ),
            dim=0,
        )
    )
    if fc1.bias is not None and value_bias is not None and gate_bias is not None:
        fc1.bias.copy_(
            torch.cat(
                (
                    value_bias.to(fc1.bias.device).index_select(0, order),
                    gate_bias.to(fc1.bias.device).index_select(0, order),
                ),
                dim=0,
            )
        )
    fc2.weight.copy_(fc2.weight.detach().index_select(1, order))


def _ffn_taylor_importance(block: nn.Module) -> torch.Tensor | None:
    if hasattr(block, "linear1") and hasattr(block, "linear2"):
        fc1, fc2 = block.linear1, block.linear2
        if fc1.weight.grad is None or fc2.weight.grad is None:
            return None
        incoming = (fc1.weight * fc1.weight.grad).sum(dim=1)
        if fc1.bias is not None and fc1.bias.grad is not None:
            incoming = incoming + fc1.bias * fc1.bias.grad
        outgoing = (fc2.weight * fc2.weight.grad).sum(dim=0)
        return incoming.abs() + outgoing.abs()

    if hasattr(block, "fc1") and hasattr(block, "fc2"):
        fc1, fc2 = block.fc1, block.fc2
        if fc1.weight.grad is None or fc2.weight.grad is None:
            return None
        if int(fc1.out_features) == 2 * int(fc2.in_features):
            value_weight, gate_weight = fc1.weight.chunk(2, dim=0)
            value_grad, gate_grad = fc1.weight.grad.chunk(2, dim=0)
            incoming = (value_weight * value_grad).sum(dim=1) + (gate_weight * gate_grad).sum(dim=1)
            if fc1.bias is not None and fc1.bias.grad is not None:
                value_bias, gate_bias = fc1.bias.chunk(2, dim=0)
                value_bias_grad, gate_bias_grad = fc1.bias.grad.chunk(2, dim=0)
                incoming = incoming + value_bias * value_bias_grad + gate_bias * gate_bias_grad
            outgoing = (fc2.weight * fc2.weight.grad).sum(dim=0)
            return incoming.abs() + outgoing.abs()

    if hasattr(block, "mlp") and hasattr(block.mlp, "fc1") and hasattr(block.mlp, "fc2"):
        proxy = type("_FFNProxy", (), {"linear1": block.mlp.fc1, "linear2": block.mlp.fc2})()
        return _ffn_taylor_importance(proxy)
    return None


def _compute_gradient_importance(
    model: nn.Module,
    *,
    callback: Any,
    loader: Any,
    device: torch.device,
    max_batches: int,
) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None], int]:
    blocks = _block_list(model)
    head_masks: list[torch.Tensor | None] = []
    head_importance: list[torch.Tensor | None] = []
    neuron_importance: list[torch.Tensor | None] = []
    for block in blocks:
        max_heads = int(getattr(block, "max_num_heads", 0))
        if max_heads > 0:
            mask = torch.ones(max_heads, device=device, requires_grad=True)
            setattr(block, "_dynabert_head_mask", mask)
            head_masks.append(mask)
            head_importance.append(torch.zeros_like(mask))
        else:
            head_masks.append(None)
            head_importance.append(None)
        max_ffn = int(getattr(block, "max_ffn_dim", 0))
        neuron_importance.append(
            torch.zeros(max_ffn, device=device) if max_ffn > 0 else None
        )

    model.to(device)
    model.eval()
    batches = 0
    try:
        for raw_batch in loader:
            if max_batches > 0 and batches >= max_batches:
                break
            model.zero_grad(set_to_none=True)
            for mask in head_masks:
                if mask is not None:
                    mask.grad = None
            batch = callback.prepare_batch(raw_batch, device)
            result = model(
                *batch["model_args"],
                width_multiplier=1.0,
                depth_multiplier=1.0,
                return_encoder_state=False,
                trace_blocks=False,
                **batch["model_kwargs"],
            )
            loss = callback.compute_supervised_loss(result, batch)
            loss.backward()
            for index, (mask, current_head) in enumerate(zip(head_masks, head_importance)):
                if mask is not None and mask.grad is not None and current_head is not None:
                    head_importance[index] = current_head + mask.grad.detach().abs()
                current_neuron = neuron_importance[index]
                batch_neuron = _ffn_taylor_importance(blocks[index])
                if current_neuron is not None and batch_neuron is not None:
                    neuron_importance[index] = current_neuron + batch_neuron.detach()
            batches += 1
    finally:
        model.zero_grad(set_to_none=True)
        for block in blocks:
            if hasattr(block, "_dynabert_head_mask"):
                delattr(block, "_dynabert_head_mask")
    return head_importance, neuron_importance, batches


def rewire_model_in_place(
    model: nn.Module,
    *,
    mode: str = "norm",
    callback: Any | None = None,
    loader: Any | None = None,
    device: torch.device | str = "cpu",
    max_batches: int = 0,
) -> RewireReport:
    mode = str(mode).strip().lower()
    blocks = _block_list(model)
    if mode in {"", "none", "off", "false"}:
        return RewireReport(mode="none", blocks_seen=len(blocks), attention_blocks_rewired=0, ffn_blocks_rewired=0)
    if mode not in {"norm", "gradient"}:
        raise ValueError("rewire mode must be one of: none, norm, gradient")

    head_importance: list[torch.Tensor | None] = [None] * len(blocks)
    neuron_importance: list[torch.Tensor | None] = [None] * len(blocks)
    importance_batches = 0
    if mode == "gradient":
        if callback is None or loader is None:
            raise ValueError("gradient rewiring requires callback and development loader")
        head_importance, neuron_importance, importance_batches = _compute_gradient_importance(
            model,
            callback=callback,
            loader=loader,
            device=torch.device(device),
            max_batches=max(0, int(max_batches)),
        )

    attention_count = 0
    ffn_count = 0
    for index, block in enumerate(blocks):
        head_order = (
            head_importance[index].argsort(descending=True)
            if head_importance[index] is not None
            else None
        )
        neuron_order = (
            neuron_importance[index].argsort(descending=True)
            if neuron_importance[index] is not None
            else None
        )
        if hasattr(block, "self_attn") and isinstance(block.self_attn, nn.MultiheadAttention):
            _rewire_torch_attention(block.self_attn, head_order)
            attention_count += 1
        elif hasattr(block, "attn") and all(hasattr(block.attn, name) for name in ("q", "k", "v", "proj")):
            _rewire_qkv_attention(block.attn, head_order)
            attention_count += 1
        elif hasattr(block, "attention") and all(hasattr(block.attention, name) for name in ("to_q", "to_kv", "to_out", "heads")):
            _rewire_perceiver_attention(block.attention, head_order)
            attention_count += 1

        if hasattr(block, "linear1") and hasattr(block, "linear2"):
            _rewire_ffn(block.linear1, block.linear2, neuron_order)
            ffn_count += 1
        elif hasattr(block, "fc1") and hasattr(block, "fc2") and int(block.fc1.out_features) == 2 * int(block.fc2.in_features):
            _rewire_geglu_ffn(block.fc1, block.fc2, neuron_order)
            ffn_count += 1
        elif hasattr(block, "mlp") and hasattr(block.mlp, "fc1") and hasattr(block.mlp, "fc2"):
            _rewire_ffn(block.mlp.fc1, block.mlp.fc2, neuron_order)
            ffn_count += 1

    return RewireReport(
        mode=mode,
        blocks_seen=len(blocks),
        attention_blocks_rewired=attention_count,
        ffn_blocks_rewired=ffn_count,
        importance_batches=importance_batches,
    )
