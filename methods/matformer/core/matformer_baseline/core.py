"""Core MatFormer nested-FFN layers.

The MatFormer paper's main variant keeps the Transformer hidden size and
attention fixed, and introduces matryoshka structure only in the FFN hidden
neurons. These helpers replace FFN blocks with prefix-sliced versions while
leaving the rest of each benchmark backbone intact.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class MatFormerMetadata:
    """Static metadata for a patched MatFormer stack."""

    family: str
    total_layers: int
    max_ffn_dim: int
    d_model: int
    num_heads: int


@dataclass
class MatFormerRuntime:
    """Execution-time subnet choice."""

    ffn_multiplier: float = 1.0
    active_layer_indices: tuple[int, ...] | None = None
    layer_ffn_multipliers: tuple[float, ...] | None = None
    return_encoder_state: bool = False
    last_encoder_state: torch.Tensor | None = None


_CURRENT_RUNTIME: ContextVar[MatFormerRuntime | None] = ContextVar(
    "matformer_baseline_runtime",
    default=None,
)


def get_runtime() -> MatFormerRuntime | None:
    return _CURRENT_RUNTIME.get()


@contextmanager
def matformer_context(
    *,
    ffn_multiplier: float = 1.0,
    active_layer_indices: Iterable[int] | None = None,
    layer_ffn_multipliers: Iterable[float] | None = None,
    return_encoder_state: bool = False,
):
    """Temporarily set the active MatFormer subnet."""

    state = MatFormerRuntime(
        ffn_multiplier=float(ffn_multiplier),
        active_layer_indices=None
        if active_layer_indices is None
        else tuple(int(index) for index in active_layer_indices),
        layer_ffn_multipliers=None
        if layer_ffn_multipliers is None
        else tuple(float(value) for value in layer_ffn_multipliers),
        return_encoder_state=bool(return_encoder_state),
    )
    token = _CURRENT_RUNTIME.set(state)
    try:
        yield state
    finally:
        _CURRENT_RUNTIME.reset(token)


def clamp_multiplier(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def active_ffn_dim(max_ffn_dim: int, multiplier: float) -> int:
    return max(1, min(int(max_ffn_dim), int(round(int(max_ffn_dim) * clamp_multiplier(multiplier)))))


def active_layers_from_multiplier(total_layers: int, depth_multiplier: float) -> int:
    return max(1, min(int(total_layers), int(round(int(total_layers) * float(depth_multiplier)))))


def uniform_tail_indices(total_layers: int, active_layers: int) -> tuple[int, ...]:
    """Match the existing StruJEPA depth-grid convention."""

    total_layers = int(total_layers)
    active_layers = max(1, min(total_layers, int(active_layers)))
    if active_layers >= total_layers:
        return tuple(range(total_layers))
    return tuple(
        max(0, math.floor((layer_idx + 1) * total_layers / active_layers) - 1)
        for layer_idx in range(active_layers)
    )


def increasing_mix_schedule(
    total_layers: int,
    *,
    low: float,
    high: float,
    transition_fraction: float,
) -> tuple[float, ...]:
    """A simple Mix'n'Match schedule: smaller FFNs early, larger FFNs later."""

    total_layers = int(total_layers)
    split = max(0, min(total_layers, int(round(total_layers * float(transition_fraction)))))
    return tuple([float(low)] * split + [float(high)] * (total_layers - split))


def nested_ffn_forward(
    x: torch.Tensor,
    *,
    fc1: nn.Linear,
    fc2: nn.Linear,
    activation,
    dropout1: nn.Module,
    active_dim: int,
    norm: nn.Module | None = None,
    dropout2: nn.Module | None = None,
) -> torch.Tensor:
    hidden = F.linear(
        x,
        fc1.weight[:active_dim, :],
        None if fc1.bias is None else fc1.bias[:active_dim],
    )
    hidden = activation(hidden)
    hidden = dropout1(hidden)
    if norm is not None:
        hidden = norm(hidden)
    output = F.linear(
        hidden,
        fc2.weight[:, :active_dim],
        fc2.bias,
    )
    if dropout2 is not None:
        output = dropout2(output)
    return output


class MatFormerTransformerEncoderLayer(nn.Module):
    """Wrapper for ``torch.nn.TransformerEncoderLayer`` with nested FFN only."""

    def __init__(self, layer: nn.TransformerEncoderLayer, *, layer_index: int, total_layers: int) -> None:
        super().__init__()
        if not isinstance(layer.self_attn, nn.MultiheadAttention):
            raise TypeError("MatFormer torch adapter requires MultiheadAttention")
        self.layer_index = int(layer_index)
        self.total_layers = int(total_layers)
        self.self_attn = layer.self_attn
        self.linear1 = layer.linear1
        self.dropout = layer.dropout
        self.linear2 = layer.linear2
        self.norm1 = layer.norm1
        self.norm2 = layer.norm2
        self.dropout1 = layer.dropout1
        self.dropout2 = layer.dropout2
        self.activation = layer.activation
        self.norm_first = bool(layer.norm_first)

    @property
    def max_ffn_dim(self) -> int:
        return int(self.linear1.out_features)

    @property
    def d_model(self) -> int:
        return int(self.linear1.in_features)

    @property
    def num_heads(self) -> int:
        return int(self.self_attn.num_heads)

    def _is_active(self, runtime: MatFormerRuntime | None) -> bool:
        if runtime is None or runtime.active_layer_indices is None:
            return True
        return self.layer_index in runtime.active_layer_indices

    def _multiplier(self, runtime: MatFormerRuntime | None) -> float:
        if runtime is None:
            return 1.0
        if runtime.layer_ffn_multipliers is not None:
            if self.layer_index >= len(runtime.layer_ffn_multipliers):
                raise ValueError("layer_ffn_multipliers shorter than patched stack")
            return float(runtime.layer_ffn_multipliers[self.layer_index])
        return float(runtime.ffn_multiplier)

    def _sa_block(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        output = self.self_attn(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            is_causal=is_causal,
        )[0]
        return self.dropout1(output)

    def _ff_block(self, x: torch.Tensor, runtime: MatFormerRuntime | None) -> torch.Tensor:
        active_dim = active_ffn_dim(self.max_ffn_dim, self._multiplier(runtime))
        return self.dropout2(
            nested_ffn_forward(
                x,
                fc1=self.linear1,
                fc2=self.linear2,
                activation=self.activation,
                dropout1=self.dropout,
                active_dim=active_dim,
            )
        )

    def forward(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        runtime = get_runtime()
        if not self._is_active(runtime):
            return src
        x = src
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask, is_causal)
            x = x + self._ff_block(self.norm2(x), runtime)
        else:
            x = self.norm1(x + self._sa_block(x, src_mask, src_key_padding_mask, is_causal))
            x = self.norm2(x + self._ff_block(x, runtime))
        if runtime is not None and runtime.return_encoder_state:
            runtime.last_encoder_state = x
        return x


class NestedTimmMlp(nn.Module):
    """Wrapper for timm Mlp modules used by WiFo blocks."""

    def __init__(self, mlp: nn.Module, *, layer_index: int, total_layers: int) -> None:
        super().__init__()
        for name in ("fc1", "act", "drop1", "fc2", "drop2"):
            if not hasattr(mlp, name):
                raise TypeError(f"timm Mlp wrapper expected attribute {name}")
        self.layer_index = int(layer_index)
        self.total_layers = int(total_layers)
        self.fc1 = mlp.fc1
        self.act = mlp.act
        self.drop1 = mlp.drop1
        self.norm = getattr(mlp, "norm", nn.Identity())
        self.fc2 = mlp.fc2
        self.drop2 = mlp.drop2

    @property
    def max_ffn_dim(self) -> int:
        return int(self.fc1.out_features)

    def _is_active(self, runtime: MatFormerRuntime | None) -> bool:
        if runtime is None or runtime.active_layer_indices is None:
            return True
        return self.layer_index in runtime.active_layer_indices

    def _multiplier(self, runtime: MatFormerRuntime | None) -> float:
        if runtime is None:
            return 1.0
        if runtime.layer_ffn_multipliers is not None:
            if self.layer_index >= len(runtime.layer_ffn_multipliers):
                raise ValueError("layer_ffn_multipliers shorter than patched stack")
            return float(runtime.layer_ffn_multipliers[self.layer_index])
        return float(runtime.ffn_multiplier)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        runtime = get_runtime()
        active_dim = active_ffn_dim(self.max_ffn_dim, self._multiplier(runtime))
        return nested_ffn_forward(
            x,
            fc1=self.fc1,
            fc2=self.fc2,
            activation=self.act,
            dropout1=self.drop1,
            norm=self.norm,
            dropout2=self.drop2,
            active_dim=active_dim,
        )


def nested_geglu_forward(
    x: torch.Tensor,
    *,
    fc1: nn.Linear,
    fc2: nn.Linear,
    active_dim: int,
) -> torch.Tensor:
    value_weight, gate_weight = fc1.weight.chunk(2, dim=0)
    value_bias = gate_bias = None
    if fc1.bias is not None:
        value_bias, gate_bias = fc1.bias.chunk(2, dim=0)
    values = F.linear(
        x,
        value_weight[:active_dim, :],
        None if value_bias is None else value_bias[:active_dim],
    )
    gates = F.linear(
        x,
        gate_weight[:active_dim, :],
        None if gate_bias is None else gate_bias[:active_dim],
    )
    hidden = values * F.gelu(gates)
    return F.linear(hidden, fc2.weight[:, :active_dim], fc2.bias)


class MatFormerPerceiverIOLatentBlock(nn.Module):
    """PerceiverIO latent block with full attention and nested GEGLU FFN."""

    def __init__(self, block: nn.Module, *, layer_index: int, total_layers: int) -> None:
        super().__init__()
        if not isinstance(block, nn.ModuleList) or len(block) != 2:
            raise TypeError("PerceiverIO latent layer must be ModuleList([attn, ffn])")
        self.layer_index = int(layer_index)
        self.total_layers = int(total_layers)
        self.attention_prenorm = block[0]
        self.ffn_prenorm = block[1]
        self.feedforward = getattr(self.ffn_prenorm, "fn", None)
        if self.feedforward is None or not hasattr(self.feedforward, "net"):
            raise TypeError("PerceiverIO FFN must expose .fn.net")
        net = self.feedforward.net
        if not isinstance(net, nn.Sequential) or len(net) < 3:
            raise TypeError("PerceiverIO FFN must be Sequential(Linear, GEGLU, Linear)")
        self.fc1 = net[0]
        self.fc2 = net[2]
        if not isinstance(self.fc1, nn.Linear) or not isinstance(self.fc2, nn.Linear):
            raise TypeError("PerceiverIO FFN linears are not nn.Linear")
        if int(self.fc1.out_features) != 2 * int(self.fc2.in_features):
            raise ValueError("PerceiverIO GEGLU fc1 rows must equal 2 * fc2 input width")
        attention = getattr(self.attention_prenorm, "fn", None)
        if attention is None or not all(hasattr(attention, name) for name in ("to_q", "to_kv", "to_out", "heads")):
            raise TypeError("PerceiverIO attention must expose to_q, to_kv, to_out, and heads")
        self.attention = attention

    def __iter__(self):
        yield self._attention_residual_forward
        yield self._ffn_residual_forward

    @property
    def max_ffn_dim(self) -> int:
        return int(self.fc2.in_features)

    @property
    def d_model(self) -> int:
        return int(self.fc1.in_features)

    @property
    def num_heads(self) -> int:
        return int(self.attention.heads)

    def _is_active(self, runtime: MatFormerRuntime | None) -> bool:
        if runtime is None or runtime.active_layer_indices is None:
            return True
        return self.layer_index in runtime.active_layer_indices

    def _multiplier(self, runtime: MatFormerRuntime | None) -> float:
        if runtime is None:
            return 1.0
        if runtime.layer_ffn_multipliers is not None:
            if self.layer_index >= len(runtime.layer_ffn_multipliers):
                raise ValueError("layer_ffn_multipliers shorter than patched stack")
            return float(runtime.layer_ffn_multipliers[self.layer_index])
        return float(runtime.ffn_multiplier)

    def _attention_residual_forward(self, x: torch.Tensor) -> torch.Tensor:
        runtime = get_runtime()
        if not self._is_active(runtime):
            return torch.zeros_like(x)
        return self.attention_prenorm(x)

    def _ffn_residual_forward(self, x: torch.Tensor) -> torch.Tensor:
        runtime = get_runtime()
        if not self._is_active(runtime):
            return torch.zeros_like(x)
        active_dim = active_ffn_dim(self.max_ffn_dim, self._multiplier(runtime))
        residual = nested_geglu_forward(
            self.ffn_prenorm.norm(x),
            fc1=self.fc1,
            fc2=self.fc2,
            active_dim=active_dim,
        )
        if runtime is not None and runtime.return_encoder_state:
            runtime.last_encoder_state = x + residual
        return residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self._attention_residual_forward(x)
        x = x + self._ffn_residual_forward(x)
        return x


def resolve_module(root: nn.Module, dotted_path: str) -> nn.Module:
    target: nn.Module = root
    if not dotted_path:
        return target
    for part in dotted_path.split("."):
        if part.isdigit() and isinstance(target, (nn.Sequential, nn.ModuleList)):
            target = target[int(part)]
        else:
            target = getattr(target, part)
    return target


def patch_torch_encoder_stack(
    model: nn.Module,
    stack_path: str,
    *,
    layer_offset: int = 0,
    total_layers_override: int | None = None,
) -> MatFormerMetadata:
    """Patch a ``TransformerEncoder`` or ``ModuleList`` stack in-place."""

    target = resolve_module(model, stack_path)
    if isinstance(target, nn.TransformerEncoder):
        layers = target.layers
    elif isinstance(target, nn.ModuleList):
        layers = target
    else:
        raise TypeError(f"unsupported torch encoder stack at {stack_path}: {type(target)!r}")
    stack_layers = len(layers)
    if stack_layers <= 0:
        raise ValueError(f"empty encoder stack at {stack_path}")
    total_layers = int(total_layers_override or stack_layers)
    patched = []
    for index, layer in enumerate(list(layers)):
        if isinstance(layer, MatFormerTransformerEncoderLayer):
            wrapped = layer
        elif isinstance(layer, nn.TransformerEncoderLayer):
            wrapped = MatFormerTransformerEncoderLayer(
                layer,
                layer_index=int(layer_offset) + index,
                total_layers=total_layers,
            )
        else:
            raise TypeError(f"expected TransformerEncoderLayer in {stack_path}, got {type(layer)!r}")
        layers[index] = wrapped
        patched.append(wrapped)
    return MatFormerMetadata(
        family="torch_encoder_matformer",
        total_layers=total_layers,
        max_ffn_dim=int(patched[0].max_ffn_dim),
        d_model=int(patched[0].d_model),
        num_heads=int(patched[0].num_heads),
    )


def patch_timm_mlp_stack(model: nn.Module, stack_path: str) -> MatFormerMetadata:
    """Patch WiFo-style blocks with timm MLPs in-place."""

    target = resolve_module(model, stack_path)
    if not isinstance(target, nn.ModuleList):
        raise TypeError(f"unsupported WiFo block stack at {stack_path}: {type(target)!r}")
    total_layers = len(target)
    if total_layers <= 0:
        raise ValueError(f"empty WiFo block stack at {stack_path}")
    max_ffn = 0
    d_model = 0
    num_heads = int(getattr(model, "num_heads", 1))
    for index, block in enumerate(target):
        if not hasattr(block, "mlp"):
            raise TypeError(f"block {index} in {stack_path} has no mlp attribute")
        if not isinstance(block.mlp, NestedTimmMlp):
            block.mlp = NestedTimmMlp(block.mlp, layer_index=index, total_layers=total_layers)
        max_ffn = int(block.mlp.max_ffn_dim)
        if hasattr(block, "attn") and hasattr(block.attn, "q"):
            d_model = int(block.attn.q.in_features)
    return MatFormerMetadata(
        family="wifo_vit_matformer",
        total_layers=total_layers,
        max_ffn_dim=max_ffn,
        d_model=d_model,
        num_heads=num_heads,
    )


def patch_perceiver_io_latent_stack(model: nn.Module, stack_path: str) -> MatFormerMetadata:
    """Patch BeamFormer PerceiverIO latent layers with nested FFNs."""

    target = resolve_module(model, stack_path)
    if not isinstance(target, nn.ModuleList):
        raise TypeError(f"unsupported PerceiverIO latent stack at {stack_path}: {type(target)!r}")
    total_layers = len(target)
    if total_layers <= 0:
        raise ValueError(f"empty PerceiverIO latent stack at {stack_path}")
    patched: list[MatFormerPerceiverIOLatentBlock] = []
    for index, layer in enumerate(list(target)):
        if isinstance(layer, MatFormerPerceiverIOLatentBlock):
            wrapped = layer
        else:
            wrapped = MatFormerPerceiverIOLatentBlock(layer, layer_index=index, total_layers=total_layers)
        target[index] = wrapped
        patched.append(wrapped)
    return MatFormerMetadata(
        family="beamformer_perceiver_io_matformer",
        total_layers=total_layers,
        max_ffn_dim=int(patched[0].max_ffn_dim),
        d_model=int(patched[0].d_model),
        num_heads=int(patched[0].num_heads),
    )
