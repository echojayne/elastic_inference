"""Evaluate MatFormer subnet tradeoffs for one benchmark."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from .benchmarks import build_eval_loader, build_model_bundle, load_yaml, resolve_device, save_json, set_seed
from .core import active_ffn_dim, active_layers_from_multiplier, increasing_mix_schedule, matformer_context, uniform_tail_indices


@dataclass(frozen=True)
class EvalSpec:
    label: str
    width_multiplier: float
    depth_multiplier: float
    active_layer_indices: tuple[int, ...]
    layer_ffn_multipliers: tuple[float, ...] | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--split", default="")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--device", default="")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--latency-batch-size", type=int, default=0)
    parser.add_argument("--latency-warmup", type=int, default=-1)
    parser.add_argument("--latency-repeats", type=int, default=-1)
    return parser.parse_args()


def add_derived_metrics(metrics: dict[str, float]) -> dict[str, float]:
    out = dict(metrics)
    if "mse" in out and "mse_db" not in out:
        out["mse_db"] = 10.0 * float(np.log10(max(float(out["mse"]), 1e-30)))
    return out


def format_multiplier(value: float) -> str:
    text = f"{float(value):g}"
    return text.replace("0.333333", "0.333333").replace("0.166667", "0.166667")


def default_checkpoint(config: dict[str, Any]) -> Path | None:
    output_dir = config.get("training", {}).get("output_dir")
    if not output_dir:
        return None
    root = Path(output_dir)
    for name in ("matformer_best.pt", "matformer_last.pt"):
        candidate = root / name
        if candidate.exists():
            return candidate
    return None


def unwrap_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint does not contain a state dict")
    state: dict[str, torch.Tensor] = {}
    for key, value in checkpoint.items():
        if not torch.is_tensor(value):
            continue
        name = str(key)
        if name.startswith("module."):
            name = name.removeprefix("module.")
        state[name] = value
    return state


def load_checkpoint_if_requested(bundle, checkpoint_path: Path | None, *, device: torch.device) -> str:
    if checkpoint_path is None:
        return "original_initialization"
    if str(checkpoint_path) == "original":
        return "original_initialization"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = unwrap_state_dict(checkpoint)
    missing, unexpected = bundle.model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    bundle.model.to(device)
    return str(checkpoint_path)


def build_specs(config: dict[str, Any], total_layers: int) -> list[EvalSpec]:
    mat_cfg = config.get("matformer", {})
    widths = [float(value) for value in mat_cfg.get("eval_granularities", mat_cfg.get("granularities", [1.0, 0.75, 0.5, 0.25, 0.125]))]
    depths = [float(value) for value in mat_cfg.get("eval_depth_multipliers", [1.0])]
    specs: list[EvalSpec] = []
    for depth in depths:
        active_layers = active_layers_from_multiplier(total_layers, depth)
        active_indices = uniform_tail_indices(total_layers, active_layers)
        for width in widths:
            specs.append(
                EvalSpec(
                    label=f"w{format_multiplier(width)}_d{format_multiplier(depth)}",
                    width_multiplier=width,
                    depth_multiplier=depth,
                    active_layer_indices=active_indices,
                )
            )
    for item in mat_cfg.get("eval_mix_schedules", []):
        name = str(item.get("name", "")).strip()
        low = float(item["low"])
        high = float(item["high"])
        transition = float(item.get("transition_fraction", 0.5))
        depth = float(item.get("depth_multiplier", 1.0))
        if not name:
            name = f"mix{format_multiplier(low)}to{format_multiplier(high)}_t{format_multiplier(transition)}"
        active_layers = active_layers_from_multiplier(total_layers, depth)
        active_indices = uniform_tail_indices(total_layers, active_layers)
        specs.append(
            EvalSpec(
                label=name,
                width_multiplier=float("nan"),
                depth_multiplier=depth,
                active_layer_indices=active_indices,
                layer_ffn_multipliers=increasing_mix_schedule(
                    total_layers,
                    low=low,
                    high=high,
                    transition_fraction=transition,
                ),
            )
        )
    deduped: dict[str, EvalSpec] = {}
    for spec in specs:
        deduped[spec.label] = spec
    return list(deduped.values())


def _slice_value(value: Any, *, keep: int, batch_size: int) -> Any:
    if torch.is_tensor(value):
        if value.ndim > 0 and int(value.shape[0]) == int(batch_size):
            return value[:keep].contiguous()
        return value
    if isinstance(value, tuple):
        return tuple(_slice_value(item, keep=keep, batch_size=batch_size) for item in value)
    if isinstance(value, list):
        return [_slice_value(item, keep=keep, batch_size=batch_size) for item in value]
    if isinstance(value, dict):
        return {key: _slice_value(item, keep=keep, batch_size=batch_size) for key, item in value.items()}
    return value


def latency_batch(task_batch: dict[str, Any], *, callback: Any, keep: int) -> dict[str, Any]:
    batch_size = callback.batch_size(task_batch)
    keep = max(1, min(int(keep), int(batch_size)))
    return {
        "args": _slice_value(task_batch["args"], keep=keep, batch_size=batch_size),
        "kwargs": _slice_value(task_batch["kwargs"], keep=keep, batch_size=batch_size),
        "batch_size": keep,
    }


def evaluate_spec(bundle, loader, spec: EvalSpec, *, device: torch.device, latency_batch_size: int) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, Any]]]:
    bundle.model.eval()
    totals: dict[str, dict[str, float]] = {}
    counts: dict[str, int] = {}
    samples: dict[str, dict[str, Any]] = {}
    with torch.inference_mode():
        for batch_index, raw_batch in enumerate(loader, start=1):
            task_batches = bundle.callback.prepare_batches(
                raw_batch,
                device=device,
                epoch=0,
                batch_index=batch_index,
            )
            for task_batch in task_batches:
                task_name = str(task_batch.get("task", "all"))
                if task_name not in samples:
                    samples[task_name] = latency_batch(
                        task_batch,
                        callback=bundle.callback,
                        keep=latency_batch_size,
                    )
                with matformer_context(
                    ffn_multiplier=spec.width_multiplier if np.isfinite(spec.width_multiplier) else 1.0,
                    active_layer_indices=spec.active_layer_indices,
                    layer_ffn_multipliers=spec.layer_ffn_multipliers,
                ):
                    output = bundle.model(*task_batch["args"], **task_batch["kwargs"])
                metrics = add_derived_metrics(bundle.callback.metrics(output, task_batch))
                count = bundle.callback.batch_size(task_batch)
                counts[task_name] = counts.get(task_name, 0) + count
                bucket = totals.setdefault(task_name, {})
                for key, value in metrics.items():
                    bucket[key] = bucket.get(key, 0.0) + float(value) * count
    if not totals:
        raise RuntimeError("evaluation loader produced no batches")
    averaged = {
        task: {key: value / max(counts[task], 1) for key, value in metrics.items()}
        for task, metrics in totals.items()
    }
    return averaged, samples


def measure_latency_ms(bundle, sample: dict[str, Any], spec: EvalSpec, *, device: torch.device, warmup: int, repeats: int) -> float:
    bundle.model.eval()
    args = sample["args"]
    kwargs = sample["kwargs"]
    with torch.inference_mode():
        if device.type == "cuda":
            for _ in range(max(0, int(warmup))):
                with matformer_context(
                    ffn_multiplier=spec.width_multiplier if np.isfinite(spec.width_multiplier) else 1.0,
                    active_layer_indices=spec.active_layer_indices,
                    layer_ffn_multipliers=spec.layer_ffn_multipliers,
                ):
                    _ = bundle.model(*args, **kwargs)
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            timings: list[float] = []
            for _ in range(max(1, int(repeats))):
                start.record()
                with matformer_context(
                    ffn_multiplier=spec.width_multiplier if np.isfinite(spec.width_multiplier) else 1.0,
                    active_layer_indices=spec.active_layer_indices,
                    layer_ffn_multipliers=spec.layer_ffn_multipliers,
                ):
                    _ = bundle.model(*args, **kwargs)
                end.record()
                torch.cuda.synchronize(device)
                timings.append(float(start.elapsed_time(end)))
            return float(np.mean(timings))
        for _ in range(max(0, int(warmup))):
            with matformer_context(
                ffn_multiplier=spec.width_multiplier if np.isfinite(spec.width_multiplier) else 1.0,
                active_layer_indices=spec.active_layer_indices,
                layer_ffn_multipliers=spec.layer_ffn_multipliers,
            ):
                _ = bundle.model(*args, **kwargs)
        start_time = time.perf_counter()
        for _ in range(max(1, int(repeats))):
            with matformer_context(
                ffn_multiplier=spec.width_multiplier if np.isfinite(spec.width_multiplier) else 1.0,
                active_layer_indices=spec.active_layer_indices,
                layer_ffn_multipliers=spec.layer_ffn_multipliers,
            ):
                _ = bundle.model(*args, **kwargs)
        return float((time.perf_counter() - start_time) * 1000.0 / max(1, int(repeats)))


def layer_macs(seq_len: int, d_model: int, max_ffn_dim: int, multiplier: float) -> int:
    active_ffn = active_ffn_dim(max_ffn_dim, multiplier)
    qkv = 3 * int(seq_len) * int(d_model) * int(d_model)
    attn = 2 * int(seq_len) * int(seq_len) * int(d_model)
    proj = int(seq_len) * int(d_model) * int(d_model)
    ffn = 2 * int(seq_len) * int(d_model) * int(active_ffn)
    return int(qkv + attn + proj + ffn)


def multiplier_for_layer(spec: EvalSpec, layer_index: int) -> float:
    if spec.layer_ffn_multipliers is not None:
        return float(spec.layer_ffn_multipliers[int(layer_index)])
    return float(spec.width_multiplier)


def wifo_d1_kept_tokens(task: str, *, patch_size: int, t_patch_size: int) -> int:
    total_t = 24 // int(t_patch_size)
    total_h = 4 // int(patch_size)
    total_w = 128 // int(patch_size)
    if task == "temporal":
        return int(total_t * 0.5) * total_h * total_w
    if task == "fre":
        return total_t * total_h * int(total_w * 0.5)
    return int(total_t * total_h * total_w * 0.5)


def estimate_macs_g(bundle, spec: EvalSpec, *, task: str) -> tuple[float, dict[str, Any]]:
    metadata = bundle.metadata
    cost = bundle.cost
    kind = str(cost["kind"])
    total = 0
    if kind == "ammse":
        freq_layers = int(cost["frequency_layers"])
        for layer_index in spec.active_layer_indices:
            if int(layer_index) < freq_layers:
                seq_len = int(cost["pilot_subcarrier_tokens"])
                groups = int(cost["pilot_symbol_tokens"])
            else:
                seq_len = int(cost["pilot_symbol_tokens"])
                groups = int(cost["pilot_subcarrier_tokens"])
            total += groups * layer_macs(
                seq_len,
                metadata.d_model,
                metadata.max_ffn_dim,
                multiplier_for_layer(spec, layer_index),
            )
    elif kind == "wifo":
        seq_len = wifo_d1_kept_tokens(
            task,
            patch_size=int(cost["patch_size"]),
            t_patch_size=int(cost["t_patch_size"]),
        )
        for layer_index in spec.active_layer_indices:
            total += layer_macs(
                seq_len,
                metadata.d_model,
                metadata.max_ffn_dim,
                multiplier_for_layer(spec, layer_index),
            )
    else:
        if kind == "adafortitran":
            seq_len = int(cost["seq_len"])
            passes = int(cost.get("passes", 1))
        elif kind == "itransformer":
            seq_len = int(cost["num_regions"])
            passes = 1
        elif kind == "beamformer":
            seq_len = int(cost["latent_tokens"])
            passes = 1
        else:
            raise ValueError(f"unsupported cost kind: {kind}")
        for layer_index in spec.active_layer_indices:
            total += passes * layer_macs(
                seq_len,
                metadata.d_model,
                metadata.max_ffn_dim,
                multiplier_for_layer(spec, layer_index),
            )
    return float(total / 1e9), {
        "active_layers": len(spec.active_layer_indices),
        "active_layer_indices": list(spec.active_layer_indices),
        "active_ffn_dim": None
        if spec.layer_ffn_multipliers is not None
        else active_ffn_dim(metadata.max_ffn_dim, spec.width_multiplier),
        "layer_ffn_multipliers": list(spec.layer_ffn_multipliers) if spec.layer_ffn_multipliers is not None else None,
    }


def compute_pareto_front(df: pd.DataFrame, *, x_key: str, y_key: str) -> pd.DataFrame:
    ordered = df.sort_values([x_key, y_key, "label"], ascending=[True, True, True])
    selected: list[int] = []
    best = float("inf")
    for index, row in ordered.iterrows():
        value = float(row[y_key])
        if value < best - 1e-12:
            selected.append(index)
            best = value
    return ordered.loc[selected].copy()


def save_pareto(points: pd.DataFrame, path: Path) -> None:
    y_key = "nmse" if "nmse" in points.columns and points["benchmark"].eq("wifo").all() else "metric_value"
    group_cols = ["model", "display_label"]
    if "task" in points.columns:
        group_cols.append("task")
    rows = []
    for _, group in points.groupby(group_cols, dropna=False):
        for axis in ("latency_ms", "macs_g"):
            front = compute_pareto_front(group, x_key=axis, y_key=y_key)
            front["front_x"] = axis
            rows.append(front)
    if rows:
        pd.concat(rows, ignore_index=True, sort=False).to_csv(path, index=False)
    else:
        points.head(0).to_csv(path, index=False)


def main() -> int:
    args = parse_args()
    config = load_yaml(args.config)
    set_seed(int(config.get("training", {}).get("seed", 13)))

    eval_cfg = config.setdefault("evaluation", {})
    if args.output_dir:
        eval_cfg["output_dir"] = args.output_dir
    if args.split:
        eval_cfg["split"] = args.split
    if args.batch_size > 0:
        eval_cfg["batch_size"] = args.batch_size
    if args.num_workers >= 0:
        eval_cfg["num_workers"] = args.num_workers
    if args.device:
        eval_cfg["device"] = args.device
    if args.limit >= 0:
        eval_cfg["limit"] = args.limit
    if args.latency_batch_size > 0:
        eval_cfg["latency_batch_size"] = args.latency_batch_size
    if args.latency_warmup >= 0:
        eval_cfg["latency_warmup"] = args.latency_warmup
    if args.latency_repeats >= 0:
        eval_cfg["latency_repeats"] = args.latency_repeats

    default_asset_root = Path(
        os.environ.get("RAN_BENCHMARK_ASSET_ROOT")
        or os.environ.get("AI_RAN_BENCHMARK_ROOT", "${RAN_BENCHMARK_ASSET_ROOT}")
    )
    output_dir = Path(
        eval_cfg.get("output_dir", default_asset_root / "baselines/matformer/results" / str(config["benchmark"]))
    ).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(str(eval_cfg.get("device", config.get("training", {}).get("device", "auto"))))
    bundle = build_model_bundle(config)
    bundle.model.to(device)
    checkpoint_path: Path | None
    if args.checkpoint:
        checkpoint_path = None if args.checkpoint == "original" else Path(args.checkpoint).expanduser()
    else:
        checkpoint_path = default_checkpoint(config)
    checkpoint_source = load_checkpoint_if_requested(bundle, checkpoint_path, device=device)

    loader = build_eval_loader(
        config,
        split=str(eval_cfg.get("split", "test")),
        batch_size=int(eval_cfg.get("batch_size", config.get("training", {}).get("batch_size", 64))),
        num_workers=int(eval_cfg.get("num_workers", config.get("training", {}).get("num_workers", 0))),
        limit=int(eval_cfg.get("limit", 0)),
    )
    specs = build_specs(config, bundle.metadata.total_layers)
    rows: list[dict[str, Any]] = []
    latency_batch_size = int(eval_cfg.get("latency_batch_size", eval_cfg.get("batch_size", 64)))
    for spec in specs:
        metrics_by_task, samples_by_task = evaluate_spec(
            bundle,
            loader,
            spec,
            device=device,
            latency_batch_size=latency_batch_size,
        )
        for task_name, metrics in metrics_by_task.items():
            latency_ms = measure_latency_ms(
                bundle,
                samples_by_task[task_name],
                spec,
                device=device,
                warmup=int(eval_cfg.get("latency_warmup", 10)),
                repeats=int(eval_cfg.get("latency_repeats", 30)),
            )
            macs_g, cost_details = estimate_macs_g(bundle, spec, task=task_name)
            metric_value = float(metrics[bundle.metric_key])
            row: dict[str, Any] = {
                "benchmark": bundle.benchmark,
                "model": bundle.display_model,
                "task": task_name if task_name != "all" else "",
                "display_label": "MatFormer",
                "source_curve": "MatFormer nested FFN",
                "label": spec.label,
                "width_multiplier": spec.width_multiplier,
                "depth_multiplier": spec.depth_multiplier,
                "latency_ms": float(latency_ms),
                "macs_g": float(macs_g),
                "metric_value": metric_value,
                "metric_key": bundle.metric_key,
                "metric_label": bundle.metric_label,
                "eval_samples": int(samples_by_task[task_name]["batch_size"]),
                "cost_details": json.dumps(cost_details, sort_keys=True),
            }
            for key, value in metrics.items():
                row[key] = float(value)
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)

    points = pd.DataFrame(rows)
    if bundle.benchmark == "wifo":
        points["nmse"] = points["metric_value"]
    points_path = output_dir / "matformer_subnet_points.csv"
    pareto_path = output_dir / "matformer_pareto.csv"
    points.to_csv(points_path, index=False)
    save_pareto(points, pareto_path)
    save_json(
        output_dir / "metadata.json",
        {
            "config": str(Path(args.config).expanduser()),
            "checkpoint": checkpoint_source,
            "points_csv": str(points_path),
            "pareto_csv": str(pareto_path),
            "split": str(eval_cfg.get("split", "test")),
            "latency_batch_size": int(latency_batch_size),
            "latency_warmup": int(eval_cfg.get("latency_warmup", 10)),
            "latency_repeats": int(eval_cfg.get("latency_repeats", 30)),
            "lower_is_better": bool(bundle.lower_is_better),
        },
    )
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    raise SystemExit(main())
