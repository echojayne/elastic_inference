#!/usr/bin/env python
"""Evaluate OFA checkpoints and emit selected-ablation compatible CSVs."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import torch

BASELINE_ROOT = Path(__file__).resolve().parents[1]
asset_root = os.environ.get("RAN_BENCHMARK_ASSET_ROOT") or os.environ.get("AI_RAN_BENCHMARK_ROOT")
if asset_root:
    os.environ.setdefault("RAN_BENCHMARK_ASSET_ROOT", asset_root)
    os.environ.setdefault("AI_RAN_BENCHMARK_ROOT", asset_root)
_PYTHONPATH_ROOTS = [BASELINE_ROOT / "core", BASELINE_ROOT / "train"]
if os.environ.get("STRUJEPA_ROOT"):
    _PYTHONPATH_ROOTS.append(Path(os.environ["STRUJEPA_ROOT"]).expanduser())
for path in _PYTHONPATH_ROOTS:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from elastic_method.core.subnet import dedupe_subnets  # noqa: E402
from train_ofa import build_task, load_yaml, resolve_device, set_seed  # noqa: E402


SELECTED_SOURCE = Path(
    os.environ.get("SELECTED_ABLATION_SOURCE_ROOT", "${EXPERIMENT_ROOT}/selected_ablation_clean_plots_20260517")
)
PREFIX_BY_TASK = {
    "adafortitran": "adafortitran",
    "ammse": "ammse",
    "itransformer": "itransformer",
    "wifo": "wifo",
}
MODEL_NAME_BY_TASK = {
    "adafortitran": "AdaFortiTran",
    "ammse": "A-MMSE",
    "itransformer": "iTransformer",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--checkpoint-kind", default="last", choices=("last", "best"))
    parser.add_argument("--selected-source-dir", default=str(SELECTED_SOURCE))
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=-1)
    parser.add_argument("--device", default="")
    return parser.parse_args()


def format_subnet(width: float, depth: float) -> str:
    return f"w{width:g}_d{depth:g}"


def load_model_state(model: torch.nn.Module, checkpoint_path: Path) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else None
    if not isinstance(state_dict, dict):
        raise KeyError(f"checkpoint does not contain model_state_dict: {checkpoint_path}")
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return checkpoint


def build_eval_loader(
    config: dict[str, Any],
    *,
    task: str,
    split: str,
    batch_size: int,
    num_workers: int,
    limit: int,
) -> Any:
    if task in {"adafortitran", "ammse"}:
        from integrations.channel_estimation.strujepa import ensure_benchmark_source_path

        ensure_benchmark_source_path()
        data_config = load_yaml(config["data_config"])
        if task == "ammse":
            from channel_estimation.data import build_ammse_dataloader  # type: ignore

            return build_ammse_dataloader(
                data_config,
                split=split,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                limit=limit,
            )
        from channel_estimation.data import build_split_dataloader  # type: ignore

        return build_split_dataloader(
            data_config,
            split=split,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            limit=limit,
            normalize_inputs=bool(config.get("evaluation", {}).get("normalize_inputs", config.get("training", {}).get("normalize_inputs", True))),
        )
    if task == "itransformer":
        from integrations.traffic_forecasting.strujepa import ensure_benchmark_source_path

        ensure_benchmark_source_path()
        from traffic_forecasting.data import build_split_dataloader  # type: ignore

        return build_split_dataloader(
            load_yaml(config["model"]["source_config_path"]),
            split=split,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            limit=limit,
            normalize=True,
        )
    raise ValueError(f"unsupported eval loader task {task!r}")


def cost_lookup(
    selected_source_dir: Path,
    *,
    prefix: str,
    model_name: str,
    width: float,
    depth: float,
    task: str | None = None,
) -> tuple[float, float]:
    df = pd.read_csv(selected_source_dir / f"{prefix}_selected_ablation_points.csv")
    rows = df[
        (df["model"] == model_name)
        & (df["display_label"] == "StruJEPA")
        & (df["width_multiplier"].astype(float).sub(float(width)).abs() <= 1e-9)
        & (df["depth_multiplier"].astype(float).sub(float(depth)).abs() <= 1e-9)
    ]
    if task is not None and "task" in rows.columns:
        rows = rows[rows["task"] == task]
    if rows.empty:
        raise KeyError(f"missing cost row for {prefix} {model_name} width={width} depth={depth} task={task}")
    row = rows.iloc[0]
    return float(row["latency_ms"]), float(row["macs_g"])


def evaluate_loader(
    *,
    model: torch.nn.Module,
    callback: Any,
    loader: Any,
    widths: list[float],
    depths: list[float],
    task: str,
    selected_source_dir: Path,
) -> pd.DataFrame:
    model.eval()
    rows: list[dict[str, Any]] = []
    model_name = MODEL_NAME_BY_TASK[task]
    prefix = PREFIX_BY_TASK[task]
    for subnet in dedupe_subnets(widths, depths):
        width = float(subnet.width_multiplier)
        depth = float(subnet.depth_multiplier)
        metric_sums: dict[str, float] = {}
        total_count = 0
        with torch.inference_mode():
            for raw_batch in loader:
                batch = callback.prepare_batch(raw_batch, next(model.parameters()).device)
                result = model(
                    *batch["model_args"],
                    width_multiplier=width,
                    depth_multiplier=depth,
                    return_encoder_state=False,
                    **batch["model_kwargs"],
                )
                batch_metrics = callback.compute_metrics(result, batch)
                batch_size = callback.batch_size(batch)
                total_count += batch_size
                for key, value in batch_metrics.items():
                    metric_sums[key] = metric_sums.get(key, 0.0) + float(value) * batch_size
        metrics = {key: value / max(total_count, 1) for key, value in metric_sums.items()}
        latency_ms, macs_g = cost_lookup(
            selected_source_dir,
            prefix=prefix,
            model_name=model_name,
            width=width,
            depth=depth,
        )
        if task in {"adafortitran", "ammse"}:
            metric_value = 10.0 * math.log10(float(metrics["mse"])) if metrics.get("mse", 0.0) > 0 else float("nan")
            metric_key = "mse_db"
        else:
            metric_value = float(metrics["mae"])
            metric_key = "mae"
        rows.append(
            {
                "model": model_name,
                "display_label": "OFA",
                "source_curve": "OFA baseline",
                "label": format_subnet(width, depth),
                "width_multiplier": width,
                "depth_multiplier": depth,
                "latency_ms": latency_ms,
                "macs_g": macs_g,
                "metric_value": metric_value,
                "metric_key": metric_key,
                "num_samples": total_count,
                **metrics,
            }
        )
        print(
            f"{model_name} {format_subnet(width, depth)} {metric_key}={metric_value:.6g} "
            f"latency={latency_ms:.4g} macs={macs_g:.4g}",
            flush=True,
        )
    return pd.DataFrame(rows)


def evaluate_wifo(
    *,
    model: torch.nn.Module,
    config: dict[str, Any],
    widths: list[float],
    depths: list[float],
    selected_source_dir: Path,
    device: torch.device,
) -> pd.DataFrame:
    from scripts.analyze_wifo_tradeoff import DATASET_DIR, PLOT_DATASETS, evaluate_nmse, load_dataset

    size = str(config["model"].get("size", "small"))
    model_name = f"WiFo {size}"
    plot_tensors = {name: load_dataset(name, DATASET_DIR) for name in PLOT_DATASETS}
    model.to(device)
    model.eval()
    rows: list[dict[str, Any]] = []
    for subnet in dedupe_subnets(widths, depths):
        width = float(subnet.width_multiplier)
        depth = float(subnet.depth_multiplier)
        for task_key in ("temporal", "fre"):
            scores = []
            for dataset_name, tensor in plot_tensors.items():
                score = evaluate_nmse(
                    model,
                    tensor,
                    dataset_name=dataset_name,
                    mask_strategy=task_key,
                    batch_size=int(config["evaluation"].get("batch_size", 64)),
                    device=device,
                    width_multiplier=width,
                    depth_multiplier=depth,
                )
                scores.append(float(score))
            latency_ms, macs_g = cost_lookup(
                selected_source_dir,
                prefix="wifo",
                model_name=model_name,
                width=width,
                depth=depth,
                task=task_key,
            )
            nmse = float(sum(scores) / max(1, len(scores)))
            rows.append(
                {
                    "model": model_name,
                    "task": task_key,
                    "display_label": "OFA",
                    "source_curve": "OFA baseline",
                    "label": format_subnet(width, depth),
                    "width_multiplier": width,
                    "depth_multiplier": depth,
                    "latency_ms": latency_ms,
                    "macs_g": macs_g,
                    "nmse": nmse,
                    "metric_key": "nmse",
                    "datasets": ",".join(PLOT_DATASETS),
                }
            )
            print(
                f"{model_name} {task_key} {format_subnet(width, depth)} nmse={nmse:.6g} "
                f"latency={latency_ms:.4g} macs={macs_g:.4g}",
                flush=True,
            )
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    config = load_yaml(args.config)
    task = str(config["task"]).strip().lower()
    evaluation = config.get("evaluation", {})
    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser()
    elif evaluation.get("output_dir"):
        output_dir = Path(evaluation["output_dir"]).expanduser()
    else:
        output_dir = Path(config["training"]["output_dir"]).expanduser() / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else Path(config["training"]["output_dir"]) / f"ofa_{args.checkpoint_kind}.pt"
    selected_source_dir = Path(args.selected_source_dir)

    set_seed(int(config.get("training", {}).get("seed", 13)))
    eval_batch_size = int(args.batch_size or evaluation.get("batch_size", 0))
    eval_limit = int(args.val_limit if args.val_limit >= 0 else evaluation.get("val_limit", -1))
    eval_split = str(evaluation.get("split", "test"))
    eval_num_workers = int(evaluation.get("num_workers", config.get("training", {}).get("num_workers", 0)))
    device = resolve_device(args.device or str(evaluation.get("device", config.get("training", {}).get("device", "auto"))))
    build_args = SimpleNamespace(
        train_limit=1,
        val_limit=eval_limit,
        batch_size=eval_batch_size,
        device=str(device),
        output_dir=str(config["training"]["output_dir"]),
        wifo_dataset="D1" if task == "wifo" else "",
    )
    model, callback, _train_loader, val_loader, _metric_key, _task_args = build_task(config, build_args)
    load_model_state(model, checkpoint_path)
    model.to(device)
    if task != "wifo":
        val_loader = build_eval_loader(
            config,
            task=task,
            split=eval_split,
            batch_size=eval_batch_size or int(config.get("training", {}).get("batch_size", 64)),
            num_workers=eval_num_workers,
            limit=max(0, eval_limit),
        )

    widths = [float(value) for value in config["elastic"]["width_multipliers"]]
    depths = [float(value) for value in config["elastic"]["depth_multipliers"]]
    if task == "wifo":
        points = evaluate_wifo(
            model=model,
            config=config,
            widths=widths,
            depths=depths,
            selected_source_dir=selected_source_dir,
            device=device,
        )
    else:
        points = evaluate_loader(
            model=model,
            callback=callback,
            loader=val_loader,
            widths=widths,
            depths=depths,
            task=task,
            selected_source_dir=selected_source_dir,
        )

    prefix = PREFIX_BY_TASK[task]
    suffix = f"{prefix}_{config['model'].get('size', '')}".strip("_") if task == "wifo" else prefix
    points_path = output_dir / f"{suffix}_ofa_points.csv"
    points.to_csv(points_path, index=False)
    metadata = {
        "task": task,
        "checkpoint": str(checkpoint_path),
        "points": str(points_path),
        "selected_source_dir": str(selected_source_dir),
        "num_rows": int(len(points)),
    }
    (output_dir / f"{suffix}_eval_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
