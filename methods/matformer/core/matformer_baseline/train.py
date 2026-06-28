"""Train a MatFormer nested-FFN baseline on one benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

from .benchmarks import build_loaders, build_model_bundle, load_yaml, resolve_device, save_json, set_seed
from .core import matformer_context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--device", default="")
    parser.add_argument("--train-limit", type=int, default=-1)
    parser.add_argument("--val-limit", type=int, default=-1)
    parser.add_argument("--max-train-batches", type=int, default=-1)
    parser.add_argument("--resume-checkpoint", default="")
    return parser.parse_args()


def _metric_value(metrics: dict[str, float], metric_key: str) -> float:
    if metric_key in metrics:
        return float(metrics[metric_key])
    if "loss" in metrics:
        return float(metrics["loss"])
    raise KeyError(f"metric {metric_key} missing from {sorted(metrics)}")


def _is_better(value: float, best: float) -> bool:
    return value < best


def capture_model_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def restore_model_state(model: torch.nn.Module, state: dict[str, torch.Tensor], device: torch.device) -> None:
    model.load_state_dict(state, strict=True)
    model.to(device)


def add_derived_metrics(metrics: dict[str, float]) -> dict[str, float]:
    out = dict(metrics)
    if "mse" in out and "mse_db" not in out:
        out["mse_db"] = 10.0 * float(np.log10(max(float(out["mse"]), 1e-30)))
    return out


def run_validation(bundle, loader, *, device: torch.device, granularities: list[float], epoch: int) -> dict[str, float]:
    if loader is None:
        return {}
    bundle.model.eval()
    totals: dict[str, float] = {}
    total_count = 0
    with torch.inference_mode():
        for raw_batch in loader:
            task_batches = bundle.callback.prepare_batches(
                raw_batch,
                device=device,
                epoch=epoch,
                batch_index=0,
            )
            for task_batch in task_batches:
                for granularity in granularities:
                    with matformer_context(ffn_multiplier=float(granularity)):
                        output = bundle.model(*task_batch["args"], **task_batch["kwargs"])
                    loss = bundle.callback.loss(output, task_batch)
                    metrics = add_derived_metrics(bundle.callback.metrics(output, task_batch))
                    metrics = add_derived_metrics({"loss": float(loss.detach().item()), **metrics})
                    batch_size = bundle.callback.batch_size(task_batch)
                    total_count += batch_size
                    for key, value in metrics.items():
                        totals[key] = totals.get(key, 0.0) + float(value) * batch_size
    result = {key: value / max(total_count, 1) for key, value in totals.items()}
    result["metric_subnet_count"] = float(len(granularities))
    return result


def save_checkpoint(
    path: Path,
    *,
    bundle,
    config: dict[str, Any],
    epoch: int,
    history: list[dict[str, Any]],
    best_metric: float,
    stage_reports: list[dict[str, Any]] | None = None,
) -> None:
    torch.save(
        {
            "epoch": int(epoch),
            "best_metric": float(best_metric),
            "model_state_dict": bundle.model.state_dict(),
            "config": config,
            "history": history,
            "stage_reports": stage_reports or [],
            "metadata": vars(bundle.metadata),
            "cost": bundle.cost,
            "source": bundle.source,
        },
        path,
    )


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


def load_resume_checkpoint(path: Path, *, bundle, device: torch.device) -> tuple[int, list[dict[str, Any]], float]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = unwrap_state_dict(checkpoint)
    missing, unexpected = bundle.model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"resume checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    bundle.model.to(device)
    history = checkpoint.get("history", []) if isinstance(checkpoint, dict) else []
    if not isinstance(history, list):
        history = []
    best_metric = checkpoint.get("best_metric", float("inf")) if isinstance(checkpoint, dict) else float("inf")
    try:
        best_metric = float(best_metric)
    except (TypeError, ValueError):
        best_metric = float("inf")
    epoch = checkpoint.get("epoch", 0) if isinstance(checkpoint, dict) else 0
    try:
        start_epoch = int(epoch)
    except (TypeError, ValueError):
        start_epoch = 0
    if history:
        history_epochs = [
            int(record.get("epoch", 0))
            for record in history
            if isinstance(record, dict) and record.get("epoch") is not None
        ]
        if history_epochs:
            start_epoch = max(start_epoch, max(history_epochs))
    return start_epoch, history, best_metric


def build_stage_specs(
    matformer_cfg: dict[str, Any],
    training: dict[str, Any],
    *,
    granularities: list[float],
) -> list[dict[str, Any]]:
    configured = matformer_cfg.get("stages", [])
    if configured:
        stages = []
        for stage in configured:
            name = str(stage.get("name", f"stage{len(stages) + 1}"))
            epochs = int(stage.get("epochs", 0))
            stage_granularities = [float(value) for value in stage.get("granularities", granularities)]
            if epochs > 0:
                stages.append({"name": name, "epochs": epochs, "granularities": stage_granularities})
        return stages
    epochs = int(training.get("epochs", 1))
    return [{"name": "nested", "epochs": epochs, "granularities": granularities}]


def main() -> int:
    args = parse_args()
    config = load_yaml(args.config)
    training = config.setdefault("training", {})
    if args.output_dir:
        training["output_dir"] = args.output_dir
    if args.epochs > 0:
        training["epochs"] = args.epochs
    if args.batch_size > 0:
        training["batch_size"] = args.batch_size
    if args.device:
        training["device"] = args.device
    if args.train_limit >= 0:
        training["train_limit"] = args.train_limit
    if args.val_limit >= 0:
        training["val_limit"] = args.val_limit
    if args.max_train_batches >= 0:
        training["max_train_batches_per_epoch"] = args.max_train_batches
    if args.resume_checkpoint:
        training["resume_checkpoint"] = args.resume_checkpoint

    output_dir = Path(training["output_dir"]).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "resolved_config.json", config)

    set_seed(int(training.get("seed", 13)))
    rng = random.Random(int(training.get("seed", 13)))
    device = resolve_device(str(training.get("device", "auto")))
    bundle = build_model_bundle(config)
    train_loader, val_loader = build_loaders(config, train=True)
    bundle.model.to(device)

    matformer_cfg = config.get("matformer", {})
    granularities = [float(value) for value in matformer_cfg.get("granularities", [1.0, 0.5, 0.25, 0.125])]
    if 1.0 not in granularities:
        granularities.append(1.0)
    granularities = sorted(set(granularities), reverse=True)
    validate_granularities = [
        float(value)
        for value in matformer_cfg.get("validate_granularities", [1.0])
    ]
    if not validate_granularities:
        validate_granularities = [1.0]
    validate_granularities = sorted(set(validate_granularities), reverse=True)
    stage_specs = build_stage_specs(matformer_cfg, training, granularities=granularities)
    total_target_epochs = sum(int(stage["epochs"]) for stage in stage_specs)
    convergence_cfg = dict(matformer_cfg.get("convergence", {}))
    convergence_min_epochs = int(convergence_cfg.get("min_epochs", 3))
    convergence_patience = int(convergence_cfg.get("patience", 2))
    convergence_min_delta = float(convergence_cfg.get("min_delta", 0.0))
    require_convergence = bool(convergence_cfg.get("require", False))

    resume_checkpoint = str(training.get("resume_checkpoint", "")).strip()
    start_epoch = 0
    history: list[dict[str, Any]] = []
    best_metric = float("inf")
    if resume_checkpoint:
        start_epoch, history, best_metric = load_resume_checkpoint(
            Path(resume_checkpoint).expanduser(),
            bundle=bundle,
            device=device,
        )

    optimizer = torch.optim.AdamW(
        bundle.model.parameters(),
        lr=float(training.get("learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 0.0)),
    )
    scheduler = None
    lr_gamma = float(training.get("lr_gamma", 1.0))
    if abs(lr_gamma - 1.0) > 1e-12:
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_gamma)
        if start_epoch > 0:
            decay = lr_gamma ** start_epoch
            for group in optimizer.param_groups:
                group["lr"] = float(group["lr"]) * decay

    epochs = int(training.get("epochs", 1))
    validate_every = int(training.get("validate_every", 1))
    grad_clip_norm = float(training.get("grad_clip_norm", 0.0))
    log_every = int(training.get("log_every_batches", 0))
    max_train_batches = int(training.get("max_train_batches_per_epoch", 0))
    metric_key = str(training.get("selection_metric", bundle.metric_key))
    try:
        total_train_batches = len(train_loader)
    except TypeError:
        total_train_batches = None

    for value in granularities:
        prior_draws = 0
        for record in history:
            if not isinstance(record, dict):
                continue
            counts = record.get("train_granularity_counts", {})
            if isinstance(counts, dict):
                prior_draws += int(counts.get(str(value), 0))
        for _ in range(prior_draws):
            rng.choice(granularities)

    if start_epoch >= epochs:
        print(
            json.dumps(
                {
                    "event": "resume_noop",
                    "start_epoch": start_epoch,
                    "target_epochs": epochs,
                    "resume_checkpoint": resume_checkpoint,
                }
            ),
            flush=True,
        )
        return 0

    stage_reports: list[dict[str, Any]] = []
    global_epoch = 0
    for stage in stage_specs:
        stage_name = str(stage["name"])
        stage_epochs = int(stage["epochs"])
        active_granularities = sorted(
            {float(value) for value in stage.get("granularities", granularities)},
            reverse=True,
        )
        phase_best_metric = float("inf")
        phase_best_epoch = 0
        phase_best_state: dict[str, torch.Tensor] | None = None
        phase_bad_epochs = 0
        phase_converged = False
        phase_stop_reason = "max_epochs"
        ran_stage_epochs = 0
        prior_stage_records = [
            record
            for record in history
            if isinstance(record, dict) and str(record.get("phase", "")) == stage_name
        ]
        for record in prior_stage_records:
            if f"val_{metric_key}" not in record:
                continue
            try:
                candidate = float(record[f"val_{metric_key}"])
                record_phase_epoch = int(record.get("phase_epoch", 0))
            except (TypeError, ValueError):
                continue
            if candidate < phase_best_metric:
                phase_best_metric = candidate
                phase_best_epoch = record_phase_epoch
        if prior_stage_records:
            latest = prior_stage_records[-1]
            try:
                phase_bad_epochs = int(float(latest.get("phase_bad_epochs", 0)))
            except (TypeError, ValueError):
                phase_bad_epochs = 0
        for phase_epoch in range(1, stage_epochs + 1):
            global_epoch += 1
            if global_epoch <= start_epoch:
                continue
            ran_stage_epochs += 1
            epoch_start = time.perf_counter()
            bundle.model.train()
            totals: dict[str, float] = {}
            total_count = 0
            granularity_counts = {str(value): 0 for value in active_granularities}
            batch_index = 0
            train_iterator = iter(train_loader)
            while True:
                if max_train_batches > 0 and batch_index >= max_train_batches:
                    break
                try:
                    raw_batch = next(train_iterator)
                except StopIteration:
                    break
                batch_index += 1
                task_batches = bundle.callback.prepare_batches(
                    raw_batch,
                    device=device,
                    epoch=global_epoch,
                    batch_index=batch_index,
                )
                optimizer.zero_grad(set_to_none=True)
                losses = []
                batch_metrics: dict[str, float] = {}
                batch_count = 0
                for task_batch in task_batches:
                    granularity = float(rng.choice(active_granularities))
                    granularity_counts[str(granularity)] += 1
                    with matformer_context(ffn_multiplier=granularity):
                        output = bundle.model(*task_batch["args"], **task_batch["kwargs"])
                    loss = bundle.callback.loss(output, task_batch)
                    losses.append(loss)
                    metrics = add_derived_metrics(bundle.callback.metrics(output, task_batch))
                    metrics = {"loss": float(loss.detach().item()), **metrics}
                    task_count = bundle.callback.batch_size(task_batch)
                    batch_count += task_count
                    for key, value in metrics.items():
                        batch_metrics[key] = batch_metrics.get(key, 0.0) + float(value) * task_count
                train_loss = torch.stack(losses).mean()
                train_loss.backward()
                if grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(bundle.model.parameters(), grad_clip_norm)
                optimizer.step()
                total_count += batch_count
                for key, value in batch_metrics.items():
                    totals[key] = totals.get(key, 0.0) + value
                if log_every > 0 and batch_index % log_every == 0:
                    elapsed = time.perf_counter() - epoch_start
                    progress = {
                        "event": "train_progress",
                        "epoch": global_epoch,
                        "phase": stage_name,
                        "phase_epoch": phase_epoch,
                        "batch_index": batch_index,
                        "total_batches": total_train_batches,
                        "elapsed_seconds": elapsed,
                        "avg_batch_seconds": elapsed / max(batch_index, 1),
                        "train_loss": totals.get("loss", 0.0) / max(total_count, 1),
                    }
                    print(json.dumps(progress), flush=True)
            if scheduler is not None:
                scheduler.step()

            record: dict[str, Any] = {
                "epoch": global_epoch,
                "phase": stage_name,
                "phase_epoch": phase_epoch,
                "train_granularity_counts": granularity_counts,
            }
            record.update({f"train_{key}": value / max(total_count, 1) for key, value in totals.items()})
            should_validate = global_epoch % max(1, validate_every) == 0 or phase_epoch == stage_epochs
            checkpoint_best = False
            if should_validate:
                val_metrics = run_validation(
                    bundle,
                    val_loader,
                    device=device,
                    granularities=validate_granularities,
                    epoch=global_epoch,
                )
                record.update({f"val_{key}": value for key, value in val_metrics.items()})
                candidate = (
                    _metric_value(val_metrics, metric_key)
                    if val_metrics
                    else float(record.get("train_loss", float("inf")))
                )
                phase_improved = candidate < (phase_best_metric - convergence_min_delta)
                if phase_improved:
                    phase_best_metric = candidate
                    phase_best_epoch = phase_epoch
                    phase_best_state = capture_model_state(bundle.model)
                    phase_bad_epochs = 0
                else:
                    phase_bad_epochs += 1
                record["phase_best_metric"] = float(phase_best_metric)
                record["phase_bad_epochs"] = float(phase_bad_epochs)
                record["phase_convergence_improved"] = float(1.0 if phase_improved else 0.0)
                if _is_better(candidate, best_metric):
                    best_metric = candidate
                    checkpoint_best = True
            history.append(record)
            if checkpoint_best:
                save_checkpoint(
                    output_dir / "matformer_best.pt",
                    bundle=bundle,
                    config=config,
                    epoch=global_epoch,
                    history=history,
                    best_metric=best_metric,
                    stage_reports=stage_reports,
                )
            save_json(
                output_dir / "train_history.json",
                {"history": history, "best_metric": best_metric, "stage_reports": stage_reports},
            )
            save_checkpoint(
                output_dir / "matformer_last.pt",
                bundle=bundle,
                config=config,
                epoch=global_epoch,
                history=history,
                best_metric=best_metric,
                stage_reports=stage_reports,
            )
            print(json.dumps(record), flush=True)
            if (
                should_validate
                and phase_epoch >= max(1, convergence_min_epochs)
                and phase_bad_epochs >= max(1, convergence_patience)
            ):
                phase_converged = True
                phase_stop_reason = "plateau"
                break
        if phase_best_state is not None:
            restore_model_state(bundle.model, phase_best_state, device)
        report = {
            "phase": stage_name,
            "epochs_ran": int(ran_stage_epochs),
            "max_epochs": int(stage_epochs),
            "best_metric": float(phase_best_metric),
            "best_phase_epoch": int(phase_best_epoch),
            "converged": bool(phase_converged),
            "stop_reason": phase_stop_reason,
            "metric_key": metric_key,
            "metric_scope": "all_matformer_granularities",
            "train_granularities": active_granularities,
            "validate_granularities": validate_granularities,
        }
        stage_reports.append(report)
        print(json.dumps({"event": "phase_report", **report}), flush=True)
        save_json(output_dir / "stage_reports.json", {"stage_reports": stage_reports})
        save_json(
            output_dir / "train_history.json",
            {"history": history, "best_metric": best_metric, "stage_reports": stage_reports},
        )
        save_checkpoint(
            output_dir / "matformer_last.pt",
            bundle=bundle,
            config=config,
            epoch=global_epoch,
            history=history,
            best_metric=best_metric,
            stage_reports=stage_reports,
        )
        if ran_stage_epochs > 0 and require_convergence and not phase_converged:
            raise RuntimeError(
                f"phase {stage_name!r} did not converge within {stage_epochs} epochs: "
                f"best {metric_key}={phase_best_metric} at phase_epoch={phase_best_epoch}"
            )
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    raise SystemExit(main())
