"""Once-for-All style progressive-shrinking trainer.

This adapts OFA's supernet training recipe to the local elastic Transformer
wrappers: train the largest subnet first, then progressively add elastic depth
and elastic width/depth subnets. Each elastic batch uses a sandwich-style set of
largest, smallest, and random subnets, with the largest subnet providing the
same-batch output target for smaller subnets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import random
import time
from typing import Any

import torch
from torch import nn

from elastic_method.core.subnet import dedupe_subnets, resolve_multiplier_list
from elastic_method.core.structures import ElasticizationSpec, ElasticSubnet, ForwardResult


@dataclass
class OFATrainerConfig:
    full_epochs: int
    depth_epochs: int
    width_depth_epochs: int
    supervised_weight: float = 1.0
    alignment_weight: float = 1.0
    random_subnets_per_batch: int = 2
    gradient_clip_norm: float = 1.0
    log_every_batches: int = 0
    validate_phase: str = "full"
    validate_all_subnets: bool = True
    convergence_min_epochs: int = 3
    convergence_patience: int = 2
    convergence_min_delta: float = 0.0
    require_convergence: bool = False


class OFATrainer:
    def __init__(
        self,
        model: nn.Module,
        callback: Any,
        *,
        spec: ElasticizationSpec,
        config: OFATrainerConfig,
        device: torch.device | str,
        optimizer: torch.optim.Optimizer | None = None,
        seed: int = 13,
    ) -> None:
        self.model = model.to(device)
        self.callback = callback
        self.spec = spec
        self.config = config
        self.device = torch.device(device)
        self.optimizer = optimizer or torch.optim.AdamW(self.model.parameters(), lr=1e-4, weight_decay=1e-4)
        self.rng = random.Random(int(seed))
        self.phase_reports: list[dict[str, Any]] = []

    def _prepare_task_batches(
        self,
        raw_batch: Any,
        *,
        epoch: int,
        batch_index: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        batch = self.callback.prepare_batch(raw_batch, self.device)
        expand = getattr(self.callback, "expand_task_batches", None)
        if callable(expand):
            task_batches = list(expand(batch, epoch=epoch, batch_index=batch_index))
            if not task_batches:
                raise ValueError("callback.expand_task_batches returned no batches")
            return batch, task_batches
        return batch, [batch]

    def _forward(
        self,
        batch: dict[str, Any],
        *,
        width: float,
        depth: float,
    ) -> ForwardResult:
        return self.model(
            *batch["model_args"],
            width_multiplier=float(width),
            depth_multiplier=float(depth),
            return_encoder_state=False,
            **batch["model_kwargs"],
        )

    def _output_alignment_loss(
        self,
        subnet_result: ForwardResult,
        target_result: ForwardResult,
        batch: dict[str, Any],
    ) -> torch.Tensor:
        custom = getattr(self.callback, "compute_output_alignment_loss", None)
        if callable(custom):
            return custom(subnet_result, target_result, batch)
        aligned = self.callback.extract_alignment_view(subnet_result, batch)
        target = self.callback.extract_alignment_view(target_result, batch)
        return torch.mean((aligned - target.detach()) ** 2)

    def phase_candidates(self, phase: str) -> list[ElasticSubnet]:
        widths = resolve_multiplier_list(self.spec.width_multipliers)
        depths = resolve_multiplier_list(self.spec.depth_multipliers)
        phase = str(phase)
        if phase == "full":
            return dedupe_subnets([1.0], [1.0])
        if phase == "depth":
            return dedupe_subnets([1.0], depths)
        if phase == "width_depth":
            return dedupe_subnets(widths, depths)
        raise ValueError(f"unsupported OFA phase {phase!r}")

    def validation_subnets(self) -> list[ElasticSubnet]:
        return dedupe_subnets(
            resolve_multiplier_list(self.spec.width_multipliers),
            resolve_multiplier_list(self.spec.depth_multipliers),
        )

    @staticmethod
    def _average_metric_rows(rows: list[dict[str, float]]) -> dict[str, float]:
        if not rows:
            return {}
        return {
            key: sum(float(row.get(key, 0.0)) for row in rows) / max(1, len(rows))
            for key in {key for row in rows for key in row.keys()}
        }

    def _capture_model_state(self) -> dict[str, torch.Tensor]:
        return {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}

    def _restore_model_state(self, state: dict[str, torch.Tensor]) -> None:
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device)

    def sample_subnets(self, phase: str) -> list[ElasticSubnet]:
        candidates = self.phase_candidates(phase)
        if phase == "full":
            return candidates
        largest = ElasticSubnet(width_multiplier=1.0, depth_multiplier=1.0)
        min_width = min(float(subnet.width_multiplier) for subnet in candidates)
        min_depth = min(float(subnet.depth_multiplier) for subnet in candidates)
        smallest = ElasticSubnet(
            width_multiplier=1.0 if phase == "depth" else min_width,
            depth_multiplier=min_depth,
        )
        fixed = dedupe_subnets(
            [largest.width_multiplier, smallest.width_multiplier],
            [largest.depth_multiplier, smallest.depth_multiplier],
        )
        fixed = [
            subnet
            for subnet in fixed
            if (subnet.width_multiplier, subnet.depth_multiplier)
            in {
                (largest.width_multiplier, largest.depth_multiplier),
                (smallest.width_multiplier, smallest.depth_multiplier),
            }
        ]
        fixed_keys = {(float(subnet.width_multiplier), float(subnet.depth_multiplier)) for subnet in fixed}
        remaining = [
            subnet
            for subnet in candidates
            if (float(subnet.width_multiplier), float(subnet.depth_multiplier)) not in fixed_keys
        ]
        self.rng.shuffle(remaining)
        sampled = [*fixed, *remaining[: max(0, int(self.config.random_subnets_per_batch))]]
        return sorted(
            sampled,
            key=lambda subnet: (float(subnet.depth_multiplier) != 1.0, -float(subnet.width_multiplier), -float(subnet.depth_multiplier)),
        )

    def run_epoch(self, loader: Any, *, epoch: int, phase: str, train: bool) -> dict[str, float]:
        self.model.train(train)
        metric_subnets = (
            self.validation_subnets()
            if (not train and bool(self.config.validate_all_subnets))
            else [ElasticSubnet(width_multiplier=1.0, depth_multiplier=1.0)]
        )
        total_count = 0
        total_loss = 0.0
        total_supervised = 0.0
        total_alignment = 0.0
        metric_accumulator: dict[str, float] = {}
        started = time.time()
        num_batches = len(loader) if hasattr(loader, "__len__") else 0

        for batch_index, raw_batch in enumerate(loader, start=1):
            prepared, task_batches = self._prepare_task_batches(raw_batch, epoch=epoch, batch_index=batch_index)
            sampled_subnets = self.sample_subnets(phase if train else str(self.config.validate_phase))
            task_objectives: list[torch.Tensor] = []
            task_loss_rows: list[dict[str, float]] = []
            task_metric_rows: list[dict[str, float]] = []

            if train:
                self.optimizer.zero_grad(set_to_none=True)

            for task_batch in task_batches:
                largest = self._forward(task_batch, width=1.0, depth=1.0)
                full_supervised = self.callback.compute_supervised_loss(largest, task_batch)
                terms = [self.config.supervised_weight * full_supervised]
                supervised_values = [full_supervised.detach()]
                alignment_values: list[torch.Tensor] = []

                for subnet in sampled_subnets:
                    width = float(subnet.width_multiplier)
                    depth = float(subnet.depth_multiplier)
                    if width == 1.0 and depth == 1.0:
                        continue
                    result = self._forward(task_batch, width=width, depth=depth)
                    supervised = self.callback.compute_supervised_loss(result, task_batch)
                    alignment = self._output_alignment_loss(result, largest, task_batch)
                    terms.append(self.config.supervised_weight * supervised + self.config.alignment_weight * alignment)
                    supervised_values.append(supervised.detach())
                    alignment_values.append(alignment.detach())

                objective = torch.stack(terms).mean()
                task_objectives.append(objective)
                task_loss_rows.append(
                    {
                        "loss": float(objective.detach().item()),
                        "supervised_loss": float(torch.stack(supervised_values).mean().item()),
                        "output_alignment_loss": (
                            float(torch.stack(alignment_values).mean().item()) if alignment_values else 0.0
                        ),
                    }
                )
                metric_rows: list[dict[str, float]] = []
                with torch.no_grad():
                    for metric_subnet in metric_subnets:
                        metric_result = self._forward(
                            task_batch,
                            width=float(metric_subnet.width_multiplier),
                            depth=float(metric_subnet.depth_multiplier),
                        )
                        metric_rows.append(self.callback.compute_metrics(metric_result, task_batch))
                task_metric_rows.append(self._average_metric_rows(metric_rows))

            total = torch.stack(task_objectives).mean()
            if train:
                total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.config.gradient_clip_norm))
                self.optimizer.step()

            batch_size = self.callback.batch_size(prepared)
            total_count += batch_size
            loss_row = {
                key: sum(row[key] for row in task_loss_rows) / max(1, len(task_loss_rows))
                for key in ("loss", "supervised_loss", "output_alignment_loss")
            }
            total_loss += loss_row["loss"] * batch_size
            total_supervised += loss_row["supervised_loss"] * batch_size
            total_alignment += loss_row["output_alignment_loss"] * batch_size
            averaged_metrics = {
                key: sum(row.get(key, 0.0) for row in task_metric_rows) / max(1, len(task_metric_rows))
                for key in {key for row in task_metric_rows for key in row.keys()}
            }
            for key, value in averaged_metrics.items():
                metric_accumulator[key] = metric_accumulator.get(key, 0.0) + float(value) * batch_size

            if train and self.config.log_every_batches > 0 and (
                batch_index % self.config.log_every_batches == 0 or batch_index == num_batches
            ):
                elapsed = max(time.time() - started, 1e-9)
                eta = (elapsed / batch_index) * (num_batches - batch_index) if num_batches else 0.0
                payload = {
                    "event": "train_progress",
                    "phase": phase,
                    "epoch": epoch,
                    "batch": batch_index,
                    "batches_per_epoch": num_batches,
                    "loss": loss_row["loss"],
                    "supervised_loss": loss_row["supervised_loss"],
                    "output_alignment_loss": loss_row["output_alignment_loss"],
                    "sampled_subnets": len(sampled_subnets),
                    "eta_seconds": eta,
                }
                if "nmse" in averaged_metrics:
                    payload["full_nmse"] = float(averaged_metrics["nmse"])
                if "mae" in averaged_metrics:
                    payload["full_mae"] = float(averaged_metrics["mae"])
                print(json.dumps(payload, ensure_ascii=True), flush=True)

        metrics = {key: value / max(1, total_count) for key, value in metric_accumulator.items()}
        metrics.update(
            {
                "loss": total_loss / max(1, total_count),
                "supervised_loss": total_supervised / max(1, total_count),
                "output_alignment_loss": total_alignment / max(1, total_count),
                "metric_subnet_count": float(len(metric_subnets)),
            }
        )
        return metrics

    @staticmethod
    def _metric_value(metrics: dict[str, float], metric_key: str) -> float:
        if metric_key in metrics:
            return float(metrics[metric_key])
        if "loss" in metrics:
            return float(metrics["loss"])
        raise KeyError(f"metric {metric_key} missing from {sorted(metrics)}")

    def state_payload(self, *, config: dict[str, Any], history: list[dict[str, float]], best_metric: float) -> dict[str, Any]:
        return {
            "model_state_dict": self.model.state_dict(),
            "config": config,
            "history": history,
            "best_metric": float(best_metric),
            "ofa_config": asdict(self.config),
            "metadata": vars(getattr(self.model, "metadata", object())),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "phase_reports": self.phase_reports,
        }

    def fit(
        self,
        train_loader: Any,
        *,
        val_loader: Any | None,
        validate_every: int,
        metric_key: str,
        scheduler: Any | None = None,
        checkpoint_callback: Any | None = None,
        initial_history: list[dict[str, float]] | None = None,
        initial_best_metric: float | None = None,
    ) -> tuple[list[dict[str, float]], float]:
        history: list[dict[str, float]] = list(initial_history or [])
        best_metric = float(initial_best_metric) if initial_best_metric is not None else float("inf")
        global_epoch = 0
        completed_by_phase: dict[str, int] = {}
        for record in history:
            try:
                global_epoch = max(global_epoch, int(float(record.get("epoch", 0))))
                phase_name = str(record.get("phase", ""))
                phase_epoch = int(float(record.get("phase_epoch", 0)))
            except (TypeError, ValueError):
                continue
            if phase_name:
                completed_by_phase[phase_name] = max(completed_by_phase.get(phase_name, 0), phase_epoch)
        self.phase_reports = []
        phases = [
            ("full", int(self.config.full_epochs)),
            ("depth", int(self.config.depth_epochs)),
            ("width_depth", int(self.config.width_depth_epochs)),
        ]
        for phase, phase_epochs in phases:
            if phase_epochs <= 0:
                continue
            completed_phase_epochs = min(int(completed_by_phase.get(phase, 0)), int(phase_epochs))
            if completed_phase_epochs >= phase_epochs:
                continue
            phase_best_metric = float("inf")
            phase_best_epoch = 0
            phase_best_state: dict[str, torch.Tensor] | None = None
            phase_bad_epochs = 0
            phase_converged = False
            phase_stop_reason = "max_epochs"
            prior_phase_records = [
                record
                for record in history
                if str(record.get("phase", "")) == phase and f"val_{metric_key}" in record
            ]
            for record in prior_phase_records:
                try:
                    candidate = float(record[f"val_{metric_key}"])
                    record_phase_epoch = int(float(record.get("phase_epoch", 0)))
                except (TypeError, ValueError):
                    continue
                if candidate < phase_best_metric:
                    phase_best_metric = candidate
                    phase_best_epoch = record_phase_epoch
            if prior_phase_records:
                latest = prior_phase_records[-1]
                try:
                    phase_bad_epochs = int(float(latest.get("phase_bad_epochs", 0)))
                except (TypeError, ValueError):
                    phase_bad_epochs = 0
            for phase_epoch in range(completed_phase_epochs + 1, max(0, phase_epochs) + 1):
                global_epoch += 1
                train_metrics = self.run_epoch(train_loader, epoch=global_epoch, phase=phase, train=True)
                record: dict[str, float] = {
                    "epoch": float(global_epoch),
                    "phase_epoch": float(phase_epoch),
                    "phase": phase,
                    **{f"train_{key}": value for key, value in train_metrics.items()},
                }
                checkpoint_best = False
                should_validate = (
                    val_loader is not None
                    and int(validate_every) > 0
                    and (phase_epoch % int(validate_every) == 0 or phase_epoch == phase_epochs)
                )
                if should_validate:
                    with torch.inference_mode():
                        val_metrics = self.run_epoch(val_loader, epoch=global_epoch, phase=phase, train=False)
                    record.update({f"val_{key}": value for key, value in val_metrics.items()})
                    candidate = self._metric_value(val_metrics, metric_key)
                    phase_improved = candidate < (phase_best_metric - float(self.config.convergence_min_delta))
                    if phase_improved:
                        phase_best_metric = candidate
                        phase_best_epoch = phase_epoch
                        phase_best_state = self._capture_model_state()
                        phase_bad_epochs = 0
                    else:
                        phase_bad_epochs += 1
                    record["phase_best_metric"] = float(phase_best_metric)
                    record["phase_bad_epochs"] = float(phase_bad_epochs)
                    record["phase_convergence_improved"] = float(1.0 if phase_improved else 0.0)
                    if candidate < best_metric:
                        best_metric = candidate
                        checkpoint_best = True
                history.append(record)
                if checkpoint_best and checkpoint_callback is not None:
                    checkpoint_callback("best", global_epoch, phase, history, best_metric)
                if checkpoint_callback is not None:
                    checkpoint_callback("last", global_epoch, phase, history, best_metric)
                if scheduler is not None:
                    scheduler.step()
                print(json.dumps(record, ensure_ascii=True), flush=True)
                if (
                    should_validate
                    and phase_epoch >= max(1, int(self.config.convergence_min_epochs))
                    and phase_bad_epochs >= max(1, int(self.config.convergence_patience))
                ):
                    phase_converged = True
                    phase_stop_reason = "plateau"
                    break
            if phase_best_state is not None:
                self._restore_model_state(phase_best_state)
            report = {
                "phase": phase,
                "epochs_ran": int(phase_epoch),
                "max_epochs": int(phase_epochs),
                "best_metric": float(phase_best_metric),
                "best_phase_epoch": int(phase_best_epoch),
                "converged": bool(phase_converged),
                "stop_reason": phase_stop_reason,
                "metric_key": metric_key,
                "metric_scope": "all_elastic_subnets" if self.config.validate_all_subnets else "full_subnet",
            }
            self.phase_reports.append(report)
            print(json.dumps({"event": "phase_report", **report}, ensure_ascii=True), flush=True)
            if checkpoint_callback is not None:
                checkpoint_callback("last", global_epoch, phase, history, best_metric)
            if bool(self.config.require_convergence) and not phase_converged:
                raise RuntimeError(
                    f"phase {phase!r} did not converge within {phase_epochs} epochs: "
                    f"best {metric_key}={phase_best_metric} at phase_epoch={phase_best_epoch}"
                )
        return history, best_metric
