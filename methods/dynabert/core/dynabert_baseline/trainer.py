"""DynaBERT-style two-stage trainer over existing elastic wrappers."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from elastic_method.core.subnet import dedupe_subnets, resolve_multiplier_list
from elastic_method.core.structures import ElasticizationSpec, ElasticSubnet, ForwardResult


@dataclass
class DynaBERTTrainerConfig:
    width_epochs: int
    depth_epochs: int
    supervised_weight: float = 1.0
    width_output_weight: float = 1.0
    width_hidden_weight: float = 0.1
    depth_output_weight: float = 1.0
    depth_hidden_weight: float = 1.0
    gradient_clip_norm: float = 1.0
    log_every_batches: int = 0
    validate_all_subnets: bool = True
    convergence_min_epochs: int = 3
    convergence_patience: int = 2
    convergence_min_delta: float = 0.0
    require_convergence: bool = False
    linear_lr_decay: bool = False
    reset_optimizer_between_phases: bool = False


class DynaBERTTrainer:
    """Train width-adaptive, then width-depth-adaptive subnets.

    Stage 1 uses a frozen full-size copy as the reference for every width at
    full depth. Stage 2 freezes the trained width-adaptive model and uses its
    full-depth output at each width as the reference for depth subnets.
    """

    def __init__(
        self,
        model: nn.Module,
        callback: Any,
        *,
        spec: ElasticizationSpec,
        config: DynaBERTTrainerConfig,
        device: torch.device | str,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        self.model = model.to(device)
        self.callback = callback
        self.spec = spec
        self.config = config
        self.device = torch.device(device)
        self.optimizer = optimizer or torch.optim.AdamW(self.model.parameters(), lr=1e-4, weight_decay=1e-4)
        self.reference_model = self._frozen_copy(self.model)
        self.active_phase = "width"
        self.phase_reports: list[dict[str, Any]] = []

    def _frozen_copy(self, model: nn.Module) -> nn.Module:
        copied = deepcopy(model).to(self.device)
        copied.eval()
        copied.requires_grad_(False)
        return copied

    def refresh_reference_from_student(self) -> None:
        self.reference_model = self._frozen_copy(self.model)

    def phase_subnets(self, phase: str) -> list[ElasticSubnet]:
        widths = resolve_multiplier_list(self.spec.width_multipliers)
        if phase == "width":
            depths = [1.0]
        elif phase == "depth":
            depths = resolve_multiplier_list(self.spec.depth_multipliers)
        else:
            raise ValueError(f"unsupported phase {phase!r}")
        return dedupe_subnets(widths, depths)

    def validation_subnets(self, phase: str) -> list[ElasticSubnet]:
        return self.phase_subnets(phase)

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

    def _prepare_task_batches(self, raw_batch: Any, *, epoch: int, batch_index: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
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
        model: nn.Module,
        batch: dict[str, Any],
        *,
        width: float,
        depth: float,
        trace_blocks: bool,
    ) -> ForwardResult:
        return model(
            *batch["model_args"],
            width_multiplier=float(width),
            depth_multiplier=float(depth),
            return_encoder_state=False,
            trace_blocks=trace_blocks,
            **batch["model_kwargs"],
        )

    def _output_loss(self, student: ForwardResult, reference: ForwardResult, batch: dict[str, Any]) -> torch.Tensor:
        custom = getattr(self.callback, "compute_output_alignment_loss", None)
        if callable(custom):
            return custom(student, reference, batch)
        student_view = self.callback.extract_alignment_view(student, batch)
        reference_view = self.callback.extract_alignment_view(reference, batch)
        return torch.mean((student_view - reference_view.detach()) ** 2)

    def _hidden_loss(
        self,
        student: ForwardResult,
        reference: ForwardResult,
        *,
        phase: str,
    ) -> torch.Tensor:
        student_outputs = [
            trace["output"]
            for trace in student.aux.get("block_traces", [])
            if isinstance(trace.get("output"), torch.Tensor)
        ]
        reference_outputs = [
            trace["output"].detach()
            for trace in reference.aux.get("block_traces", [])
            if isinstance(trace.get("output"), torch.Tensor)
        ]
        if not student_outputs or not reference_outputs:
            return torch.zeros((), device=self.device)

        if phase == "width" or len(student_outputs) == len(reference_outputs):
            target_indices = list(range(min(len(student_outputs), len(reference_outputs))))
        else:
            target_indices = [
                max(
                    0,
                    min(
                        len(reference_outputs) - 1,
                        int((index + 1) * len(reference_outputs) / len(student_outputs)) - 1,
                    ),
                )
                for index in range(len(student_outputs))
            ]

        losses: list[torch.Tensor] = []
        for student_output, target_index in zip(student_outputs, target_indices):
            target = reference_outputs[target_index]
            if tuple(target.shape) == tuple(student_output.shape):
                losses.append(torch.mean((student_output - target) ** 2))
        if not losses:
            return torch.zeros((), device=self.device)
        return torch.stack(losses).sum()

    def _reference_for(
        self,
        batch: dict[str, Any],
        *,
        phase: str,
        width: float,
        trace_blocks: bool,
        cache: dict[tuple[str, float], ForwardResult],
    ) -> ForwardResult:
        if phase == "width":
            key = ("full", 1.0)
            ref_width = 1.0
        else:
            key = ("width", float(width))
            ref_width = float(width)
        cached = cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode():
            result = self._forward(
                self.reference_model,
                batch,
                width=ref_width,
                depth=1.0,
                trace_blocks=trace_blocks,
            )
        cache[key] = result
        return result

    def run_epoch(
        self,
        loader: Any,
        *,
        epoch: int,
        phase: str,
        train: bool,
        scheduler: Any | None = None,
    ) -> dict[str, float]:
        self.model.train(train)
        self.reference_model.eval()
        subnets = self.phase_subnets(phase)
        metric_subnets = (
            self.validation_subnets(phase)
            if (not train and bool(self.config.validate_all_subnets))
            else [ElasticSubnet(width_multiplier=1.0, depth_multiplier=1.0)]
        )
        output_weight = self.config.width_output_weight if phase == "width" else self.config.depth_output_weight
        hidden_weight = self.config.width_hidden_weight if phase == "width" else self.config.depth_hidden_weight
        trace_blocks = hidden_weight > 0

        total_count = 0
        total_loss = 0.0
        total_supervised = 0.0
        total_output = 0.0
        total_hidden = 0.0
        subnet_metric_sums: dict[str, dict[str, float]] = {}
        subnet_metric_counts: dict[str, int] = {}
        started = time.time()
        num_batches = len(loader) if hasattr(loader, "__len__") else 0

        for batch_index, raw_batch in enumerate(loader, start=1):
            prepared, task_batches = self._prepare_task_batches(raw_batch, epoch=epoch, batch_index=batch_index)
            objective_values: list[float] = []
            supervised_terms: list[torch.Tensor] = []
            output_terms: list[torch.Tensor] = []
            hidden_terms: list[torch.Tensor] = []
            task_metrics: dict[str, list[dict[str, float]]] = {}

            if train:
                self.optimizer.zero_grad(set_to_none=True)

            for task_batch in task_batches:
                reference_cache: dict[tuple[str, float], ForwardResult] = {}
                for subnet in subnets:
                    width = float(subnet.width_multiplier)
                    depth = float(subnet.depth_multiplier)
                    with torch.set_grad_enabled(train):
                        student = self._forward(
                            self.model,
                            task_batch,
                            width=width,
                            depth=depth,
                            trace_blocks=trace_blocks,
                        )
                        supervised = self.callback.compute_supervised_loss(student, task_batch)
                        reference = self._reference_for(
                            task_batch,
                            phase=phase,
                            width=width,
                            trace_blocks=trace_blocks,
                            cache=reference_cache,
                        )
                        output = self._output_loss(student, reference, task_batch)
                        hidden = (
                            self._hidden_loss(student, reference, phase=phase)
                            if trace_blocks
                            else torch.zeros((), device=self.device)
                        )
                        objective = (
                            self.config.supervised_weight * supervised
                            + output_weight * output
                            + hidden_weight * hidden
                        )
                    objective_values.append(float(objective.detach().item()))
                    supervised_terms.append(supervised.detach())
                    output_terms.append(output.detach())
                    hidden_terms.append(hidden.detach())

                    if train:
                        objective.backward()

                with torch.no_grad():
                    for metric_subnet in metric_subnets:
                        metric_result = self._forward(
                            self.model,
                            task_batch,
                            width=float(metric_subnet.width_multiplier),
                            depth=float(metric_subnet.depth_multiplier),
                            trace_blocks=False,
                        )
                        label = (
                            f"w{float(metric_subnet.width_multiplier):g}"
                            f"_d{float(metric_subnet.depth_multiplier):g}"
                        )
                        task_metrics.setdefault(label, []).append(
                            self.callback.compute_metrics(metric_result, task_batch)
                        )

            if train:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.config.gradient_clip_norm))
                self.optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            batch_size = self.callback.batch_size(prepared)
            total_count += batch_size
            supervised_value = float(torch.stack(supervised_terms).mean().item()) if supervised_terms else 0.0
            output_value = float(torch.stack(output_terms).mean().item()) if output_terms else 0.0
            hidden_value = float(torch.stack(hidden_terms).mean().item()) if hidden_terms else 0.0
            loss_value = sum(objective_values) / max(1, len(objective_values))
            total_loss += loss_value * batch_size
            total_supervised += supervised_value * batch_size
            total_output += output_value * batch_size
            total_hidden += hidden_value * batch_size
            for label, rows in task_metrics.items():
                averaged = self._average_metric_rows(rows)
                sums = subnet_metric_sums.setdefault(label, {})
                subnet_metric_counts[label] = subnet_metric_counts.get(label, 0) + batch_size
                for key, value in averaged.items():
                    sums[key] = sums.get(key, 0.0) + float(value) * batch_size

            if train and self.config.log_every_batches > 0 and (
                batch_index % self.config.log_every_batches == 0 or batch_index == num_batches
            ):
                elapsed = max(time.time() - started, 1e-9)
                processed = batch_index
                eta = (elapsed / processed) * (num_batches - processed) if num_batches else 0.0
                print(
                    json.dumps(
                        {
                            "event": "train_progress",
                            "phase": phase,
                            "epoch": epoch,
                            "batch": batch_index,
                            "batches_per_epoch": num_batches,
                            "loss": loss_value,
                            "avg_loss": total_loss / max(1, total_count),
                            "supervised_loss": supervised_value,
                            "output_loss": output_value,
                            "hidden_loss": hidden_value,
                            "subnets": len(subnets),
                            "eta_seconds": eta,
                        },
                        ensure_ascii=True,
                    ),
                    flush=True,
                )

        subnet_metrics = {
            label: {
                key: value / max(1, subnet_metric_counts.get(label, 0))
                for key, value in sums.items()
            }
            for label, sums in subnet_metric_sums.items()
        }
        metrics = dict(subnet_metrics.get("w1_d1", {}))
        for key in {key for row in subnet_metrics.values() for key in row}:
            values = [float(row[key]) for row in subnet_metrics.values() if key in row]
            if values:
                metrics[f"elastic_{key}"] = sum(values) / len(values)
                metrics[f"worst_{key}"] = max(values)
        for label, row in subnet_metrics.items():
            for key, value in row.items():
                metrics[f"subnet_{label}_{key}"] = float(value)
        metrics.update(
            {
                "loss": total_loss / max(1, total_count),
                "supervised_loss": total_supervised / max(1, total_count),
                "output_loss": total_output / max(1, total_count),
                "hidden_loss": total_hidden / max(1, total_count),
                "metric_subnet_count": float(len(metric_subnets)),
            }
        )
        return metrics

    def _reset_optimizer(self) -> None:
        if not isinstance(self.optimizer, torch.optim.AdamW):
            raise TypeError("reset_optimizer_between_phases currently requires AdamW")
        group = self.optimizer.param_groups[0]
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(group["initial_lr"] if "initial_lr" in group else group["lr"]),
            betas=tuple(group["betas"]),
            eps=float(group["eps"]),
            weight_decay=float(group["weight_decay"]),
            amsgrad=bool(group.get("amsgrad", False)),
        )

    @staticmethod
    def _metric_scope(metric_key: str) -> str:
        if metric_key.startswith("elastic_"):
            return "all_elastic_subnets_average"
        if metric_key.startswith("worst_"):
            return "all_elastic_subnets_worst"
        return "full_subnet"

    @staticmethod
    def _phase_records(
        history: list[dict[str, float]],
        *,
        phase: str,
        metric_key: str,
    ) -> list[dict[str, float]]:
        metric_name = f"val_{metric_key}"
        return [
            record
            for record in history
            if str(record.get("phase", "")) == phase and metric_name in record
        ]

    def _linear_lr_exhausted(
        self,
        *,
        phase_epochs: int,
        phase_epoch: int,
        latest_record: dict[str, float] | None,
        metric_key: str,
    ) -> bool:
        if not bool(self.config.linear_lr_decay) or latest_record is None:
            return False
        if int(phase_epoch) < int(phase_epochs):
            return False
        if f"val_{metric_key}" not in latest_record:
            return False
        try:
            lr = float(latest_record.get("lr", float("inf")))
        except (TypeError, ValueError):
            return False
        return lr <= 1e-12

    def _report_from_records(
        self,
        *,
        phase: str,
        phase_epochs: int,
        records: list[dict[str, float]],
        metric_key: str,
    ) -> dict[str, Any]:
        phase_best_metric = float("inf")
        phase_best_epoch = 0
        for record in records:
            try:
                candidate = float(record[f"val_{metric_key}"])
                record_phase_epoch = int(float(record.get("phase_epoch", 0)))
            except (TypeError, ValueError):
                continue
            if candidate < phase_best_metric:
                phase_best_metric = candidate
                phase_best_epoch = record_phase_epoch
        latest_record = records[-1] if records else None
        latest_epoch = 0
        if latest_record is not None:
            try:
                latest_epoch = int(float(latest_record.get("phase_epoch", 0)))
            except (TypeError, ValueError):
                latest_epoch = 0
        converged = self._linear_lr_exhausted(
            phase_epochs=phase_epochs,
            phase_epoch=latest_epoch,
            latest_record=latest_record,
            metric_key=metric_key,
        )
        return {
            "phase": phase,
            "epochs_ran": int(latest_epoch),
            "max_epochs": int(phase_epochs),
            "best_metric": float(phase_best_metric),
            "best_phase_epoch": int(phase_best_epoch),
            "converged": bool(converged),
            "stop_reason": "lr_exhausted" if converged else "max_epochs",
            "metric_key": metric_key,
            "metric_scope": self._metric_scope(metric_key),
            "resumed_from_history": True,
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
        phases = [("width", int(self.config.width_epochs)), ("depth", int(self.config.depth_epochs))]
        for phase, phase_epochs in phases:
            if phase_epochs <= 0:
                if phase == "width":
                    self.refresh_reference_from_student()
                continue
            completed_phase_epochs = min(int(completed_by_phase.get(phase, 0)), int(phase_epochs))
            if completed_phase_epochs >= phase_epochs:
                prior_phase_records = self._phase_records(history, phase=phase, metric_key=metric_key)
                report = self._report_from_records(
                    phase=phase,
                    phase_epochs=phase_epochs,
                    records=prior_phase_records,
                    metric_key=metric_key,
                )
                self.phase_reports.append(report)
                print(json.dumps({"event": "phase_report", **report}, ensure_ascii=True), flush=True)
                if bool(self.config.require_convergence) and not bool(report["converged"]):
                    raise RuntimeError(
                        f"phase {phase!r} was already complete but did not meet the convergence criterion: "
                        f"best {metric_key}={report['best_metric']} at phase_epoch={report['best_phase_epoch']}"
                    )
                if phase == "width":
                    self.refresh_reference_from_student()
                continue
            self.active_phase = phase
            if phase == "depth" and bool(self.config.reset_optimizer_between_phases):
                self._reset_optimizer()
            phase_scheduler = None
            if bool(self.config.linear_lr_decay):
                total_steps = max(1, len(train_loader) * max(1, phase_epochs - completed_phase_epochs))
                phase_scheduler = torch.optim.lr_scheduler.LambdaLR(
                    self.optimizer,
                    lr_lambda=lambda step, total=total_steps: max(0.0, 1.0 - float(step) / float(total)),
                )
            phase_best_metric = float("inf")
            phase_best_epoch = 0
            phase_best_global_epoch = 0
            phase_best_state: dict[str, torch.Tensor] | None = None
            phase_bad_epochs = 0
            phase_converged = False
            phase_stop_reason = "max_epochs"
            latest_phase_record: dict[str, float] | None = None
            prior_phase_records = self._phase_records(history, phase=phase, metric_key=metric_key)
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
            for phase_epoch in range(completed_phase_epochs + 1, phase_epochs + 1):
                global_epoch += 1
                train_metrics = self.run_epoch(
                    train_loader,
                    epoch=global_epoch,
                    phase=phase,
                    train=True,
                    scheduler=phase_scheduler,
                )
                record: dict[str, float] = {
                    "epoch": float(global_epoch),
                    "phase_epoch": float(phase_epoch),
                    "phase": phase,  # type: ignore[dict-item]
                    "lr": float(self.optimizer.param_groups[0]["lr"]),
                    **{f"train_{key}": value for key, value in train_metrics.items()},
                }
                checkpoint_best = False
                should_validate = (
                    val_loader is not None
                    and (phase_epoch % max(1, int(validate_every)) == 0 or phase_epoch == phase_epochs)
                )
                if should_validate:
                    with torch.inference_mode():
                        val_metrics = self.run_epoch(val_loader, epoch=global_epoch, phase=phase, train=False)
                    record.update({f"val_{key}": value for key, value in val_metrics.items()})
                    metric = float(val_metrics.get(metric_key, val_metrics.get("loss", float("inf"))))
                    phase_improved = metric < (phase_best_metric - float(self.config.convergence_min_delta))
                    if phase_improved:
                        phase_best_metric = metric
                        phase_best_epoch = phase_epoch
                        phase_best_global_epoch = global_epoch
                        phase_best_state = self._capture_model_state()
                        phase_bad_epochs = 0
                    else:
                        phase_bad_epochs += 1
                    record["phase_best_metric"] = float(phase_best_metric)
                    record["phase_bad_epochs"] = float(phase_bad_epochs)
                    record["phase_convergence_improved"] = float(1.0 if phase_improved else 0.0)
                    latest_phase_record = record
                    if phase_improved:
                        best_metric = metric
                        checkpoint_best = True
                history.append(record)
                print(json.dumps(record, ensure_ascii=True), flush=True)
                if checkpoint_best and checkpoint_callback is not None:
                    checkpoint_callback("best", global_epoch, phase, history, best_metric)
                if checkpoint_callback is not None:
                    checkpoint_callback("last", global_epoch, phase, history, best_metric)
                if scheduler is not None and phase_scheduler is None:
                    scheduler.step()
                if (
                    should_validate
                    and phase_epoch >= max(1, int(self.config.convergence_min_epochs))
                    and phase_bad_epochs >= max(1, int(self.config.convergence_patience))
                ):
                    phase_converged = True
                    phase_stop_reason = "plateau"
                    break
            if (
                not phase_converged
                and self._linear_lr_exhausted(
                    phase_epochs=phase_epochs,
                    phase_epoch=phase_epoch,
                    latest_record=latest_phase_record,
                    metric_key=metric_key,
                )
            ):
                phase_converged = True
                phase_stop_reason = "lr_exhausted"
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
                "metric_scope": self._metric_scope(metric_key),
            }
            self.phase_reports.append(report)
            print(json.dumps({"event": "phase_report", **report}, ensure_ascii=True), flush=True)
            if checkpoint_callback is not None:
                if phase_best_state is not None:
                    checkpoint_callback("best", phase_best_global_epoch, phase, history, best_metric)
                checkpoint_callback("last", global_epoch, phase, history, best_metric)
            if bool(self.config.require_convergence) and not phase_converged:
                raise RuntimeError(
                    f"phase {phase!r} did not converge within {phase_epochs} epochs: "
                    f"best {metric_key}={phase_best_metric} at phase_epoch={phase_best_epoch}"
                )
            if phase == "width":
                self.refresh_reference_from_student()
        return history, best_metric

    def state_payload(self, *, config: dict[str, Any], history: list[dict[str, float]], best_metric: float) -> dict[str, Any]:
        return {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": config,
            "dynabert_config": asdict(self.config),
            "history": history,
            "best_metric": float(best_metric),
            "phase_reports": self.phase_reports,
        }
