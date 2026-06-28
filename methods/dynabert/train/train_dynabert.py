#!/usr/bin/env python
"""Train DynaBERT-style width/depth adaptive baselines for AI-RAN benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import yaml

BASELINE_ROOT = Path(__file__).resolve().parents[1]


def sync_asset_root_env() -> None:
    asset_root = os.environ.get("RAN_BENCHMARK_ASSET_ROOT") or os.environ.get("AI_RAN_BENCHMARK_ROOT")
    if asset_root:
        os.environ.setdefault("RAN_BENCHMARK_ASSET_ROOT", asset_root)
        os.environ.setdefault("AI_RAN_BENCHMARK_ROOT", asset_root)


sync_asset_root_env()
_PYTHONPATH_ROOTS = [BASELINE_ROOT / "core"]
if os.environ.get("STRUJEPA_ROOT"):
    _PYTHONPATH_ROOTS.append(Path(os.environ["STRUJEPA_ROOT"]).expanduser())
for path in _PYTHONPATH_ROOTS:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dynabert_baseline.rewire import rewire_model_in_place  # noqa: E402
from dynabert_baseline.trainer import DynaBERTTrainer, DynaBERTTrainerConfig  # noqa: E402
from elastic_method.core.structures import ElasticizationSpec  # noqa: E402
from integrations.channel_estimation.strujepa import (  # noqa: E402
    ADA_DATA_CONFIG,
    ADA_PAPER_STRICT_CONFIG,
    ADA_STATIC_CHECKPOINT,
    AMMSE_CHECKPOINT,
    AMMSE_CONFIG,
    build_adafortitran_strujepa,
    build_ammse_strujepa,
    build_channel_estimation_loaders,
)
from integrations.traffic_forecasting.strujepa import (  # noqa: E402
    ITRANSFORMER_CHECKPOINT,
    ITRANSFORMER_CONFIG,
    build_itransformer_loaders,
    build_itransformer_strujepa,
)
from integrations.beamformer.strujepa import (  # noqa: E402
    BeamFormerTaskAdapter,
    build_loaders as build_beamformer_loaders,
    build_setting as build_beamformer_setting,
    elasticize_beamformer_estimator,
    load_original_estimator as load_beamformer_estimator,
    load_original_generator as load_beamformer_generator,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--width-epochs", type=int, default=-1)
    parser.add_argument("--depth-epochs", type=int, default=-1)
    parser.add_argument("--train-limit", type=int, default=-1)
    parser.add_argument("--val-limit", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--device", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--wifo-dataset", default="")
    parser.add_argument("--resume-checkpoint", default="")
    parser.add_argument("--resume-weights-only", action="store_true")
    return parser.parse_args()


def load_yaml(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    return yaml.safe_load(os.path.expandvars(text))


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if not requested or requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def build_spec(model: torch.nn.Module, elastic_cfg: dict[str, Any]) -> ElasticizationSpec:
    return ElasticizationSpec(
        stack_path=str(elastic_cfg.get("stack_path", "encoder")),
        block_family=str(model.metadata.family),
        width_multipliers=tuple(float(value) for value in elastic_cfg["width_multipliers"]),
        depth_multipliers=tuple(float(value) for value in elastic_cfg["depth_multipliers"]),
        width_only_epochs=0,
    )


def build_dynabert_config(config: dict[str, Any], args: argparse.Namespace) -> DynaBERTTrainerConfig:
    payload = dict(config.get("dynabert", {}))
    if args.width_epochs >= 0:
        payload["width_epochs"] = args.width_epochs
    if args.depth_epochs >= 0:
        payload["depth_epochs"] = args.depth_epochs
    return DynaBERTTrainerConfig(
        width_epochs=int(payload.get("width_epochs", 1)),
        depth_epochs=int(payload.get("depth_epochs", 1)),
        supervised_weight=float(payload.get("supervised_weight", 1.0)),
        width_output_weight=float(payload.get("width_output_weight", 1.0)),
        width_hidden_weight=float(payload.get("width_hidden_weight", 0.1)),
        depth_output_weight=float(payload.get("depth_output_weight", 1.0)),
        depth_hidden_weight=float(payload.get("depth_hidden_weight", 1.0)),
        gradient_clip_norm=float(payload.get("gradient_clip_norm", 1.0)),
        log_every_batches=int(payload.get("log_every_batches", 0)),
        validate_all_subnets=bool(payload.get("validate_all_subnets", False)),
        convergence_min_epochs=int(payload.get("convergence_min_epochs", 3)),
        convergence_patience=int(payload.get("convergence_patience", 2)),
        convergence_min_delta=float(payload.get("convergence_min_delta", 0.0)),
        require_convergence=bool(payload.get("require_convergence", False)),
        linear_lr_decay=bool(payload.get("linear_lr_decay", False)),
        reset_optimizer_between_phases=bool(payload.get("reset_optimizer_between_phases", False)),
    )


class LimitedLoader:
    def __init__(self, loader: Any, *, max_batches: int) -> None:
        self.loader = loader
        self.max_batches = max(0, int(max_batches))

    def __iter__(self):
        for index, batch in enumerate(self.loader):
            if index >= self.max_batches:
                break
            yield batch

    def __len__(self) -> int:
        base_len = len(self.loader) if hasattr(self.loader, "__len__") else self.max_batches
        return min(int(base_len), self.max_batches)


def maybe_limit_loader(loader: Any, limit: int) -> Any:
    if int(limit) <= 0:
        return loader
    return LimitedLoader(loader, max_batches=int(limit))


def load_resume_checkpoint(
    path: Path,
    *,
    trainer: DynaBERTTrainer,
    device: torch.device,
    weights_only: bool = False,
) -> tuple[list[dict[str, float]], float, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"resume checkpoint {path} is not a dictionary")
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint.get("model")))
    if not isinstance(state, dict):
        raise KeyError(f"resume checkpoint {path} does not contain model_state_dict")
    missing, unexpected = trainer.model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"resume checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    trainer.model.to(device)
    if not weights_only:
        optimizer_state = checkpoint.get("optimizer_state_dict")
        if isinstance(optimizer_state, dict):
            trainer.optimizer.load_state_dict(optimizer_state)
    if weights_only:
        return [], float("inf"), checkpoint
    history = checkpoint.get("history", [])
    if not isinstance(history, list):
        history = []
    best_metric = checkpoint.get("best_metric", float("inf"))
    try:
        best_metric = float(best_metric)
    except (TypeError, ValueError):
        best_metric = float("inf")
    return history, best_metric, checkpoint


def build_channel_task(config: dict[str, Any], args: argparse.Namespace):
    model_cfg = config["model"]
    training = config["training"]
    task = str(config["task"]).strip().lower()
    if task == "adafortitran":
        model, callback = build_adafortitran_strujepa(
            variant=str(model_cfg.get("variant", "paper_strict")),
            checkpoint_path=model_cfg.get("checkpoint_path", ADA_STATIC_CHECKPOINT),
            config_path=model_cfg.get("config_path", ADA_PAPER_STRICT_CONFIG),
        )
        loader_family = "adafortitran"
    elif task == "ammse":
        model, callback = build_ammse_strujepa(
            checkpoint_path=model_cfg.get("checkpoint_path", AMMSE_CHECKPOINT),
            config_path=model_cfg.get("config_path", AMMSE_CONFIG),
        )
        loader_family = "ammse"
    else:
        raise ValueError(f"unsupported channel task {task!r}")

    train_limit = int(training.get("train_limit", 0)) if args.train_limit < 0 else int(args.train_limit)
    val_limit = int(training.get("val_limit", 0)) if args.val_limit < 0 else int(args.val_limit)
    batch_size = int(args.batch_size or training.get("batch_size", 128))
    train_loader, val_loader = build_channel_estimation_loaders(
        model_family=loader_family,
        data_config_path=config.get("data_config", ADA_DATA_CONFIG),
        batch_size=batch_size,
        num_workers=int(training.get("num_workers", 0)),
        train_limit=train_limit,
        val_limit=val_limit,
        normalize_inputs=bool(training.get("normalize_inputs", True)),
    )
    metric_key = "nmse"
    return model, callback, train_loader, val_loader, metric_key, None


def build_traffic_task(config: dict[str, Any], args: argparse.Namespace):
    model_cfg = config["model"]
    training = config["training"]
    source_config_path = model_cfg.get("source_config_path", ITRANSFORMER_CONFIG)
    model, callback = build_itransformer_strujepa(
        config_path=source_config_path,
        checkpoint_path=model_cfg.get("checkpoint_path", ITRANSFORMER_CHECKPOINT),
    )
    train_limit = int(training.get("train_limit", 0)) if args.train_limit < 0 else int(args.train_limit)
    val_limit = int(training.get("val_limit", 0)) if args.val_limit < 0 else int(args.val_limit)
    batch_size = int(args.batch_size or training.get("batch_size", 64))
    train_loader, val_loader = build_itransformer_loaders(
        config_path=source_config_path,
        batch_size=batch_size,
        num_workers=int(training.get("num_workers", 0)),
        train_limit=train_limit,
        val_limit=val_limit,
    )
    return model, callback, train_loader, val_loader, "mae", None


def build_wifo_task(config: dict[str, Any], args: argparse.Namespace):
    from integrations.wifo.benchmark_paths import ensure_wifo_source_path, resolve_wifo_benchmark_paths
    from integrations.wifo.elastic_wifo import elasticize_wifo
    from integrations.wifo.strujepa_data import build_loader
    from integrations.wifo.strujepa_wifo import WiFoStruJEPACallback
    from scripts.run_wifo_strujepa import create_argparser, normalize_wifo_state_dict_for_base_model

    paths = resolve_wifo_benchmark_paths()
    ensure_wifo_source_path(paths)
    from model import WiFo_model  # type: ignore  # noqa: WPS433

    model_cfg = config["model"]
    training = config["training"]
    data_cfg = config.get("data", {})
    elastic_cfg = config["elastic"]

    wifo_args = create_argparser().parse_args([])
    for key, value in {
        "size": model_cfg.get("size", "small"),
        "patch_size": model_cfg.get("patch_size", getattr(wifo_args, "patch_size", 4)),
        "t_patch_size": model_cfg.get("t_patch_size", getattr(wifo_args, "t_patch_size", 4)),
        "pos_emb": model_cfg.get("pos_emb", getattr(wifo_args, "pos_emb", "SinCos_3D")),
        "mask_ratio": data_cfg.get("mask_ratio", getattr(wifo_args, "mask_ratio", 0.5)),
        "mask_strategy": data_cfg.get("mask_strategy", getattr(wifo_args, "mask_strategy", "random")),
        "task_specs": data_cfg.get("task_specs", getattr(wifo_args, "task_specs", "random:0.85,temporal:0.5,fre:0.5")),
        "width_multipliers": ",".join(str(value) for value in elastic_cfg["width_multipliers"]),
        "depth_multipliers": ",".join(str(value) for value in elastic_cfg["depth_multipliers"]),
        "seed": int(training.get("seed", 100)),
        "batch_size": int(args.batch_size or training.get("batch_size", 8)),
        "num_workers": int(training.get("num_workers", 4)),
    }.items():
        setattr(wifo_args, key, value)

    dataset_raw = args.wifo_dataset or str(data_cfg.get("dataset", "*".join(f"D{i}" for i in range(1, 17))))
    dataset_names = [name for name in dataset_raw.split("*") if name]
    train_loader = build_loader(
        dataset_names,
        root=str(data_cfg.get("train_data_root", paths.train_val_data)),
        split=str(data_cfg.get("train_split", "train")),
        batch_size=int(wifo_args.batch_size),
        shuffle=True,
        num_workers=int(wifo_args.num_workers),
    )
    val_loader = build_loader(
        dataset_names,
        root=str(data_cfg.get("val_data_root", paths.train_val_data)),
        split=str(data_cfg.get("val_split", "val")),
        batch_size=int(wifo_args.batch_size),
        shuffle=False,
        num_workers=int(wifo_args.num_workers),
    )
    train_limit = int(training.get("train_limit", 0)) if args.train_limit < 0 else int(args.train_limit)
    val_limit = int(training.get("val_limit", 0)) if args.val_limit < 0 else int(args.val_limit)
    train_loader = maybe_limit_loader(train_loader, train_limit)
    val_loader = maybe_limit_loader(val_loader, val_limit)

    base_model = WiFo_model(args=wifo_args)
    checkpoint_path = Path(model_cfg.get("checkpoint_path") or paths.original_weights / f"wifo_{wifo_args.size}.pkl")
    loaded = torch.load(checkpoint_path, map_location="cpu")
    state_dict = loaded.get("model_state_dict", loaded) if isinstance(loaded, dict) else loaded
    state_dict = normalize_wifo_state_dict_for_base_model(state_dict)
    missing, unexpected = base_model.load_state_dict(state_dict, strict=False)
    print(f"loaded WiFo checkpoint={checkpoint_path} missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    model = elasticize_wifo(
        base_model,
        width_multipliers=tuple(float(value) for value in elastic_cfg["width_multipliers"]),
        depth_multipliers=tuple(float(value) for value in elastic_cfg["depth_multipliers"]),
        width_only_epochs=0,
        copy_model=True,
    )
    callback = WiFoStruJEPACallback(
        representation_dim=model.model.embed_dim,
        mask_ratio=float(data_cfg.get("mask_ratio", 0.5)),
        mask_strategy=str(data_cfg.get("mask_strategy", "random")),
        task_specs=str(data_cfg.get("task_specs", "random:0.85,temporal:0.5,fre:0.5")),
        base_seed=int(training.get("seed", 100)),
        align_masked_only=bool(data_cfg.get("align_masked_only", True)),
    )
    return model, callback, train_loader, val_loader, "nmse", vars(wifo_args)


def build_beamformer_task(config: dict[str, Any], args: argparse.Namespace):
    model_cfg = config.get("model", {})
    training = config["training"]
    data_cfg = config.get("data", {})
    elastic_cfg = config["elastic"]
    device = resolve_device(str(training.get("device", "auto")))

    setting_kwargs = {}
    if data_cfg.get("csi_root"):
        setting_kwargs["csi_root"] = data_cfg["csi_root"]
    if model_cfg.get("weight_root"):
        setting_kwargs["weight_root"] = model_cfg["weight_root"]
    if model_cfg.get("source_root"):
        setting_kwargs["source_root"] = model_cfg["source_root"]
    setting = build_beamformer_setting(**setting_kwargs)
    batch_size = int(args.batch_size or training.get("batch_size", 2))
    train_limit = int(training.get("train_limit", 0)) if args.train_limit < 0 else int(args.train_limit)
    val_limit = int(training.get("val_limit", 0)) if args.val_limit < 0 else int(args.val_limit)
    train_loader, val_loader = build_beamformer_loaders(
        setting,
        batch_size=batch_size,
        num_workers=int(training.get("num_workers", 0)),
        train_split=str(data_cfg.get("train_split", "t16x16_r2x1_train")),
        val_split=str(data_cfg.get("val_split", "t16x16_r2x1_test_small")),
        train_limit=train_limit,
        val_limit=val_limit,
    )
    estimator = load_beamformer_estimator(setting)
    model, _spec = elasticize_beamformer_estimator(
        estimator,
        width_multipliers=tuple(float(value) for value in elastic_cfg["width_multipliers"]),
        depth_multipliers=tuple(float(value) for value in elastic_cfg["depth_multipliers"]),
        copy_model=False,
    )
    generator = load_beamformer_generator(setting, device)
    callback = BeamFormerTaskAdapter(setting, generator=generator, device=device)
    task_args = {
        "source_root": str(model_cfg.get("source_root", "")),
        "weight_root": str(model_cfg.get("weight_root", "")),
        "csi_root": str(data_cfg.get("csi_root", "")),
        "train_split": str(data_cfg.get("train_split", "t16x16_r2x1_train")),
        "val_split": str(data_cfg.get("val_split", "t16x16_r2x1_test_small")),
    }
    return model, callback, train_loader, val_loader, "rss_loss_db", task_args


def build_task(config: dict[str, Any], args: argparse.Namespace):
    task = str(config["task"]).strip().lower()
    if task in {"adafortitran", "ammse"}:
        return build_channel_task(config, args)
    if task == "itransformer":
        return build_traffic_task(config, args)
    if task == "wifo":
        return build_wifo_task(config, args)
    if task == "beamformer":
        return build_beamformer_task(config, args)
    raise ValueError(f"unsupported task {task!r}")


def main() -> int:
    args = parse_args()
    config = load_yaml(args.config)
    training = config.setdefault("training", {})
    if args.device:
        training["device"] = args.device
    if args.output_dir:
        training["output_dir"] = args.output_dir
    if args.resume_checkpoint:
        training["resume_checkpoint"] = args.resume_checkpoint
    dynabert_payload = dict(config.get("dynabert", {}))
    depth_selection = str(dynabert_payload.get("depth_selection", "")).strip()
    if depth_selection:
        os.environ["STRUJEPA_DEPTH_SELECTION"] = depth_selection
    seed = int(training.get("seed", 13))
    set_seed(seed)
    device = resolve_device(str(training.get("device", "auto")))
    model, callback, train_loader, val_loader, metric_key, task_args = build_task(config, args)
    spec = build_spec(model, config["elastic"])
    rewire_report = rewire_model_in_place(
        model,
        mode=str(dynabert_payload.get("rewire", "norm")),
        callback=callback,
        loader=val_loader,
        device=device,
        max_batches=int(dynabert_payload.get("rewire_batches", 0)),
    )
    set_seed(seed)
    metric_key = str(dynabert_payload.get("selection_metric", metric_key))

    output_dir = Path(training["output_dir"]).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "resolved_config.json", config)
    save_json(output_dir / "rewire_report.json", rewire_report.__dict__)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "task": config["task"],
                    "device": str(device),
                    "metadata": vars(model.metadata),
                    "spec": {
                        "width_multipliers": list(spec.width_multipliers),
                        "depth_multipliers": list(spec.depth_multipliers),
                    },
                    "rewire": rewire_report.__dict__,
                    "output_dir": str(output_dir),
                },
                indent=2,
            )
        )
        return 0

    dynabert_cfg = build_dynabert_config(config, args)
    trainer = DynaBERTTrainer(
        model,
        callback,
        spec=spec,
        config=dynabert_cfg,
        device=device,
    )
    trainer.optimizer = torch.optim.AdamW(
        trainer.model.parameters(),
        lr=float(training.get("learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 1e-4)),
    )
    scheduler = None
    lr_gamma = float(training.get("lr_gamma", 1.0))
    if not dynabert_cfg.linear_lr_decay and abs(lr_gamma - 1.0) > 1e-12:
        scheduler = torch.optim.lr_scheduler.ExponentialLR(trainer.optimizer, gamma=lr_gamma)

    resume_checkpoint = str(training.get("resume_checkpoint", "")).strip()
    history: list[dict[str, float]] = []
    best_metric = float("inf")
    if resume_checkpoint:
        history, best_metric, _checkpoint = load_resume_checkpoint(
            Path(resume_checkpoint).expanduser(),
            trainer=trainer,
            device=device,
            weights_only=bool(args.resume_weights_only),
        )

    def save_checkpoint(kind: str, epoch: int, phase: str, current_history: list[dict[str, float]], best_metric: float) -> None:
        payload = trainer.state_payload(config=config, history=current_history, best_metric=best_metric)
        payload.update(
            {
                "epoch": int(epoch),
                "phase": phase,
                "task": str(config["task"]),
                "args": task_args,
                "rewire_report": rewire_report.__dict__,
            }
        )
        torch.save(payload, output_dir / f"dynabert_{kind}.pt")
        save_json(
            output_dir / "train_history.partial.json",
            {"history": current_history, "best_metric": best_metric, "phase_reports": trainer.phase_reports},
        )
        save_json(output_dir / "phase_reports.partial.json", {"phase_reports": trainer.phase_reports})

    history, best_metric = trainer.fit(
        train_loader,
        val_loader=val_loader,
        validate_every=int(training.get("validate_every", 1)),
        metric_key=metric_key,
        scheduler=scheduler,
        checkpoint_callback=save_checkpoint,
        initial_history=history,
        initial_best_metric=best_metric,
    )
    save_checkpoint("last", int(history[-1]["epoch"]) if history else 0, str(history[-1].get("phase", "none")) if history else "none", history, best_metric)
    save_json(
        output_dir / "train_history.json",
        {"history": history, "best_metric": best_metric, "phase_reports": trainer.phase_reports},
    )
    save_json(output_dir / "phase_reports.json", {"phase_reports": trainer.phase_reports})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
