"""Benchmark builders and task callbacks for MatFormer runs."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
from types import SimpleNamespace
from typing import Any
import sys

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .core import MatFormerMetadata, patch_perceiver_io_latent_stack, patch_timm_mlp_stack, patch_torch_encoder_stack


def _benchmark_root() -> Path:
    asset_root = os.environ.get("RAN_BENCHMARK_ASSET_ROOT") or os.environ.get("AI_RAN_BENCHMARK_ROOT")
    if asset_root:
        os.environ.setdefault("RAN_BENCHMARK_ASSET_ROOT", asset_root)
        os.environ.setdefault("AI_RAN_BENCHMARK_ROOT", asset_root)
        return Path(asset_root).expanduser()
    return Path("${RAN_BENCHMARK_ASSET_ROOT}")


BENCHMARK_ROOT = _benchmark_root()
SOURCE_ROOT = BENCHMARK_ROOT / "source_snapshots"
CHANNEL_SOURCE_ROOT = SOURCE_ROOT / "channel_estimation"
TRAFFIC_SOURCE_ROOT = SOURCE_ROOT / "traffic_forecasting"
WIFO_SOURCE_ROOT = SOURCE_ROOT / "wifo" / "src"
ADAFORTITRAN_PUBLIC_ROOT = CHANNEL_SOURCE_ROOT / "upstream_public" / "adafortitran_public"
STRUJEPA_ROOT = Path(os.environ.get("STRUJEPA_ROOT", "${STRUJEPA_ROOT}")).expanduser()


def load_yaml(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    return yaml.safe_load(os.path.expandvars(text))


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if not requested or requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def ensure_path(path: Path) -> None:
    if "$" in str(path):
        return
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)


def ensure_channel_source() -> None:
    ensure_path(SOURCE_ROOT)
    ensure_path(CHANNEL_SOURCE_ROOT)


def ensure_adafortitran_public_source() -> None:
    ensure_path(ADAFORTITRAN_PUBLIC_ROOT)


def ensure_traffic_source() -> None:
    ensure_path(SOURCE_ROOT)
    ensure_path(TRAFFIC_SOURCE_ROOT)


def ensure_wifo_source() -> None:
    ensure_path(WIFO_SOURCE_ROOT)


def load_checkpoint_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    try:
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    except ModuleNotFoundError as exc:
        if exc.name != "src":
            raise
        ensure_path(CHANNEL_SOURCE_ROOT / "upstream_public" / "adafortitran_public")
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                if value and all(str(name).startswith("model.") for name in value):
                    return {str(name).removeprefix("model."): tensor for name, tensor in value.items()}
                return value
        if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
            return checkpoint
    raise KeyError(f"unsupported checkpoint format: {path}")


def _convert_public_adafortitran_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not any(key.startswith("pilot_upsampler.") for key in state_dict):
        return state_dict
    replacements = (
        ("pilot_upsampler.", "upsampler.linear."),
        ("initial_enhancer.conv_block.", "initial_enhancer.net."),
        ("transformer_encoder.linear_1.", "transformer_encoder.input_proj."),
        ("transformer_encoder.positional_encoding.", "transformer_encoder.position."),
        ("transformer_encoder.transformer.layers.", "transformer_encoder.layers."),
        ("transformer_encoder.linear_2.", "transformer_encoder.output_proj."),
        ("final_refiner.conv_block.", "final_refiner.net."),
    )
    converted: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        converted_key = str(key).removeprefix("module.")
        for old, new in replacements:
            if converted_key.startswith(old):
                converted_key = new + converted_key[len(old) :]
                break
        converted[converted_key] = value
    return converted


def batch_nmse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dims = tuple(range(1, prediction.ndim))
    numerator = torch.sum((prediction - target) ** 2, dim=dims)
    denominator = torch.sum(target**2, dim=dims).clamp_min(1e-12)
    return torch.mean(numerator / denominator)


def metadata_conditioning(metadata_list: list[dict[str, Any]], *, device: torch.device):
    if not metadata_list:
        return None
    snr = torch.tensor([float(item["snr"]) for item in metadata_list], device=device, dtype=torch.float32)
    delay_spread = torch.tensor(
        [float(item["delay_spread"]) for item in metadata_list],
        device=device,
        dtype=torch.float32,
    )
    doppler = torch.tensor([float(item["doppler"]) for item in metadata_list], device=device, dtype=torch.float32)
    return snr, delay_spread, doppler


@dataclass
class ModelBundle:
    benchmark: str
    display_model: str
    model: nn.Module
    callback: Any
    metadata: MatFormerMetadata
    cost: dict[str, Any]
    metric_key: str
    metric_label: str
    lower_is_better: bool
    source: dict[str, Any]


class DenseChannelCallback:
    def __init__(
        self,
        *,
        family: str,
        target_key: str,
        use_conditioning: bool = False,
        use_noise_var: bool = False,
    ) -> None:
        self.family = str(family)
        self.target_key = str(target_key)
        self.use_conditioning = bool(use_conditioning)
        self.use_noise_var = bool(use_noise_var)

    def prepare_batches(self, raw_batch: dict[str, Any], *, device: torch.device, **_: Any) -> list[dict[str, Any]]:
        pilot_vector = raw_batch["pilot_vector"].to(device=device, dtype=torch.float32, non_blocking=True)
        targets = raw_batch[self.target_key].to(device=device, dtype=torch.float32, non_blocking=True)
        if self.family == "ammse":
            kwargs: dict[str, Any] = {}
            if self.use_noise_var:
                kwargs["noise_var"] = raw_batch["noise_var"].to(device=device, dtype=torch.float32, non_blocking=True)
            return [{"args": (pilot_vector,), "kwargs": kwargs, "targets": targets}]
        kwargs = {"pilot_vector": pilot_vector}
        if self.use_conditioning:
            kwargs["conditioning"] = metadata_conditioning(raw_batch.get("metadata", []), device=device)
        return [{"args": (), "kwargs": kwargs, "targets": targets}]

    def loss(self, output: Any, batch: dict[str, Any]) -> torch.Tensor:
        prediction = output[0] if isinstance(output, tuple) else output
        return torch.mean((prediction - batch["targets"]) ** 2)

    def metrics(self, output: Any, batch: dict[str, Any]) -> dict[str, float]:
        prediction = output[0] if isinstance(output, tuple) else output
        target = batch["targets"]
        diff = prediction - target
        mse = float(torch.mean(diff**2).detach().item())
        mae = float(torch.mean(torch.abs(diff)).detach().item())
        nmse = float(batch_nmse(prediction, target).detach().item())
        return {"mse": mse, "mae": mae, "nmse": nmse}

    def batch_size(self, batch: dict[str, Any]) -> int:
        return int(batch["targets"].shape[0])


class TrafficCallback:
    def prepare_batches(self, raw_batch: dict[str, Any], *, device: torch.device, **_: Any) -> list[dict[str, Any]]:
        inputs = raw_batch["inputs"].to(device=device, dtype=torch.float32, non_blocking=True)
        targets = raw_batch["targets"].to(device=device, dtype=torch.float32, non_blocking=True)
        return [{"args": (inputs,), "kwargs": {}, "targets": targets, "inputs": inputs}]

    def loss(self, output: Any, batch: dict[str, Any]) -> torch.Tensor:
        prediction = output[0] if isinstance(output, tuple) else output
        return torch.mean((prediction - batch["targets"]) ** 2)

    def metrics(self, output: Any, batch: dict[str, Any]) -> dict[str, float]:
        prediction = output[0] if isinstance(output, tuple) else output
        diff = prediction - batch["targets"]
        mse = float(torch.mean(diff**2).detach().item())
        mae = float(torch.mean(torch.abs(diff)).detach().item())
        rmse = float(torch.sqrt(torch.mean(diff**2)).detach().item())
        return {"mse": mse, "mae": mae, "rmse": rmse}

    def batch_size(self, batch: dict[str, Any]) -> int:
        return int(batch["targets"].shape[0])


class BeamFormerCallback:
    def __init__(self, delegate: Any) -> None:
        self.delegate = delegate

    def _ensure_device(self, device: torch.device) -> None:
        requested = torch.device(device)
        if torch.device(self.delegate.device) == requested:
            return
        generator = self.delegate.generator.to(requested)
        self.delegate = self.delegate.__class__(self.delegate.setting, generator=generator, device=requested)

    def prepare_batches(self, raw_batch: Any, *, device: torch.device, epoch: int = 0, batch_index: int = 0) -> list[dict[str, Any]]:
        del epoch, batch_index
        self._ensure_device(device)
        batch = self.delegate.prepare_batch(raw_batch, device)
        return [
            {
                "args": batch["model_args"],
                "kwargs": batch["model_kwargs"],
                "target": batch["target"],
                "query_rss": batch["query_rss"],
                "scale": batch["scale"],
                "task": "beamformer",
            }
        ]

    @staticmethod
    def _prediction(output: Any) -> torch.Tensor:
        return output[0] if isinstance(output, tuple) else output

    def loss(self, output: Any, batch: dict[str, Any]) -> torch.Tensor:
        return torch.mean((self._prediction(output) - batch["target"]) ** 2)

    def metrics(self, output: Any, batch: dict[str, Any]) -> dict[str, float]:
        prediction = self._prediction(output)
        target = batch["target"]
        diff = prediction - target
        mse = float(torch.mean(diff**2).detach().item())
        mae = float(torch.mean(torch.abs(diff)).detach().item())
        pred_idx = torch.argmax(prediction, dim=1)
        target_at_pred = torch.gather(batch["query_rss"], 1, pred_idx.view(-1, 1)).squeeze(1).clamp_min(1e-12)
        oracle = torch.max(batch["query_rss"], dim=1).values.clamp_min(1e-12)
        rss_loss_db = 10.0 * torch.log10(oracle) - 10.0 * torch.log10(target_at_pred)
        return {
            "spectrum_mse": mse,
            "spectrum_mae": mae,
            "rss_loss_db": float(torch.mean(rss_loss_db).detach().item()),
        }

    def batch_size(self, batch: dict[str, Any]) -> int:
        return int(batch["target"].shape[0])


def _parse_task_specs(raw: str) -> tuple[tuple[str, float], ...]:
    specs: list[tuple[str, float]] = []
    for item in str(raw).split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            name, ratio = item.split(":", 1)
            specs.append((name.strip(), float(ratio)))
        else:
            specs.append((item, 0.5))
    return tuple(specs or (("random", 0.5),))


def _to_wifo_input(batch: Any, *, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(batch):
        tensor = batch
    elif isinstance(batch, (list, tuple)) and batch and torch.is_tensor(batch[0]):
        tensor = torch.stack(list(batch), dim=0)
    else:
        raise TypeError(f"unsupported WiFo batch type: {type(batch)!r}")
    return tensor.to(device=device, dtype=torch.float32, non_blocking=True)


class WiFoCallback:
    def __init__(self, *, task_specs: str, base_seed: int) -> None:
        self.task_specs = _parse_task_specs(task_specs)
        self.base_seed = int(base_seed)

    def prepare_batches(
        self,
        raw_batch: Any,
        *,
        device: torch.device,
        epoch: int = 0,
        batch_index: int = 0,
    ) -> list[dict[str, Any]]:
        inputs = _to_wifo_input(raw_batch, device=device)
        seed_base = self.base_seed * 1_000_000 + int(epoch) * 10_000 + int(batch_index) * 100
        batches = []
        for task_index, (strategy, ratio) in enumerate(self.task_specs):
            batches.append(
                {
                    "args": (inputs,),
                    "kwargs": {
                        "mask_ratio": float(ratio),
                        "mask_strategy": str(strategy),
                        "seed": int(seed_base + task_index),
                    },
                    "inputs": inputs,
                    "task": str(strategy),
                    "mask_ratio": float(ratio),
                }
            )
        return batches

    def loss(self, output: Any, batch: dict[str, Any]) -> torch.Tensor:
        if not isinstance(output, tuple) or len(output) < 1:
            raise TypeError("WiFo output must be the original tuple")
        return output[0]

    def metrics(self, output: Any, batch: dict[str, Any]) -> dict[str, float]:
        if not isinstance(output, tuple) or len(output) != 5:
            raise TypeError("WiFo output must be (loss1, loss2, pred, target, mask)")
        loss1, _, pred, target, mask = output
        squared_error = (torch.abs(pred - target) ** 2).mean(dim=-1)
        target_energy = (torch.abs(target) ** 2).mean(dim=-1).clamp_min(1e-8)
        mask = mask.to(dtype=squared_error.dtype)
        nmse = ((squared_error * mask).sum(dim=1) / (target_energy * mask).sum(dim=1).clamp_min(1e-8)).mean()
        return {"nmse": float(nmse.detach().item()), "recon_loss": float(loss1.detach().item())}

    def batch_size(self, batch: dict[str, Any]) -> int:
        return int(batch["inputs"].shape[0])


def _ada_model_config(model_cfg: dict[str, Any]) -> dict[str, Any]:
    use_channel_adaptation = bool(model_cfg.get("use_channel_adaptation", False))
    return {
        "num_subcarriers": int(model_cfg.get("num_subcarriers", 120)),
        "num_symbols": int(model_cfg.get("num_symbols", 14)),
        "input_channels": int(model_cfg.get("input_channels", 4)),
        "output_channels": int(model_cfg.get("output_channels", 2)),
        "pilot_vector_length": int(model_cfg.get("pilot_vector_length", 80)),
        "d_enc": int(model_cfg.get("d_enc", 32)),
        "encoder_layers": int(model_cfg.get("encoder_layers", 6)),
        "num_heads": int(model_cfg.get("num_heads", 4)),
        "ffn_dim": int(model_cfg.get("ffn_dim", 64)),
        "activation": str(model_cfg.get("activation", "gelu")),
        "dropout": float(model_cfg.get("dropout", 0.1)),
        "max_seq_len": int(model_cfg.get("max_seq_len", 512)),
        "pos_encoding_type": str(model_cfg.get("pos_encoding_type", "learnable")),
        "patch_subcarriers": int(model_cfg.get("patch_subcarriers", 3)),
        "patch_symbols": int(model_cfg.get("patch_symbols", 2)),
        "shallow_channels": int(model_cfg.get("shallow_channels", 8)),
        "hidden_channels": int(model_cfg.get("hidden_channels", 32)),
        "use_channel_adaptation": use_channel_adaptation,
        "channel_adaptivity_hidden_sizes": tuple(
            int(value) for value in model_cfg.get("channel_adaptivity_hidden_sizes", [7, 42, 560])
        )
        if use_channel_adaptation
        else None,
        "adaptive_token_length": (
            int(model_cfg["adaptive_token_length"])
            if model_cfg.get("adaptive_token_length") is not None
            else None
        ),
    }


def build_adafortitran_bundle(config: dict[str, Any]) -> ModelBundle:
    ensure_channel_source()
    ensure_adafortitran_public_source()
    from channel_estimation.models.adafortitran import AdaFortiTranBackbone, AdaFortiTranConfig  # noqa: WPS433

    model_cfg_path = Path(config["model"]["config_path"])
    train_cfg = load_yaml(model_cfg_path)
    model_config = _ada_model_config(train_cfg["model"])
    model = AdaFortiTranBackbone(AdaFortiTranConfig(**model_config))
    checkpoint_path = Path(config["model"]["checkpoint_path"])
    state = _convert_public_adafortitran_state_dict(load_checkpoint_state_dict(checkpoint_path))
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"AdaFortiTran checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    metadata = patch_torch_encoder_stack(model, "transformer_encoder.layers")
    patch_count = (model_config["num_subcarriers"] // model_config["patch_subcarriers"]) * (
        model_config["num_symbols"] // model_config["patch_symbols"]
    )
    callback = DenseChannelCallback(
        family="adafortitran",
        target_key="target",
        use_conditioning=bool(model_config["use_channel_adaptation"]),
    )
    return ModelBundle(
        benchmark="adafortitran",
        display_model="AdaFortiTran",
        model=model,
        callback=callback,
        metadata=metadata,
        cost={"kind": "adafortitran", "seq_len": int(patch_count), "passes": 1},
        metric_key="mse_db",
        metric_label="MSE (dB)",
        lower_is_better=True,
        source={"config_path": str(model_cfg_path), "checkpoint_path": str(checkpoint_path)},
    )


def build_ammse_bundle(config: dict[str, Any]) -> ModelBundle:
    ensure_channel_source()
    from channel_estimation.models.ammse_rank_adaptive import (  # noqa: WPS433
        AMMSERankAdaptiveConfig,
        AMMSERankAdaptiveModel,
    )

    model_cfg_path = Path(config["model"]["config_path"])
    train_cfg = load_yaml(model_cfg_path)
    model_cfg = dict(train_cfg["model"])
    model_cfg.pop("architecture", None)
    model = AMMSERankAdaptiveModel(AMMSERankAdaptiveConfig(**model_cfg))
    checkpoint_path = Path(config["model"]["checkpoint_path"])
    state = load_checkpoint_state_dict(checkpoint_path)
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"A-MMSE checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    freq_layers = int(model_cfg["frequency_layers"])
    temp_layers = int(model_cfg["temporal_layers"])
    total_layers = freq_layers + temp_layers
    freq_meta = patch_torch_encoder_stack(
        model,
        "encoder.frequency_encoder",
        layer_offset=0,
        total_layers_override=total_layers,
    )
    patch_torch_encoder_stack(
        model,
        "encoder.temporal_encoder",
        layer_offset=freq_layers,
        total_layers_override=total_layers,
    )
    metadata = MatFormerMetadata(
        family="ammse_matformer",
        total_layers=total_layers,
        max_ffn_dim=freq_meta.max_ffn_dim,
        d_model=freq_meta.d_model,
        num_heads=freq_meta.num_heads,
    )
    callback = DenseChannelCallback(family="ammse", target_key="target_full_grid", use_noise_var=True)
    return ModelBundle(
        benchmark="ammse",
        display_model="A-MMSE",
        model=model,
        callback=callback,
        metadata=metadata,
        cost={
            "kind": "ammse",
            "frequency_layers": freq_layers,
            "temporal_layers": temp_layers,
            "pilot_subcarrier_tokens": int(model_cfg["pilot_subcarrier_tokens"]),
            "pilot_symbol_tokens": int(model_cfg["pilot_symbol_tokens"]),
        },
        metric_key="mse_db",
        metric_label="MSE (dB)",
        lower_is_better=True,
        source={"config_path": str(model_cfg_path), "checkpoint_path": str(checkpoint_path)},
    )


def build_itransformer_bundle(config: dict[str, Any]) -> ModelBundle:
    ensure_traffic_source()
    from traffic_forecasting.data import load_manifest  # noqa: WPS433
    from traffic_forecasting.models import ITransformerConfig, ITransformerModel  # noqa: WPS433

    source_config_path = Path(config["model"]["source_config_path"])
    source_config = load_yaml(source_config_path)
    manifest = load_manifest(source_config)
    checkpoint_path = Path(config["model"]["checkpoint_path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_config = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    model_cfg = dict(source_config.get("model", {}))
    if isinstance(checkpoint_config, dict):
        model_cfg.update(checkpoint_config.get("model", {}))
    model = ITransformerModel(
        ITransformerConfig(
            num_regions=int(manifest["top_k_regions"]),
            context_len=int(manifest["context_len"]),
            horizon=int(manifest["horizon"]),
            d_model=int(model_cfg.get("d_model", 128)),
            depth=int(model_cfg.get("depth", 4)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            ffn_dim=int(model_cfg.get("ffn_dim", 256)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    )
    state = load_checkpoint_state_dict(checkpoint_path)
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"iTransformer checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    metadata = patch_torch_encoder_stack(model, "encoder")
    return ModelBundle(
        benchmark="itransformer",
        display_model="iTransformer",
        model=model,
        callback=TrafficCallback(),
        metadata=metadata,
        cost={"kind": "itransformer", "num_regions": int(model.config.num_regions)},
        metric_key="mae",
        metric_label="MAE (normalized)",
        lower_is_better=True,
        source={"source_config_path": str(source_config_path), "checkpoint_path": str(checkpoint_path)},
    )


class ChannelTensorDataset(Dataset):
    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor

    def __len__(self) -> int:
        return int(self.tensor.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.tensor[index].unsqueeze(0)


class SequentialLoader:
    def __init__(self, loaders: list[DataLoader], *, shuffle_loader_order: bool = False) -> None:
        self.loaders = list(loaders)
        self.shuffle_loader_order = bool(shuffle_loader_order)

    def __iter__(self):
        ordered = list(self.loaders)
        if self.shuffle_loader_order:
            random.shuffle(ordered)
        for loader in ordered:
            yield from loader

    def __len__(self) -> int:
        return sum(len(loader) for loader in self.loaders)


def _wifo_split_filename(split: str) -> str:
    return {"train": "X_train.mat", "val": "X_val.mat", "test": "X_test.mat"}[str(split).lower()]


def _wifo_preferred_keys(split: str) -> tuple[str, ...]:
    return {
        "train": ("X_train", "X", "X_val", "X_test"),
        "val": ("X_val", "X_valid", "X", "X_test"),
        "test": ("X_test", "X_val", "X"),
    }[str(split).lower()]


def _read_wifo_h5_array(mat_path: Path, preferred: tuple[str, ...], limit: int = 0) -> np.ndarray:
    import h5py  # noqa: WPS433

    with h5py.File(mat_path, "r") as handle:
        dataset = None
        for key in preferred:
            if key in handle and hasattr(handle[key], "shape"):
                dataset = handle[key]
                break
        if dataset is None:
            for value in handle.values():
                if hasattr(value, "shape"):
                    dataset = value
                    break
        if dataset is None:
            raise KeyError(f"no array dataset found in {mat_path}")
        samples = int(dataset.shape[-1])
        if int(limit) > 0:
            samples = min(samples, int(limit))
        raw = dataset[..., :samples]
        if raw.dtype.fields and {"real", "imag"}.issubset(raw.dtype.fields):
            array = raw["real"] + 1j * raw["imag"]
        else:
            array = np.asarray(raw)
        return np.transpose(array, axes=tuple(range(array.ndim - 1, -1, -1)))


def read_wifo_sample_count(mat_path: str | Path, *, split: str) -> int:
    import h5py  # noqa: WPS433

    mat_path = Path(mat_path)
    preferred = _wifo_preferred_keys(split)
    try:
        with h5py.File(mat_path, "r") as handle:
            for key in preferred:
                if key in handle and hasattr(handle[key], "shape"):
                    return int(handle[key].shape[-1])
            for value in handle.values():
                if hasattr(value, "shape"):
                    return int(value.shape[-1])
    except OSError:
        pass
    return int(load_wifo_tensor(mat_path, split=split).shape[0])


def load_wifo_tensor(mat_path: str | Path, *, split: str, limit: int = 0) -> torch.Tensor:
    ensure_wifo_source()
    from data_io import extract_first_array, load_mat_file  # noqa: WPS433

    mat_path = Path(mat_path)
    preferred = _wifo_preferred_keys(split)
    try:
        array = _read_wifo_h5_array(mat_path, preferred, limit=int(limit))
    except OSError:
        mat_data = load_mat_file(mat_path)
        array = extract_first_array(mat_data, preferred)
        if int(limit) > 0:
            array = array[: int(limit)]
    real = torch.as_tensor(np.asarray(np.real(array), dtype=np.float32)).unsqueeze(1)
    imag = torch.as_tensor(np.asarray(np.imag(array), dtype=np.float32)).unsqueeze(1)
    return torch.cat((real, imag), dim=1).float()


class LazyWiFoSplitLoader:
    def __init__(
        self,
        name: str,
        mat_path: Path,
        *,
        split: str,
        batch_size: int,
        shuffle: bool,
        num_workers: int,
        limit: int = 0,
    ) -> None:
        self.name = name
        self.mat_path = Path(mat_path)
        self.split = str(split)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.num_workers = int(num_workers)
        self.limit = int(limit)
        self._sample_count: int | None = None

    @property
    def sample_count(self) -> int:
        if self._sample_count is None:
            count = read_wifo_sample_count(self.mat_path, split=self.split)
            if self.limit > 0:
                count = min(count, self.limit)
            self._sample_count = int(count)
        return self._sample_count

    def __iter__(self):
        tensor = load_wifo_tensor(self.mat_path, split=self.split, limit=self.limit)
        print(f"loaded WiFo split={self.split} dataset={self.name} shape={tuple(tensor.shape)}", flush=True)
        loader = DataLoader(
            ChannelTensorDataset(tensor),
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
        )
        yield from loader

    def __len__(self) -> int:
        return int(math.ceil(self.sample_count / max(self.batch_size, 1)))


def build_wifo_loader(
    dataset_names: list[str],
    *,
    root: str | Path,
    split: str,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    limit: int = 0,
):
    filename = _wifo_split_filename(split)
    loaders: list[DataLoader] = []
    for name in dataset_names:
        loaders.append(
            LazyWiFoSplitLoader(
                name,
                Path(root) / name / filename,
                split=split,
                batch_size=batch_size,
                shuffle=bool(shuffle),
                num_workers=int(num_workers),
                limit=int(limit),
            )
        )
    if len(loaders) == 1:
        return loaders[0]
    return SequentialLoader(loaders, shuffle_loader_order=bool(shuffle))


def normalize_wifo_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if any(str(key).startswith("model.") for key in state_dict):
        return {
            str(key).removeprefix("model."): value
            for key, value in state_dict.items()
            if str(key).startswith("model.")
        }
    return state_dict


def unwrap_wifo_checkpoint(checkpoint: Any, checkpoint_path: Path) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise KeyError(f"unsupported WiFo checkpoint format: {checkpoint_path}")
    for key in ("model_state_dict", "state_dict", "model"):
        state = checkpoint.get(key)
        if isinstance(state, dict):
            return state
    if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint
    raise KeyError(f"unsupported WiFo checkpoint format: {checkpoint_path}")


def build_wifo_bundle(config: dict[str, Any]) -> ModelBundle:
    ensure_wifo_source()
    from model import WiFo_model  # noqa: WPS433

    model_cfg = config["model"]
    args = SimpleNamespace(
        size=str(model_cfg.get("size", "small")),
        patch_size=int(model_cfg.get("patch_size", 4)),
        t_patch_size=int(model_cfg.get("t_patch_size", 4)),
        no_qkv_bias=int(model_cfg.get("no_qkv_bias", 0)),
        pos_emb=str(model_cfg.get("pos_emb", "SinCos_3D")),
    )
    model = WiFo_model(args=args)
    checkpoint_path = Path(
        model_cfg.get(
            "checkpoint_path",
            BENCHMARK_ROOT / f"benchmarks/channel_prediction/wifo/assets/original_weights/wifo_{args.size}.pkl",
        )
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = unwrap_wifo_checkpoint(checkpoint, checkpoint_path)
    missing, unexpected = model.load_state_dict(normalize_wifo_state_dict(state), strict=False)
    print(f"WiFo load missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    metadata = patch_timm_mlp_stack(model, "blocks")
    size_label = str(model_cfg.get("display_model", f"WiFo {args.size}"))
    return ModelBundle(
        benchmark="wifo",
        display_model=size_label,
        model=model,
        callback=WiFoCallback(
            task_specs=str(config.get("data", {}).get("task_specs", "temporal:0.5,fre:0.5")),
            base_seed=int(config.get("training", {}).get("seed", 100)),
        ),
        metadata=metadata,
        cost={
            "kind": "wifo",
            "embed_dim": int(model.embed_dim),
            "num_heads": int(model.num_heads),
            "patch_size": int(args.patch_size),
            "t_patch_size": int(args.t_patch_size),
        },
        metric_key="nmse",
        metric_label="NMSE",
        lower_is_better=True,
        source={"checkpoint_path": str(checkpoint_path), "size": args.size},
    )


def build_beamformer_bundle(config: dict[str, Any]) -> ModelBundle:
    ensure_path(STRUJEPA_ROOT)
    from integrations.beamformer.strujepa import (  # noqa: WPS433
        BeamFormerTaskAdapter,
        build_setting,
        load_original_estimator,
        load_original_generator,
    )

    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    setting_kwargs = {}
    if data_cfg.get("csi_root"):
        setting_kwargs["csi_root"] = data_cfg["csi_root"]
    if model_cfg.get("weight_root"):
        setting_kwargs["weight_root"] = model_cfg["weight_root"]
    if model_cfg.get("source_root"):
        setting_kwargs["source_root"] = model_cfg["source_root"]
    setting = build_setting(**setting_kwargs)
    model = load_original_estimator(setting)
    metadata = patch_perceiver_io_latent_stack(model, str(config.get("matformer", {}).get("stack_path", "transformer.layers")))
    device = resolve_device(
        str(
            config.get("evaluation", {}).get(
                "device",
                config.get("training", {}).get("device", "auto"),
            )
        )
    )
    generator = load_original_generator(setting, device)
    callback = BeamFormerCallback(BeamFormerTaskAdapter(setting, generator=generator, device=device))
    return ModelBundle(
        benchmark="beamformer",
        display_model="BeamFormer",
        model=model,
        callback=callback,
        metadata=metadata,
        cost={"kind": "beamformer", "latent_tokens": int(setting.estimator.num_latents)},
        metric_key="rss_loss_db",
        metric_label="RSS Loss (dB)",
        lower_is_better=True,
        source={
            "source_root": str(model_cfg.get("source_root", "")),
            "weight_root": str(model_cfg.get("weight_root", "")),
            "csi_root": str(data_cfg.get("csi_root", "")),
        },
    )


def build_model_bundle(config: dict[str, Any]) -> ModelBundle:
    benchmark = str(config["benchmark"]).strip().lower()
    if benchmark == "adafortitran":
        return build_adafortitran_bundle(config)
    if benchmark == "ammse":
        return build_ammse_bundle(config)
    if benchmark == "itransformer":
        return build_itransformer_bundle(config)
    if benchmark == "wifo":
        return build_wifo_bundle(config)
    if benchmark == "beamformer":
        return build_beamformer_bundle(config)
    raise ValueError(f"unsupported benchmark '{benchmark}'")


def build_loaders(config: dict[str, Any], *, train: bool = True):
    benchmark = str(config["benchmark"]).strip().lower()
    training = config.get("training", {})
    data = config.get("data", {})
    batch_size = int(training.get("batch_size", 64))
    num_workers = int(training.get("num_workers", 0))
    train_limit = int(training.get("train_limit", 0))
    val_limit = int(training.get("val_limit", 0))
    if benchmark in {"adafortitran", "ammse"}:
        ensure_channel_source()
        if benchmark == "ammse":
            from channel_estimation.data import build_ammse_dataloader  # noqa: WPS433

            build = build_ammse_dataloader
            kwargs = {}
        else:
            from channel_estimation.data import build_split_dataloader  # noqa: WPS433

            build = build_split_dataloader
            kwargs = {"normalize_inputs": bool(training.get("normalize_inputs", False))}
        data_config = load_yaml(config.get("data_config", data.get("data_config")))
        train_loader = None
        if train:
            train_loader = build(
                data_config,
                split="train",
                batch_size=batch_size,
                num_workers=num_workers,
                limit=train_limit,
                **kwargs,
            )
        val_loader = build(
            data_config,
            split="val",
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            limit=val_limit,
            **kwargs,
        )
        return train_loader, val_loader
    if benchmark == "itransformer":
        ensure_traffic_source()
        from traffic_forecasting.data import build_split_dataloader  # noqa: WPS433

        source_config = load_yaml(config["model"]["source_config_path"])
        train_loader = None
        if train:
            train_loader = build_split_dataloader(
                source_config,
                split="train",
                batch_size=batch_size,
                num_workers=num_workers,
                limit=train_limit,
                normalize=True,
            )
        val_loader = build_split_dataloader(
            source_config,
            split="val",
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            limit=val_limit,
            normalize=True,
        )
        return train_loader, val_loader
    if benchmark == "wifo":
        dataset_names = [name for name in str(data.get("dataset", "*".join(f"D{i}" for i in range(1, 17)))).split("*") if name]
        root = data.get("train_val_root", BENCHMARK_ROOT / "benchmarks/channel_prediction/wifo/assets/train_val_data")
        train_loader = None
        if train:
            train_loader = build_wifo_loader(
                dataset_names,
                root=root,
                split=str(data.get("train_split", "train")),
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                limit=train_limit,
            )
        val_loader = build_wifo_loader(
            dataset_names,
            root=root,
            split=str(data.get("val_split", "val")),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            limit=val_limit,
        )
        return train_loader, val_loader
    if benchmark == "beamformer":
        ensure_path(STRUJEPA_ROOT)
        from integrations.beamformer.strujepa import build_loaders as build_beamformer_loaders, build_setting  # noqa: WPS433

        model_cfg = config.get("model", {})
        setting_kwargs = {}
        if data.get("csi_root"):
            setting_kwargs["csi_root"] = data["csi_root"]
        if model_cfg.get("weight_root"):
            setting_kwargs["weight_root"] = model_cfg["weight_root"]
        if model_cfg.get("source_root"):
            setting_kwargs["source_root"] = model_cfg["source_root"]
        setting = build_setting(**setting_kwargs)
        train_loader, val_loader = build_beamformer_loaders(
            setting,
            batch_size=batch_size,
            num_workers=num_workers,
            train_split=str(data.get("train_split", "t16x16_r2x1_train")),
            val_split=str(data.get("val_split", "t16x16_r2x1_test_small")),
            train_limit=train_limit,
            val_limit=val_limit,
        )
        return train_loader if train else None, val_loader
    raise ValueError(f"unsupported benchmark '{benchmark}'")


def build_eval_loader(
    config: dict[str, Any],
    *,
    split: str,
    batch_size: int,
    num_workers: int,
    limit: int = 0,
):
    """Build an evaluation loader; supports val/test depending on source data."""

    benchmark = str(config["benchmark"]).strip().lower()
    data = config.get("data", {})
    if benchmark in {"adafortitran", "ammse"}:
        ensure_channel_source()
        data_config = load_yaml(config.get("data_config", data.get("data_config")))
        if benchmark == "ammse":
            from channel_estimation.data import build_ammse_dataloader  # noqa: WPS433

            return build_ammse_dataloader(
                data_config,
                split=split,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                limit=limit,
            )
        from channel_estimation.data import build_split_dataloader  # noqa: WPS433

        return build_split_dataloader(
            data_config,
            split=split,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            limit=limit,
            normalize_inputs=bool(config.get("evaluation", {}).get("normalize_inputs", config.get("training", {}).get("normalize_inputs", False))),
        )
    if benchmark == "itransformer":
        ensure_traffic_source()
        from traffic_forecasting.data import build_split_dataloader  # noqa: WPS433

        return build_split_dataloader(
            load_yaml(config["model"]["source_config_path"]),
            split=split,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            limit=limit,
            normalize=True,
        )
    if benchmark == "wifo":
        dataset_key = "eval_dataset" if data.get("eval_dataset") is not None else "dataset"
        dataset_names = [name for name in str(data.get(dataset_key, "*".join(f"D{i}" for i in range(1, 17)))).split("*") if name]
        if split == "test":
            root = data.get("test_data_root", BENCHMARK_ROOT / "benchmarks/channel_prediction/wifo/assets/test_data")
        else:
            root = data.get("train_val_root", BENCHMARK_ROOT / "benchmarks/channel_prediction/wifo/assets/train_val_data")
        return build_wifo_loader(
            dataset_names,
            root=root,
            split=split,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            limit=limit,
        )
    if benchmark == "beamformer":
        ensure_path(STRUJEPA_ROOT)
        from integrations.beamformer.strujepa import build_loaders as build_beamformer_loaders, build_setting  # noqa: WPS433

        model_cfg = config.get("model", {})
        setting_kwargs = {}
        if data.get("csi_root"):
            setting_kwargs["csi_root"] = data["csi_root"]
        if model_cfg.get("weight_root"):
            setting_kwargs["weight_root"] = model_cfg["weight_root"]
        if model_cfg.get("source_root"):
            setting_kwargs["source_root"] = model_cfg["source_root"]
        setting = build_setting(**setting_kwargs)
        _train_loader, eval_loader = build_beamformer_loaders(
            setting,
            batch_size=batch_size,
            num_workers=num_workers,
            train_split=str(data.get("train_split", "t16x16_r2x1_train")),
            val_split=str(data.get(f"{split}_split", data.get("val_split", "t16x16_r2x1_test_small"))),
            train_limit=0,
            val_limit=limit,
        )
        return eval_loader
    raise ValueError(f"unsupported benchmark '{benchmark}'")
