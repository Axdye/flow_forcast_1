"""Strict configuration parsing.

Every section rejects unknown keys. This configuration describes the backbone
and shared data contracts; the active forecasting settings live in physics/config.py.

Local paths are deliberately separate from the logical configuration.  They can
be supplied on the CLI or through ``SBONA_DATA_ROOT`` / ``SBONA_OUTPUT_ROOT``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_BACKBONES = (
    "staeformer",
    "graph_wavenet",
    "agcrn",
    "stid",
    "d2stgnn",
    "pdformer",
    "himnet",
    "stssdl",
    "hyperd",
)
SUPPORTED_MODES = ("frozen", "partial", "full")
SUPPORTED_PRECISIONS = ("fp32", "bf16")
SUPPORTED_SPLITS = ("train", "val", "test")

#: Extra architecture-specific hyperparameters, accepted through
#: ``backbone.params``.  Only architectures that need more than the flat
#: STAEformer fields have entries; the values are the *official* published
#: defaults for PEMS08 (see ``third_party/BACKBONE_CONTRACTS.md``).  Key sets are
#: strict per architecture: ``params`` may not carry another model's knob.
BACKBONE_PARAM_DEFAULTS: dict[str, dict[str, Any]] = {
    "staeformer": {},
    "graph_wavenet": {
        "dropout": 0.3,
        "gcn_order": 2,
        "residual_channels": 32,
        "dilation_channels": 32,
        "skip_channels": 256,
        "end_channels": 512,
        "kernel_size": 2,
        "blocks": 4,
        "layers": 2,
        "add_adaptive_adj": True,
        "adaptive_rank": 10,
    },
    "agcrn": {
        "rnn_units": 64,
        "num_layers": 2,
        "cheb_k": 2,
        "embed_dim": 2,
    },
    "stid": {
        "embed_dim": 32,
        "num_layers": 3,
        "node_dim": 32,
        "temp_dim_tid": 32,
        "temp_dim_diw": 32,
        "if_node": True,
        "if_time_in_day": True,
        "if_day_in_week": True,
        "dropout": 0.15,
    },
    "d2stgnn": {
        "num_hidden": 32,
        "node_hidden": 10,
        "time_emb_dim": 10,
        "dropout": 0.1,
        "k_t": 3,
        "k_s": 2,
        "gap": 3,
        "num_layers": 5,
        "forecast_dim": 256,
        "output_hidden": 512,
        "num_heads": 4,
    },
    "pdformer": {
        "embed_dim": 64,
        "skip_dim": 256,
        "lape_dim": 8,
        "geo_num_heads": 4,
        "sem_num_heads": 2,
        "t_num_heads": 2,
        "mlp_ratio": 4.0,
        "qkv_bias": True,
        "drop": 0.0,
        "attn_drop": 0.0,
        "drop_path": 0.3,
        "s_attn_size": 3,
        "enc_depth": 6,
        "type_ln": "post",
        "far_mask_delta": 5,
    },
    "himnet": {
        "hidden_dim": 96,
        "num_layers": 1,
        "cheb_k": 2,
        "tod_embedding_dim": 10,
        "dow_embedding_dim": 2,
        "node_embedding_dim": 14,
        "st_embedding_dim": 10,
        "dropout": 0.0,
    },
    "stssdl": {
        "rnn_units": 12,
        "rnn_layers": 1,
        "cheb_k": 3,
        "prototype_num": 20,
        "prototype_dim": 64,
        "tod_embed_dim": 20,
        "adaptive_embedding_dim": 0,
        "node_embedding_dim": 20,
        "input_embedding_dim": 16,
        "use_ste": True,
    },
    "hyperd": {
        "embed_size": 64,
        "hidden_size": 128,
        "fc_hidden_size": 512,
    },
}

_DEFAULT_MAX_EPOCHS = {"base": 100}
_DEFAULT_PATIENCE = {"base": 15}


class ConfigError(ValueError):
    """Raised for unknown keys, invalid values or incompatible sections."""


def _strict_map(data: Mapping[str, Any], allowed: tuple[str, ...], where: str) -> None:
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ConfigError(f"unknown key(s) in {where}: {unknown}; allowed: {sorted(allowed)}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _as_float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be a number, got {value!r}") from exc


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    return value


def _coerce_backbone_param(key: str, value: Any, default: Any) -> Any:
    """Type-check one ``backbone.params`` entry against its official default."""
    name = f"backbone.params.{key}"
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"{name} must be a boolean, got {value!r}")
        return value
    if isinstance(default, int):
        return _as_int(value, name)
    if isinstance(default, float):
        return _as_float(value, name)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ConfigError(f"{name} must be a string, got {value!r}")
        return value
    raise ConfigError(f"{name} has an unsupported default type {type(default).__name__}")


def backbone_params(name: str, raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge ``params`` with the official defaults, rejecting unknown keys.

    ``backbone.params`` is additive: a config that omits it gets the published
    PEMS08 values, and a config that names one knob keeps every other default.
    """
    if name not in BACKBONE_PARAM_DEFAULTS:
        raise ConfigError(f"unknown backbone.name {name!r}")
    defaults = BACKBONE_PARAM_DEFAULTS[name]
    data = dict(raw or {})
    unknown = sorted(set(data) - set(defaults))
    if unknown:
        raise ConfigError(
            f"unknown key(s) in backbone.params for {name!r}: {unknown}; "
            f"allowed: {sorted(defaults)}"
        )
    merged: dict[str, Any] = {}
    for key, default in defaults.items():
        merged[key] = _coerce_backbone_param(key, data.get(key, default), default)
    return merged


@dataclass(frozen=True)
class DataConfig:
    dataset: str
    input_steps: int = 12
    output_steps: int = 12
    split_ratios: tuple[float, float, float] = (0.6, 0.2, 0.2)
    steps_per_day: int = 288
    scaler: str = "global_standard_train_only"
    missing_policy: str = "source_mask_else_nonfinite"
    zeros_are_valid: bool = True
    envelope_quantile: float = 0.995
    envelope_min_count: int = 1000
    mape_min_abs_target: float = 1.0
    unit: str = "flow per sampling interval (raw publisher units)"
    data_file: str | None = None
    graph_file: str | None = None
    node_ids_file: str | None = None
    timestamps_file: str | None = None
    timestamps_available: bool | None = None
    time_of_day: bool = True
    day_of_week: bool = False
    flow_channel: int = 0
    missing_sentinel: float | None = None
    synthetic: bool = False
    synthetic_num_nodes: int = 8
    synthetic_num_steps: int = 432
    synthetic_missing_fraction: float = 0.01

    ALLOWED = (
        "dataset",
        "input_steps",
        "output_steps",
        "split_ratios",
        "steps_per_day",
        "scaler",
        "missing_policy",
        "zeros_are_valid",
        "envelope_quantile",
        "envelope_min_count",
        "mape_min_abs_target",
        "unit",
        "data_file",
        "graph_file",
        "node_ids_file",
        "timestamps_file",
        "timestamps_available",
        "time_of_day",
        "day_of_week",
        "flow_channel",
        "missing_sentinel",
        "synthetic",
        "synthetic_num_nodes",
        "synthetic_num_steps",
        "synthetic_missing_fraction",
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> DataConfig:
        data = dict(data or {})
        _strict_map(data, cls.ALLOWED, "data")
        if "dataset" not in data:
            raise ConfigError("data.dataset is required")
        ratios = data.get("split_ratios", (0.6, 0.2, 0.2))
        if not isinstance(ratios, (list, tuple)) or len(ratios) != 3:
            raise ConfigError("data.split_ratios must be a sequence of three numbers")
        cfg = cls(
            dataset=str(data["dataset"]),
            input_steps=_as_int(data.get("input_steps", 12), "data.input_steps"),
            output_steps=_as_int(data.get("output_steps", 12), "data.output_steps"),
            split_ratios=tuple(float(x) for x in ratios),  # type: ignore[arg-type]
            steps_per_day=_as_int(data.get("steps_per_day", 288), "data.steps_per_day"),
            scaler=str(data.get("scaler", "global_standard_train_only")),
            missing_policy=str(data.get("missing_policy", "source_mask_else_nonfinite")),
            zeros_are_valid=bool(data.get("zeros_are_valid", True)),
            envelope_quantile=_as_float(
                data.get("envelope_quantile", 0.995), "data.envelope_quantile"
            ),
            envelope_min_count=_as_int(
                data.get("envelope_min_count", 1000), "data.envelope_min_count"
            ),
            mape_min_abs_target=_as_float(
                data.get("mape_min_abs_target", 1.0), "data.mape_min_abs_target"
            ),
            unit=str(data.get("unit", "flow per sampling interval (raw publisher units)")),
            data_file=data.get("data_file"),
            graph_file=data.get("graph_file"),
            node_ids_file=data.get("node_ids_file"),
            timestamps_file=data.get("timestamps_file"),
            timestamps_available=data.get("timestamps_available"),
            time_of_day=bool(data.get("time_of_day", True)),
            day_of_week=bool(data.get("day_of_week", False)),
            flow_channel=_as_int(data.get("flow_channel", 0), "data.flow_channel"),
            missing_sentinel=(
                None
                if data.get("missing_sentinel") is None
                else _as_float(data["missing_sentinel"], "data.missing_sentinel")
            ),
            synthetic=bool(data.get("synthetic", False)),
            synthetic_num_nodes=_as_int(
                data.get("synthetic_num_nodes", 8), "data.synthetic_num_nodes"
            ),
            synthetic_num_steps=_as_int(
                data.get("synthetic_num_steps", 432), "data.synthetic_num_steps"
            ),
            synthetic_missing_fraction=_as_float(
                data.get("synthetic_missing_fraction", 0.01),
                "data.synthetic_missing_fraction",
            ),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        _require(self.dataset.strip() != "", "data.dataset must be non-empty")
        _require(self.input_steps >= 1, "data.input_steps must be >= 1")
        _require(self.output_steps >= 1, "data.output_steps must be >= 1")
        _require(self.steps_per_day >= 1, "data.steps_per_day must be >= 1")
        _require(
            all(0 < r < 1 for r in self.split_ratios),
            "data.split_ratios entries must be in (0, 1)",
        )
        _require(
            abs(sum(self.split_ratios) - 1.0) < 1e-6,
            f"data.split_ratios must sum to 1, got {sum(self.split_ratios)}",
        )
        _require(
            self.scaler == "global_standard_train_only",
            "only the train-only global scaler is supported in v1",
        )
        _require(
            self.missing_policy in ("source_mask_else_nonfinite", "official_compat_nonzero"),
            f"unknown data.missing_policy {self.missing_policy!r}",
        )
        _require(0.5 < self.envelope_quantile < 1.0, "data.envelope_quantile must be in (0.5, 1)")
        _require(self.envelope_min_count >= 1, "data.envelope_min_count must be >= 1")
        _require(self.mape_min_abs_target >= 0, "data.mape_min_abs_target must be >= 0")
        _require(self.unit.strip() != "", "data.unit must be non-empty")
        _require(self.flow_channel >= 0, "data.flow_channel must be >= 0")
        _require(
            0.0 <= self.synthetic_missing_fraction < 1.0,
            "data.synthetic_missing_fraction must be in [0, 1)",
        )
        if self.synthetic:
            _require(self.synthetic_num_nodes >= 1, "synthetic_num_nodes must be >= 1")
            _require(
                self.synthetic_num_steps >= self.input_steps + self.output_steps + 10,
                "synthetic_num_steps is too small",
            )
        else:
            _require(self.data_file is not None, "data.data_file is required for real datasets")
        if self.timestamps_file is not None:
            _require(
                self.timestamps_available is not False,
                "data.timestamps_file contradicts data.timestamps_available=false",
            )
        if not self.time_of_day:
            _require(not self.day_of_week, "day_of_week requires time_of_day")


@dataclass(frozen=True)
class GraphConfig:
    topology: str = "published_binary_undirected"
    diffusion: str = "row_normalized_with_self_loops"
    representation: str = "sparse_coo"

    ALLOWED = ("topology", "diffusion", "representation")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> GraphConfig:
        data = dict(data or {})
        _strict_map(data, cls.ALLOWED, "graph")
        cfg = cls(
            topology=str(data.get("topology", "published_binary_undirected")),
            diffusion=str(data.get("diffusion", "row_normalized_with_self_loops")),
            representation=str(data.get("representation", "sparse_coo")),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        _require(
            self.topology
            in ("published_binary_undirected", "derived_binary_undirected", "identity"),
            f"unknown graph.topology {self.topology!r}",
        )
        _require(
            self.diffusion == "row_normalized_with_self_loops",
            "v1 supports only row-normalized diffusion with self loops",
        )
        _require(self.representation == "sparse_coo", "v1 supports sparse COO only")


@dataclass(frozen=True)
class BackboneConfig:
    name: str = "staeformer"
    mode: str = "frozen"
    # Official STAEformer projects ``[flow, tod, dow]`` (``input_dim: 3``);
    # ``1`` keeps the older flow-only projection and is still accepted.
    input_dim: int = 3
    use_mixed_proj: bool = True
    input_embedding_dim: int = 24
    tod_embedding_dim: int = 24
    dow_embedding_dim: int = 0
    spatial_embedding_dim: int = 0
    adaptive_embedding_dim: int = 80
    feed_forward_dim: int = 256
    num_heads: int = 4
    num_layers: int = 3
    dropout: float = 0.1
    partial_unfreeze_last_n_spatial: int = 1
    # Architecture-specific knobs; see ``BACKBONE_PARAM_DEFAULTS``.  Kept
    # separate from the flat STAEformer fields so existing configs and their
    # hashes stay valid without a schema bump.
    params: Mapping[str, Any] = field(default_factory=dict)

    ALLOWED = (
        "name",
        "mode",
        "input_dim",
        "use_mixed_proj",
        "input_embedding_dim",
        "tod_embedding_dim",
        "dow_embedding_dim",
        "spatial_embedding_dim",
        "adaptive_embedding_dim",
        "feed_forward_dim",
        "num_heads",
        "num_layers",
        "dropout",
        "partial_unfreeze_last_n_spatial",
        "params",
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> BackboneConfig:
        data = dict(data or {})
        _strict_map(data, cls.ALLOWED, "backbone")
        name = str(data.get("name", "staeformer"))
        if name not in SUPPORTED_BACKBONES:
            raise ConfigError(f"unknown backbone.name {name!r}")
        cfg = cls(
            name=name,
            mode=str(data.get("mode", "frozen")),
            input_dim=_as_int(data.get("input_dim", 3), "backbone.input_dim"),
            use_mixed_proj=bool(data.get("use_mixed_proj", True)),
            input_embedding_dim=_as_int(
                data.get("input_embedding_dim", 24), "backbone.input_embedding_dim"
            ),
            tod_embedding_dim=_as_int(
                data.get("tod_embedding_dim", 24), "backbone.tod_embedding_dim"
            ),
            dow_embedding_dim=_as_int(
                data.get("dow_embedding_dim", 0), "backbone.dow_embedding_dim"
            ),
            spatial_embedding_dim=_as_int(
                data.get("spatial_embedding_dim", 0), "backbone.spatial_embedding_dim"
            ),
            adaptive_embedding_dim=_as_int(
                data.get("adaptive_embedding_dim", 80), "backbone.adaptive_embedding_dim"
            ),
            feed_forward_dim=_as_int(
                data.get("feed_forward_dim", 256), "backbone.feed_forward_dim"
            ),
            num_heads=_as_int(data.get("num_heads", 4), "backbone.num_heads"),
            num_layers=_as_int(data.get("num_layers", 3), "backbone.num_layers"),
            dropout=_as_float(data.get("dropout", 0.1), "backbone.dropout"),
            partial_unfreeze_last_n_spatial=_as_int(
                data.get("partial_unfreeze_last_n_spatial", 1),
                "backbone.partial_unfreeze_last_n_spatial",
            ),
            params=backbone_params(name, data.get("params")),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        _require(self.name in SUPPORTED_BACKBONES, f"unknown backbone.name {self.name!r}")
        _require(self.mode in SUPPORTED_MODES, f"unknown backbone.mode {self.mode!r}")
        _require(self.input_dim >= 1, "backbone.input_dim must be >= 1")
        _require(self.input_embedding_dim >= 1, "backbone.input_embedding_dim must be >= 1")
        _require(self.num_heads >= 1, "backbone.num_heads must be >= 1")
        _require(self.num_layers >= 1, "backbone.num_layers must be >= 1")
        _require(0.0 <= self.dropout < 1.0, "backbone.dropout must be in [0, 1)")
        _require(
            self.partial_unfreeze_last_n_spatial >= 1,
            "partial_unfreeze_last_n_spatial must be >= 1",
        )
        allowed = BACKBONE_PARAM_DEFAULTS[self.name]
        unknown = sorted(set(self.params) - set(allowed))
        _require(
            not unknown,
            f"unknown key(s) in backbone.params for {self.name!r}: {unknown}; "
            f"allowed: {sorted(allowed)}",
        )
        for key, default in allowed.items():
            _coerce_backbone_param(key, self.params[key], default)
        if self.name == "staeformer":
            _require(
                self.input_dim in (1, 3),
                "STAEformer input_dim must be 1 (flow-only projection) or 3 "
                "(official [flow, tod, dow] projection)",
            )
            _require(self.use_mixed_proj, "STAEformer v1 requires use_mixed_proj=True")
            dims = (
                self.input_embedding_dim
                + self.tod_embedding_dim
                + self.dow_embedding_dim
                + self.spatial_embedding_dim
                + self.adaptive_embedding_dim
            )
            _require(
                dims % self.num_heads == 0, "STAEformer model_dim must be divisible by num_heads"
            )


@dataclass(frozen=True)
class TrainingConfig:
    precision: str = "fp32"
    initial_batch_size: int = 32
    eval_batch_size: int = 64
    accumulation: int = 1
    base_lr: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 5.0
    max_epochs: dict[str, int] = field(default_factory=lambda: {"base": 100})
    patience: dict[str, int] = field(default_factory=lambda: {"base": 15})
    scheduler: str = "constant"
    checkpoint_min_delta: float = 1e-5
    num_workers: int = 0
    device: str = "auto"

    ALLOWED = (
        "precision",
        "initial_batch_size",
        "eval_batch_size",
        "accumulation",
        "base_lr",
        "weight_decay",
        "gradient_clip",
        "max_epochs",
        "patience",
        "scheduler",
        "checkpoint_min_delta",
        "num_workers",
        "device",
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> TrainingConfig:
        data = dict(data or {})
        _strict_map(data, cls.ALLOWED, "training")
        cfg = cls(
            precision=str(data.get("precision", "fp32")),
            initial_batch_size=_as_int(
                data.get("initial_batch_size", 32), "training.initial_batch_size"
            ),
            eval_batch_size=_as_int(data.get("eval_batch_size", 64), "training.eval_batch_size"),
            accumulation=_as_int(data.get("accumulation", 1), "training.accumulation"),
            base_lr=_as_float(data.get("base_lr", 1e-3), "training.base_lr"),
            weight_decay=_as_float(data.get("weight_decay", 1e-4), "training.weight_decay"),
            gradient_clip=_as_float(data.get("gradient_clip", 5.0), "training.gradient_clip"),
            max_epochs={
                **_DEFAULT_MAX_EPOCHS,
                **{
                    str(k): _as_int(v, f"training.max_epochs.{k}")
                    for k, v in dict(data.get("max_epochs") or {}).items()
                },
            },
            patience={
                **_DEFAULT_PATIENCE,
                **{
                    str(k): _as_int(v, f"training.patience.{k}")
                    for k, v in dict(data.get("patience") or {}).items()
                },
            },
            scheduler=str(data.get("scheduler", "constant")),
            checkpoint_min_delta=_as_float(
                data.get("checkpoint_min_delta", 1e-5), "training.checkpoint_min_delta"
            ),
            num_workers=_as_int(data.get("num_workers", 0), "training.num_workers"),
            device=str(data.get("device", "auto")),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        _require(
            self.precision in SUPPORTED_PRECISIONS, f"unknown training.precision {self.precision!r}"
        )
        _require(self.initial_batch_size >= 1, "training.initial_batch_size must be >= 1")
        _require(self.eval_batch_size >= 1, "training.eval_batch_size must be >= 1")
        _require(
            self.accumulation == 1,
            "v1 implements accumulation=1 only; gradient accumulation is pending",
        )
        _require(self.base_lr > 0, "learning rates must be positive")
        _require(self.weight_decay >= 0, "training.weight_decay must be >= 0")
        _require(self.gradient_clip > 0, "training.gradient_clip must be > 0")
        _require(self.scheduler == "constant", "v1 supports only constant LR")
        _require(self.checkpoint_min_delta >= 0, "training.checkpoint_min_delta must be >= 0")
        _require(self.num_workers >= 0, "training.num_workers must be >= 0")
        for stage, epochs in self.max_epochs.items():
            _require(stage in ("base",), f"unknown max_epochs stage {stage!r}")
            _require(epochs >= 1, f"training.max_epochs.{stage} must be >= 1")
        for stage, patience in self.patience.items():
            _require(stage in ("base",), f"unknown patience stage {stage!r}")
            _require(patience >= 1, f"training.patience.{stage} must be >= 1")


@dataclass(frozen=True)
class EvaluationConfig:
    primary_metric: str = "raw_mae_all"
    horizons: tuple[int, ...] = (3, 6, 12)
    clip_predictions: bool = False
    bootstrap_replicates: int = 10000
    block_origins: int = 288
    bootstrap_seed: int = 20261028

    ALLOWED = (
        "primary_metric",
        "horizons",
        "clip_predictions",
        "bootstrap_replicates",
        "block_origins",
        "bootstrap_seed",
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None, output_steps: int) -> EvaluationConfig:
        data = dict(data or {})
        _strict_map(data, cls.ALLOWED, "evaluation")
        horizons = data.get("horizons", (3, 6, 12))
        if not isinstance(horizons, (list, tuple)):
            raise ConfigError("evaluation.horizons must be a sequence")
        cfg = cls(
            primary_metric=str(data.get("primary_metric", "raw_mae_all")),
            horizons=tuple(_as_int(h, "evaluation.horizons") for h in horizons),
            clip_predictions=bool(data.get("clip_predictions", False)),
            bootstrap_replicates=_as_int(
                data.get("bootstrap_replicates", 10000), "evaluation.bootstrap_replicates"
            ),
            block_origins=_as_int(data.get("block_origins", 288), "evaluation.block_origins"),
            bootstrap_seed=_as_int(
                data.get("bootstrap_seed", 20261028), "evaluation.bootstrap_seed"
            ),
        )
        cfg.validate(output_steps)
        return cfg

    def validate(self, output_steps: int) -> None:
        _require(self.horizons, "evaluation.horizons must not be empty")
        _require(
            all(1 <= h <= output_steps for h in self.horizons),
            "evaluation.horizons must be within 1..T",
        )
        _require(self.primary_metric == "raw_mae_all", "v1 primary metric is raw_mae_all")
        _require(not self.clip_predictions, "v1 main tables use unclipped predictions")
        _require(self.bootstrap_replicates >= 1, "bootstrap_replicates must be >= 1")
        _require(self.block_origins >= 1, "block_origins must be >= 1")


@dataclass(frozen=True)
class PathsConfig:
    data_root: str | None = None
    output_root: str | None = None

    ALLOWED = ("data_root", "output_root")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> PathsConfig:
        data = dict(data or {})
        _strict_map(data, cls.ALLOWED, "paths")
        return cls(data_root=data.get("data_root"), output_root=data.get("output_root"))


@dataclass(frozen=True)
class Config:
    data: DataConfig
    graph: GraphConfig = field(default_factory=GraphConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=lambda: EvaluationConfig())
    paths: PathsConfig = field(default_factory=PathsConfig)
    schema_version: int = 1
    protocol_id: str = "flow_12x12_v1"
    method_id: str = "flow_base"
    seed: int = 11

    ALLOWED = (
        "schema_version",
        "protocol_id",
        "method_id",
        "seed",
        "data",
        "graph",
        "backbone",
        "training",
        "evaluation",
        "paths",
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Config:
        if not isinstance(data, Mapping):
            raise ConfigError("config root must be a mapping")
        data = dict(data)
        _strict_map(data, cls.ALLOWED, "root")
        schema_version = _as_int(data.get("schema_version", 1), "schema_version")
        _require(schema_version == 1, f"unsupported schema_version {schema_version}")
        data_cfg = DataConfig.from_dict(data.get("data"))
        cfg = cls(
            data=data_cfg,
            graph=GraphConfig.from_dict(data.get("graph")),
            backbone=BackboneConfig.from_dict(data.get("backbone")),
            training=TrainingConfig.from_dict(data.get("training")),
            evaluation=EvaluationConfig.from_dict(data.get("evaluation"), data_cfg.output_steps),
            paths=PathsConfig.from_dict(data.get("paths")),
            schema_version=schema_version,
            protocol_id=str(data.get("protocol_id", "flow_12x12_v1")),
            method_id=str(data.get("method_id", "flow_base")),
            seed=_as_int(data.get("seed", 11), "seed"),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        _require(self.protocol_id.strip() != "", "protocol_id must be non-empty")
        _require(self.method_id.strip() != "", "method_id must be non-empty")
        if not self.data.synthetic and self.graph.topology != "identity":
            _require(
                self.data.graph_file is not None,
                "data.graph_file is required for a real published graph; "
                "graph.topology=identity is an explicit diagnostic only",
            )
        if not self.data.day_of_week:
            _require(
                self.backbone.dow_embedding_dim == 0,
                "backbone.dow_embedding_dim must be 0 when data.day_of_week is disabled",
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    @property
    def hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def load_config(path: str | Path) -> Config:
    """Load and strictly validate a YAML configuration file."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if raw is None:
        raise ConfigError(f"config file is empty: {path}")
    cfg = Config.from_dict(raw)
    return cfg


def resolve_roots(
    cfg: Config,
    data_root: str | Path | None = None,
    output_root: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[Path, Path]:
    """Resolve machine-specific roots in CLI-override -> env -> config order."""
    import os

    env = os.environ if env is None else env
    data = data_root or env.get("SBONA_DATA_ROOT") or cfg.paths.data_root or "data"
    out = output_root or env.get("SBONA_OUTPUT_ROOT") or cfg.paths.output_root or "outputs"
    return Path(data).expanduser(), Path(out).expanduser()


__all__ = [
    "ConfigError",
    "Config",
    "DataConfig",
    "GraphConfig",
    "BackboneConfig",
    "TrainingConfig",
    "EvaluationConfig",
    "PathsConfig",
    "load_config",
    "resolve_roots",
    "SUPPORTED_BACKBONES",
]
