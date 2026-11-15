"""Strict configuration for the physics route.

This is deliberately separate from :mod:`sbona.config`: the legacy flow-only
pipeline keeps its schema and hashes, while the physics route needs bundle
identity, multivariate center channels and a different training budget.  All
sections reject unknown keys so a typo cannot silently change an experiment.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from sbona.physics.contracts import CHANNELS
from sbona.physics.identity import sha256_payload

SUPPORTED_WINDOW_POLICIES = ("from_bundle", "target_only", "strict")
SUPPORTED_CENTER_KINDS = (
    "flow_residual",
    "flow_occ_residual",
    "flow_speed_residual",
    "qov_residual",
)
SUPPORTED_SPATIAL_CONTEXT = ("P_ctx", "P_down", "P_up", "none")


class PhysicsConfigError(ValueError):
    """Raised for unknown keys or invalid physics configuration."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _strict_map(data: Mapping[str, Any], allowed: tuple[str, ...], section: str) -> None:
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise PhysicsConfigError(
            f"unknown key(s) in {section}: {unknown}; allowed: {sorted(allowed)}"
        )


def _as_int(value: Any, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise PhysicsConfigError(f"{name} must be an integer, got {value!r}") from exc


def _as_float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise PhysicsConfigError(f"{name} must be a number, got {value!r}") from exc


def _channels(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise PhysicsConfigError("center.channels must be a sequence")
    names = tuple(str(item) for item in value)
    _require(len(set(names)) == len(names), "center.channels must not repeat a channel")
    unknown = [name for name in names if name not in CHANNELS]
    _require(not unknown, f"unknown center.channels entries: {unknown}")
    canonical = tuple(name for name in CHANNELS if name in names)
    _require(names == canonical, f"center.channels must use canonical order {canonical}")
    _require(names and names[0] == "flow", "center.channels must start with 'flow'")
    return names


def center_kind_for(channels: tuple[str, ...]) -> str:
    if channels == ("flow",):
        return "flow_residual"
    if channels == ("flow", "occupancy"):
        return "flow_occ_residual"
    if channels == ("flow", "speed"):
        return "flow_speed_residual"
    if channels == ("flow", "occupancy", "speed"):
        return "qov_residual"
    raise PhysicsConfigError(f"unsupported center.channels combination {channels}")


@dataclass(frozen=True)
class BundleConfig:
    dataset: str
    history: int = 12
    horizon: int = 12
    steps_per_day: int = 288
    window_policy: str = "from_bundle"
    verify_files: bool = True

    ALLOWED = (
        "dataset",
        "history",
        "horizon",
        "steps_per_day",
        "window_policy",
        "verify_files",
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> BundleConfig:
        data = dict(data or {})
        _strict_map(data, cls.ALLOWED, "bundle")
        cfg = cls(
            dataset=str(data.get("dataset", "")).strip(),
            history=_as_int(data.get("history", 12), "bundle.history"),
            horizon=_as_int(data.get("horizon", 12), "bundle.horizon"),
            steps_per_day=_as_int(data.get("steps_per_day", 288), "bundle.steps_per_day"),
            window_policy=str(data.get("window_policy", "from_bundle")),
            verify_files=bool(data.get("verify_files", True)),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        _require(self.dataset != "", "bundle.dataset must be non-empty")
        _require(self.history >= 1, "bundle.history must be >= 1")
        _require(self.horizon >= 1, "bundle.horizon must be >= 1")
        _require(self.steps_per_day >= 1, "bundle.steps_per_day must be >= 1")
        _require(
            self.window_policy in SUPPORTED_WINDOW_POLICIES,
            f"unknown bundle.window_policy {self.window_policy!r}",
        )


@dataclass(frozen=True)
class BaseConfig:
    """The legacy flow-only Stage-A run this center is built on."""

    config_file: str
    checkpoint: str | None = None

    ALLOWED = ("config_file", "checkpoint")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> BaseConfig:
        data = dict(data or {})
        _strict_map(data, cls.ALLOWED, "base")
        cfg = cls(
            config_file=str(data.get("config_file", "")).strip(),
            checkpoint=None if data.get("checkpoint") in (None, "") else str(data["checkpoint"]),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        _require(self.config_file != "", "base.config_file must be non-empty")


@dataclass(frozen=True)
class CenterConfig:
    channels: tuple[str, ...] = ("flow", "occupancy", "speed")
    hidden_dim: int = 64
    temporal_dim: int = 32
    temporal_kernel: int = 3
    head_hidden_dim: int = 128
    dropout: float = 0.0
    zero_init: bool = True
    spatial_context: str = "P_ctx"

    ALLOWED = (
        "channels",
        "hidden_dim",
        "temporal_dim",
        "temporal_kernel",
        "head_hidden_dim",
        "dropout",
        "zero_init",
        "spatial_context",
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> CenterConfig:
        data = dict(data or {})
        _strict_map(data, cls.ALLOWED, "center")
        cfg = cls(
            channels=_channels(data.get("channels", ("flow", "occupancy", "speed"))),
            hidden_dim=_as_int(data.get("hidden_dim", 64), "center.hidden_dim"),
            temporal_dim=_as_int(data.get("temporal_dim", 32), "center.temporal_dim"),
            temporal_kernel=_as_int(data.get("temporal_kernel", 3), "center.temporal_kernel"),
            head_hidden_dim=_as_int(data.get("head_hidden_dim", 128), "center.head_hidden_dim"),
            dropout=_as_float(data.get("dropout", 0.0), "center.dropout"),
            zero_init=bool(data.get("zero_init", True)),
            spatial_context=str(data.get("spatial_context", "P_ctx")),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        _require(self.hidden_dim >= 1, "center.hidden_dim must be >= 1")
        _require(self.temporal_dim >= 1, "center.temporal_dim must be >= 1")
        _require(self.temporal_kernel >= 1, "center.temporal_kernel must be >= 1")
        # An even kernel would need asymmetric padding; keep the first version
        # unambiguous instead of silently shifting the time axis.
        _require(self.temporal_kernel % 2 == 1, "center.temporal_kernel must be odd")
        _require(self.head_hidden_dim >= 1, "center.head_hidden_dim must be >= 1")
        _require(0.0 <= self.dropout < 1.0, "center.dropout must be in [0, 1)")
        _require(
            self.spatial_context in SUPPORTED_SPATIAL_CONTEXT,
            f"unknown center.spatial_context {self.spatial_context!r}",
        )
        _require(self.channels[0] == "flow", "center.channels must start with 'flow'")

    @property
    def kind(self) -> str:
        return center_kind_for(self.channels)

    @property
    def channel_indices(self) -> tuple[int, ...]:
        lookup = {name: index for index, name in enumerate(CHANNELS)}
        return tuple(lookup[name] for name in self.channels)


@dataclass(frozen=True)
class CenterTrainingConfig:
    batch_size: int = 32
    eval_batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 60
    patience: int = 10
    gradient_clip: float = 1.0
    min_delta: float = 0.0
    num_workers: int = 0
    precision: str = "fp32"

    ALLOWED = (
        "batch_size",
        "eval_batch_size",
        "lr",
        "weight_decay",
        "max_epochs",
        "patience",
        "gradient_clip",
        "min_delta",
        "num_workers",
        "precision",
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> CenterTrainingConfig:
        data = dict(data or {})
        _strict_map(data, cls.ALLOWED, "training")
        cfg = cls(
            batch_size=_as_int(data.get("batch_size", 32), "training.batch_size"),
            eval_batch_size=_as_int(data.get("eval_batch_size", 64), "training.eval_batch_size"),
            lr=_as_float(data.get("lr", 1e-3), "training.lr"),
            weight_decay=_as_float(data.get("weight_decay", 1e-4), "training.weight_decay"),
            max_epochs=_as_int(data.get("max_epochs", 60), "training.max_epochs"),
            patience=_as_int(data.get("patience", 10), "training.patience"),
            gradient_clip=_as_float(data.get("gradient_clip", 1.0), "training.gradient_clip"),
            min_delta=_as_float(data.get("min_delta", 0.0), "training.min_delta"),
            num_workers=_as_int(data.get("num_workers", 0), "training.num_workers"),
            precision=str(data.get("precision", "fp32")),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        _require(self.batch_size >= 1, "training.batch_size must be >= 1")
        _require(self.eval_batch_size >= 1, "training.eval_batch_size must be >= 1")
        _require(self.lr > 0, "training.lr must be > 0")
        _require(self.weight_decay >= 0, "training.weight_decay must be >= 0")
        _require(self.max_epochs >= 1, "training.max_epochs must be >= 1")
        _require(self.patience >= 1, "training.patience must be >= 1")
        _require(self.gradient_clip > 0, "training.gradient_clip must be > 0")
        _require(self.min_delta >= 0, "training.min_delta must be >= 0")
        _require(self.num_workers >= 0, "training.num_workers must be >= 0")
        _require(
            self.precision == "fp32",
            "physics center training currently supports precision=fp32 only",
        )


@dataclass(frozen=True)
class CenterEvaluationConfig:
    horizons: tuple[int, ...] = (3, 6, 12)
    mape_min_abs_target: float = 1.0

    ALLOWED = ("horizons", "mape_min_abs_target")

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any] | None, output_steps: int
    ) -> CenterEvaluationConfig:
        data = dict(data or {})
        _strict_map(data, cls.ALLOWED, "evaluation")
        horizons = data.get("horizons", (3, 6, 12))
        if not isinstance(horizons, (list, tuple)):
            raise PhysicsConfigError("evaluation.horizons must be a sequence")
        cfg = cls(
            horizons=tuple(_as_int(value, "evaluation.horizons") for value in horizons),
            mape_min_abs_target=_as_float(
                data.get("mape_min_abs_target", 1.0), "evaluation.mape_min_abs_target"
            ),
        )
        cfg.validate(output_steps)
        return cfg

    def validate(self, output_steps: int) -> None:
        _require(self.horizons, "evaluation.horizons must not be empty")
        _require(
            all(1 <= horizon <= output_steps for horizon in self.horizons),
            "evaluation.horizons must be within 1..T",
        )
        _require(len(set(self.horizons)) == len(self.horizons), "duplicate evaluation horizon")
        _require(
            self.mape_min_abs_target >= 0,
            "evaluation.mape_min_abs_target must be >= 0",
        )


@dataclass(frozen=True)
class PathsConfig:
    data_root: str | None = None
    output_root: str | None = None

    ALLOWED = ("data_root", "output_root")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> PathsConfig:
        data = dict(data or {})
        _strict_map(data, cls.ALLOWED, "paths")
        return cls(
            data_root=None if data.get("data_root") in (None, "") else str(data["data_root"]),
            output_root=None
            if data.get("output_root") in (None, "")
            else str(data["output_root"]),
        )


@dataclass(frozen=True)
class PhysicsConfig:
    bundle: BundleConfig
    base: BaseConfig
    center: CenterConfig = field(default_factory=CenterConfig)
    training: CenterTrainingConfig = field(default_factory=CenterTrainingConfig)
    evaluation: CenterEvaluationConfig = field(default_factory=CenterEvaluationConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    schema_version: int = 1
    protocol_id: str = "qov_center_v1"
    seed: int = 11

    ALLOWED = (
        "schema_version",
        "protocol_id",
        "seed",
        "bundle",
        "base",
        "center",
        "training",
        "evaluation",
        "paths",
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhysicsConfig:
        if not isinstance(data, Mapping):
            raise PhysicsConfigError("config root must be a mapping")
        data = dict(data)
        _strict_map(data, cls.ALLOWED, "root")
        schema_version = _as_int(data.get("schema_version", 1), "schema_version")
        _require(schema_version == 1, f"unsupported schema_version {schema_version}")
        bundle = BundleConfig.from_dict(data.get("bundle"))
        cfg = cls(
            bundle=bundle,
            base=BaseConfig.from_dict(data.get("base")),
            center=CenterConfig.from_dict(data.get("center")),
            training=CenterTrainingConfig.from_dict(data.get("training")),
            evaluation=CenterEvaluationConfig.from_dict(
                data.get("evaluation"), bundle.horizon
            ),
            paths=PathsConfig.from_dict(data.get("paths")),
            schema_version=schema_version,
            protocol_id=str(data.get("protocol_id", "qov_center_v1")).strip(),
            seed=_as_int(data.get("seed", 11), "seed"),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        _require(self.protocol_id != "", "protocol_id must be non-empty")
        _require(self.seed >= 0, "seed must be >= 0")
        _require(self.center.channels[0] == "flow", "center must predict the flow channel")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    @property
    def hash(self) -> str:
        return sha256_payload(self.to_dict())

    def center_identity_payload(self, num_nodes: int) -> dict[str, Any]:
        """What makes two center checkpoints interchangeable.

        Training schedule, batch size and device are deliberately excluded; the
        data belongs to the bundle hashes recorded by the trainer.
        """
        return {
            "role": "physics_center",
            "protocol_id": self.protocol_id,
            "seed": int(self.seed),
            "kind": self.center.kind,
            "center": asdict(self.center),
            "input_steps": int(self.bundle.history),
            "output_steps": int(self.bundle.horizon),
            "steps_per_day": int(self.bundle.steps_per_day),
            "num_nodes": int(num_nodes),
        }

    def center_identity_hash(self, num_nodes: int) -> str:
        return sha256_payload(self.center_identity_payload(num_nodes))


def load_physics_config(path: str | Path) -> PhysicsConfig:
    path = Path(path)
    if not path.is_file():
        raise PhysicsConfigError(f"physics config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if raw is None:
        raise PhysicsConfigError(f"physics config is empty: {path}")
    return PhysicsConfig.from_dict(raw)


def resolve_physics_roots(
    cfg: PhysicsConfig,
    data_root: str | Path | None = None,
    output_root: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[Path, Path]:
    """CLI override -> environment -> config -> route-specific defaults."""
    import os

    env = os.environ if env is None else env
    data = data_root or env.get("SBONA_PHYSICS_DATA_ROOT") or cfg.paths.data_root
    out = output_root or env.get("SBONA_PHYSICS_OUTPUT_ROOT") or cfg.paths.output_root
    if data is None or out is None:
        missing = []
        if data is None:
            missing.append("data root")
        if out is None:
            missing.append("output root")
        raise PhysicsConfigError(
            f"{' and '.join(missing)} not configured; pass --data-root/--output-root or set "
            "SBONA_PHYSICS_DATA_ROOT/SBONA_PHYSICS_OUTPUT_ROOT"
        )
    return Path(data).expanduser(), Path(out).expanduser()


__all__ = [
    "PhysicsConfigError",
    "PhysicsConfig",
    "BundleConfig",
    "BaseConfig",
    "CenterConfig",
    "CenterTrainingConfig",
    "CenterEvaluationConfig",
    "PathsConfig",
    "load_physics_config",
    "resolve_physics_roots",
    "center_kind_for",
    "SUPPORTED_CENTER_KINDS",
    "SUPPORTED_WINDOW_POLICIES",
]
