"""History-only and supervised descriptors for clustering initialisation.

Two kinds are strictly separated:

``history``
    A function of ``PhysicsInput`` history alone.  Safe at inference time.
``future``
    A function of the first ``T`` future steps of the **train** split.  It is
    used only to choose cluster initialisation labels and operator priors; it is
    never an input to a deployed model.

Both are per-node summaries followed by column standardisation over the train
rows.  Invalid elements are zero-filled before summarisation and the per-node
coverage is kept as an explicit feature so a masked node cannot look like a
genuine zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sbona.physics.data import PhysicsBundle
from sbona.physics.residuals import ResidualCache

HISTORY_FEATURE_NAMES: tuple[str, ...] = (
    "flow_mean",
    "flow_std",
    "flow_last",
    "flow_delta",
    "flow_slope",
    "flow_range",
    "flow_coverage",
    "occ_mean",
    "occ_last",
    "occ_delta",
    "speed_mean",
    "speed_last",
    "speed_delta",
    "reliability",
)
FUTURE_FEATURE_NAMES: tuple[str, ...] = (
    "flow_mean",
    "flow_delta",
    "flow_slope",
    "flow_max",
    "occ_mean",
    "occ_delta",
    "occ_slope",
    "speed_mean",
    "speed_delta",
    "speed_slope",
)
RESIDUAL_FEATURE_NAMES: tuple[str, ...] = (
    "residual_mean",
    "residual_std",
    "residual_last",
    "residual_delta",
    "residual_slope",
    "residual_sign",
    "residual_abs_mean",
)
HISTORY_CHUNK = 512


class DescriptorError(ValueError):
    """Raised for invalid descriptor requests."""


@dataclass(frozen=True)
class DescriptorNormalizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


def fit_descriptor_normalizer(values: np.ndarray) -> DescriptorNormalizer:
    if values.ndim != 2:
        raise DescriptorError("descriptor matrix must be [n, d]")
    mean = values.mean(axis=0, dtype=np.float64)
    std = values.std(axis=0, dtype=np.float64)
    std = np.where(std < 1e-8, 1.0, std)
    return DescriptorNormalizer(mean=mean.astype(np.float32), std=std.astype(np.float32))


def _slope(sequence: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Least-squares slope along axis 1 -> ``[..., N]``."""
    length = sequence.shape[1]
    steps = np.arange(length, dtype=np.float64)
    steps = steps - steps.mean()
    denominator = float((steps**2).sum())
    if valid is None:
        weights = np.ones(sequence.shape, dtype=np.float64)
    else:
        weights = valid.astype(np.float64)
    values = sequence.astype(np.float64) * weights
    mean = values.sum(axis=1, keepdims=True) / np.maximum(weights.sum(axis=1, keepdims=True), 1.0)
    return ((values - mean) * steps.reshape(1, length, 1) * weights).sum(axis=1) / max(
        denominator, 1e-9
    )


def _history_summary(
    raw: np.ndarray, z: np.ndarray, valid: np.ndarray, reliability: np.ndarray
) -> np.ndarray:
    """``raw`` [n,L,N,3], ``z`` [n,L,N,3] -> [n, N*features]."""
    flow = raw[..., 0].astype(np.float64)
    flow_valid = valid[..., 0]
    flow_safe = np.where(flow_valid, flow, 0.0)
    flow_count = np.maximum(flow_valid.sum(axis=1), 1)
    flow_mean = flow_safe.sum(axis=1) / flow_count
    flow_centered = np.where(flow_valid, flow - flow_mean[:, None, :], 0.0)
    flow_std = np.sqrt((flow_centered**2).sum(axis=1) / flow_count)
    flow_last = flow_safe[:, -1, :]
    flow_delta = (
        flow_safe[:, -1, :] - flow_safe[:, -2, :] if flow.shape[1] > 1 else np.zeros_like(flow_last)
    )
    flow_slope = _slope(flow_safe, flow_valid)
    flow_range = flow_safe.max(axis=1) - flow_safe.min(axis=1)
    coverage = flow_valid.mean(axis=1)
    features = [
        flow_mean,
        flow_std,
        flow_last,
        flow_delta,
        flow_slope,
        flow_range,
        coverage,
    ]
    for channel in (1, 2):
        values = z[..., channel].astype(np.float64)
        channel_valid = valid[..., channel]
        safe = np.where(channel_valid, values, 0.0)
        count = np.maximum(channel_valid.sum(axis=1), 1)
        features.extend(
            [
                safe.sum(axis=1) / count,
                safe[:, -1, :],
                safe[:, -1, :] - safe[:, -2, :]
                if values.shape[1] > 1
                else np.zeros_like(safe[:, -1, :]),
            ]
        )
    features.append(reliability.mean(axis=1).astype(np.float64))
    return np.concatenate(features, axis=1).astype(np.float32)


def history_descriptors(bundle: PhysicsBundle, split: str) -> np.ndarray:
    """History-only descriptor matrix aligned with ``bundle.starts[split]``."""
    starts = np.asarray(bundle.starts[split], dtype=np.int64)
    if starts.size == 0:
        raise DescriptorError(f"split {split!r} has no windows")
    length = bundle.history
    offsets = np.arange(-length, 0, dtype=np.int64)
    feature_size = len(HISTORY_FEATURE_NAMES) * bundle.num_nodes
    output = np.empty((starts.size, feature_size), dtype=np.float32)
    for begin in range(0, starts.size, HISTORY_CHUNK):
        end = min(begin + HISTORY_CHUNK, starts.size)
        index = starts[begin:end, None] + offsets[None, :]
        raw = np.asarray(bundle.raw[index], dtype=np.float64)
        z = np.asarray(bundle.traffic_z[index], dtype=np.float32)
        valid = np.asarray(bundle.feature_valid[index], dtype=bool)
        reliability = np.asarray(bundle.reliability[index], dtype=bool)
        output[begin:end] = _history_summary(raw, z, valid, reliability)
    return output


def input_history_descriptors(inp) -> np.ndarray:
    """Same features as history_descriptors, directly from a deployable input."""

    def cpu(value):
        return value.detach().cpu().numpy()

    return _history_summary(
        cpu(inp.traffic_raw),
        cpu(inp.traffic_z),
        cpu(inp.feature_valid),
        cpu(inp.physical_reliability),
    )


def future_descriptors(bundle: PhysicsBundle, split: str = "train") -> np.ndarray:
    """Supervised future q/o/v descriptor matrix; train use only.

    Raises for ``val``/``test`` unless the caller explicitly overrides
    ``allow_non_train``; this keeps a future descriptor from leaking into an
    inference path by accident.
    """
    if split != "train":
        raise DescriptorError("future descriptors are train-only")
    starts = np.asarray(bundle.starts[split], dtype=np.int64)
    length = bundle.horizon
    offsets = np.arange(length, dtype=np.int64)
    feature_size = len(FUTURE_FEATURE_NAMES) * bundle.num_nodes
    output = np.empty((starts.size, feature_size), dtype=np.float32)
    for begin in range(0, starts.size, HISTORY_CHUNK):
        end = min(begin + HISTORY_CHUNK, starts.size)
        index = starts[begin:end, None] + offsets[None, :]
        raw = np.asarray(bundle.raw[index], dtype=np.float64)
        valid = np.asarray(bundle.feature_valid[index], dtype=bool)
        features: list[np.ndarray] = []
        for channel in (0, 1, 2):
            values = np.where(valid[..., channel], raw[..., channel], 0.0)
            count = np.maximum(valid[..., channel].sum(axis=1), 1)
            mean = values.sum(axis=1) / count
            features.append(mean)
            features.append(values[:, -1, :] - values[:, 0, :])
            features.append(_slope(values, valid[..., channel]))
            if channel == 0:
                features.append(values.max(axis=1))
        output[begin:end] = np.concatenate(features, axis=1)
    return output


def residual_descriptors(cache: ResidualCache) -> np.ndarray:
    """Per-sample residual shape descriptor (safe for analysis only)."""
    residual = cache.residual[..., 0].astype(np.float64)  # [n, T, N]
    valid = cache.valid[..., 0]
    safe = np.where(valid, residual, 0.0)
    count = np.maximum(valid.sum(axis=1), 1)
    mean = safe.sum(axis=1) / count
    centered = np.where(valid, residual - mean[:, None, :], 0.0)
    std = np.sqrt((centered**2).sum(axis=1) / count)
    last = safe[:, -1, :]
    delta = safe[:, -1, :] - safe[:, 0, :]
    slope = _slope(safe, valid)
    signs = np.where(valid, np.sign(residual), 0.0).sum(axis=1)
    sign_fraction = signs / count
    abs_mean = np.abs(safe).sum(axis=1) / count
    return np.concatenate([mean, std, last, delta, slope, sign_fraction, abs_mean], axis=1).astype(
        np.float32
    )


def align_descriptors(
    values: np.ndarray,
    bundle: PhysicsBundle,
    split: str,
    cache: ResidualCache,
) -> np.ndarray:
    """Select descriptor rows in residual-cache order.

    A bounded export covers only a subset of the split, so a full-split
    descriptor matrix cannot be concatenated with it directly.
    """
    full = np.asarray(bundle.starts[split], dtype=np.int64)
    lookup = {int(origin): row for row, origin in enumerate(full)}
    origins = np.asarray(cache.arrays["origins"], dtype=np.int64)
    try:
        index = np.array([lookup[int(origin)] for origin in origins], dtype=np.int64)
    except KeyError as exc:  # pragma: no cover - identity check catches this first
        raise DescriptorError(f"cache origin {exc.args[0]} is not in split {split!r}") from exc
    return np.asarray(values, dtype=np.float32)[index]


def combined_descriptors(parts: list[np.ndarray]) -> np.ndarray:
    if not parts:
        raise DescriptorError("at least one descriptor block is required")
    rows = {part.shape[0] for part in parts}
    if len(rows) != 1:
        raise DescriptorError("descriptor blocks must have the same number of rows")
    return np.concatenate(parts, axis=1)


__all__ = [
    "HISTORY_FEATURE_NAMES",
    "FUTURE_FEATURE_NAMES",
    "RESIDUAL_FEATURE_NAMES",
    "DescriptorError",
    "DescriptorNormalizer",
    "fit_descriptor_normalizer",
    "history_descriptors",
    "future_descriptors",
    "residual_descriptors",
    "combined_descriptors",
    "align_descriptors",
]
