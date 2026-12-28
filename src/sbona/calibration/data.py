"""Read the native evaluate --save-predictions format without touching model weights."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Forecast:
    origins: np.ndarray
    mean: np.ndarray
    sigma: np.ndarray
    target: np.ndarray
    valid: np.ndarray

    def __post_init__(self):
        shape = self.mean.shape
        if len(shape) != 3 or not all(shape):
            raise ValueError("expected nonempty [origin,horizon,node] forecasts")
        if (
            self.origins.shape != (shape[0],)
            or self.origins.dtype.kind not in "iu"
            or (np.diff(self.origins.astype(np.int64)) <= 0).any()
        ):
            raise ValueError("origins must be strictly increasing integer steps")
        for a in (self.sigma, self.target, self.valid):
            if a.shape != shape:
                raise ValueError("inconsistent forecast shapes")
        if self.valid.dtype != bool or not self.valid.any():
            raise ValueError("need a nonempty boolean validity mask")
        for a in (self.mean, self.target, self.sigma):
            if not np.isfinite(a[self.valid]).all():
                raise ValueError("nonfinite value at a valid target")
        if (self.sigma[self.valid] <= 0).any():
            raise ValueError("invalid scale")

    def __getitem__(self, rows):
        return Forecast(
            *(a[rows] for a in (self.origins, self.mean, self.sigma, self.target, self.valid))
        )

    def residual(self):
        return (self.target[self.valid] - self.mean[self.valid]) / self.sigma[self.valid]


def squeeze(x):
    return x[..., 0] if x.ndim == 4 and x.shape[-1] == 1 else x


def load_cache(folder: Path, split, doc):
    with np.load(folder / f"predictions_{split}.npz", allow_pickle=False) as f:
        for key, value in (
            ("split", split),
            ("seed", doc["seed"]),
            ("neighbors", doc["neighbors"]),
        ):
            if key in f and f[key].item() != value:
                raise ValueError(f"prediction cache {key} mismatch")
        for key in ("model_sha256", "bundle_fingerprint"):
            expected = (
                doc["model_sha256"]
                if key == "model_sha256"
                else doc["bundle_identity"]["bundle_fingerprint"]
            )
            if key in f and f[key].item() != expected:
                raise ValueError(f"prediction cache {key} mismatch")
        var = squeeze(f["variance"])
        valid = squeeze(f["valid"])
        if not np.isin(valid, [0, 1]).all():
            raise ValueError("invalid mask")
        if np.any((var < 0) & (valid == 1)):
            raise ValueError("negative variance")
        data = Forecast(
            f["origins"].astype(np.int64, casting="safe"),
            squeeze(f["mean"]),
            np.sqrt(np.maximum(var, 1e-12)),
            squeeze(f["target"]),
            valid.astype(bool),
        )
        verified = all(k in f for k in ("limited", "model_sha256", "bundle_fingerprint"))
        limited = bool(f["limited"]) if verified else None
    return data, limited


def split_rows(val, test=None):
    """Use disjoint target ranges. Never count overlapping labels across folds."""
    n, horizon, _ = val.mean.shape
    if test is not None:
        if val.mean.shape[1:] != test.mean.shape[1:]:
            raise ValueError("val/test dimension mismatch")
        if val.origins[-1] + horizon > test.origins[0]:
            raise ValueError("val and test target windows overlap")
    # Keep the same selection/calibration folds in development and test mode.
    # Last fifth is a development holdout. Final test labels never affect selection.
    bounds = [0, n // 5, 2 * n // 5, 4 * n // 5]
    folds = []
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        stop = np.searchsorted(val.origins, val.origins[stop] - horizon, side="right")
        if stop <= start:
            raise ValueError(
                "not enough origins for disjoint fit/audit/calibration; export more batches"
            )
        folds.append(val[start:stop])
    return (*folds, test if test is not None else val[bounds[-1] :])
