"""Residual export and PCA diagnostics for the frozen physics center.

The center predicts ``C_raw``; the residual is ``e = Y - C``.  A residual cache
is a strict, read-only artifact:

* it stores ``target/base/center/residual`` raw flow arrays, the target mask and
  the window origin of every sample;
* its identity pins the center checkpoint, base checkpoint, bundle, split and
  exact origin list, so a cache exported from an older center is rejected;
* it never stores a future descriptor or a target-derived input feature on the
  *input* side.  History keys are recovered from ``origins`` and the bundle.

PCA is fitted on the train split only.  Validation residuals are used for
projection diagnostics, never for fitting.  Invalid target elements are
excluded from every sum; for fitting they are mean-imputed (zero after
centering) and the policy is recorded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sbona.data.manifest import sha256_array
from sbona.evaluation.artifacts import write_json
from sbona.physics.config import PhysicsConfig
from sbona.physics.data import (
    PhysicsBundle,
    make_physics_loader,
    move_physics_sample,
)
from sbona.physics.identity import file_sha256, sha256_payload

RESIDUAL_SCHEMA = "physics_residual_cache_v1"
RESIDUAL_FILE = "residuals.npz"
RESIDUAL_METADATA = "metadata.json"
ANALYSIS_FILE = "residual_analysis.json"
ANALYSIS_TABLE = "residual_analysis.csv"
DEFAULT_PCA_DIMENSIONS: tuple[int, ...] = (4, 8, 16, 32, 64)
MASK_POLICY = "zero_fill_after_valid_mean_centering"


class ResidualError(RuntimeError):
    """Raised for a missing/inconsistent residual cache."""


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def residual_identity(
    *,
    cfg: PhysicsConfig,
    bundle: PhysicsBundle,
    center_checkpoint: str | Path,
    split: str,
) -> dict[str, Any]:
    starts = np.asarray(bundle.starts[split], dtype=np.int64)
    return {
        "schema_version": RESIDUAL_SCHEMA,
        "dataset": bundle.dataset,
        "split": split,
        "input_steps": int(bundle.history),
        "output_steps": int(bundle.horizon),
        "window_key": bundle.identity["window_key"],
        "bundle_fingerprint": bundle.identity["bundle_fingerprint"],
        "flow_scaler_hash": bundle.identity["flow_scaler_hash"],
        "node_order_hash": bundle.identity["node_order_hash"],
        "split_hash": bundle.identity["split_hash"],
        "graph_variant_hash": bundle.identity["graph_variant_hash"],
        "center_config_hash": cfg.center_identity_hash(bundle.num_nodes),
        "center_checkpoint_hash": file_sha256(center_checkpoint),
        "base_checkpoint_hash": None,
        "origins_hash": sha256_array(starts),
        "num_samples": int(starts.size),
        "num_nodes": int(bundle.num_nodes),
        "mask_policy": MASK_POLICY,
    }


def residual_dir(output_root: str | Path, dataset: str, run_id: str) -> Path:
    return Path(output_root) / "residuals" / dataset / run_id


def assert_cache_matches_bundle(cache: ResidualCache, bundle: PhysicsBundle) -> None:
    """Reject same-shaped caches from another dataset/scaler/window/graph."""
    expected = {
        "dataset": bundle.dataset,
        "input_steps": bundle.history,
        "output_steps": bundle.horizon,
        "num_nodes": bundle.num_nodes,
        **{
            k: bundle.identity[k]
            for k in (
                "window_key",
                "bundle_fingerprint",
                "flow_scaler_hash",
                "node_order_hash",
                "split_hash",
                "graph_variant_hash",
            )
        },
    }
    for key, value in expected.items():
        if cache.identity.get(key) != value:
            raise ResidualError(f"residual cache mismatch for {key}")
    origins = cache.arrays["origins"]
    starts = np.asarray(bundle.starts[cache.split], dtype=np.int64)
    if origins.size > starts.size or not np.array_equal(origins, starts[: origins.size]):
        raise ResidualError("residual origins do not match bundle windows")


def cache_evaluation_scope(caches, bundle: PhysicsBundle, batch_limit=None) -> dict:
    """Downstream evaluation must inherit bounded/smoke cache provenance."""
    limited = batch_limit is not None or any(
        c.identity.get("batch_limit") is not None
        or c.identity.get("center_smoke_batches") is not None
        or c.identity.get("base_smoke_batches") is not None
        or c.num_samples != len(bundle.starts[c.split])
        for c in caches
    )
    return {
        "evaluation_scope": "limited_smoke" if limited else "full_split",
        "scientific": not limited,
    }


@dataclass(frozen=True)
class ResidualCache:
    """In-memory view of one exported split."""

    folder: Path
    identity: dict[str, Any]
    arrays: dict[str, np.ndarray]
    metadata: dict[str, Any]

    @property
    def split(self) -> str:
        return str(self.identity["split"])

    @property
    def num_samples(self) -> int:
        return int(self.arrays["origins"].shape[0])

    @property
    def residual(self) -> np.ndarray:
        return self.arrays["residual_raw"]

    @property
    def valid(self) -> np.ndarray:
        return self.arrays["valid"]

    def summary(self) -> dict[str, Any]:
        return {
            "folder": str(self.folder),
            "split": self.split,
            "num_samples": self.num_samples,
            "identity": dict(self.identity),
            "counts": dict(self.metadata.get("counts", {})),
        }


def export_residual_cache(
    trainer: Any,
    *,
    cfg: PhysicsConfig,
    bundle: PhysicsBundle,
    center_checkpoint: str | Path,
    split: str,
    output_dir: str | Path,
    batch_limit: int | None = None,
    batch_size: int | None = None,
) -> ResidualCache:
    """Run the frozen center once over ``split`` and persist the residuals.

    ``trainer`` must expose ``model``, ``graph``, ``physical_graph`` and
    ``stats`` (normally a :class:`~sbona.physics.training.CenterTrainer` whose
    center weights were loaded from ``center_checkpoint``).
    """
    if split not in ("train", "val"):
        raise ResidualError(
            "residual export is limited to train/val; test residuals must stay unseen"
        )
    batch_limit = None if batch_limit is None else int(batch_limit)
    if batch_limit is not None and batch_limit < 1:
        raise ResidualError("batch_limit must be >= 1 when provided")
    device = trainer.device
    loader = make_physics_loader(
        bundle,
        split,
        int(batch_size or cfg.training.eval_batch_size),
        shuffle=False,
        seed=cfg.seed,
        num_workers=cfg.training.num_workers,
    )
    trainer.model.eval()
    trainer.model.backbone.set_mode("frozen")

    chunks: dict[str, list[np.ndarray]] = {
        "origins": [],
        "target_raw": [],
        "base_raw": [],
        "center_raw": [],
        "residual_raw": [],
        "valid": [],
        "relative_phase": [],
    }
    with torch.no_grad():
        for batch_index, sample in enumerate(loader):
            if batch_limit is not None and batch_index >= batch_limit:
                break
            moved = move_physics_sample(sample, device)
            output = trainer.model(
                moved.physics_input,
                trainer.graph,
                trainer.physical_graph,
                trainer.stats,
            )
            target = moved.target.values_raw
            residual = (target - output.center_pred_raw) * moved.target.valid.float()
            chunks["origins"].append(moved.physics_input.origins.cpu().numpy())
            chunks["target_raw"].append(target.cpu().numpy())
            chunks["base_raw"].append(output.base_pred_raw.cpu().numpy())
            chunks["center_raw"].append(output.center_pred_raw.cpu().numpy())
            chunks["residual_raw"].append(residual.cpu().numpy())
            chunks["valid"].append(moved.target.valid.cpu().numpy())
            chunks["relative_phase"].append(moved.physics_input.relative_phase.cpu().numpy())
    if not chunks["origins"]:
        raise ResidualError(f"no batches exported for split {split!r}")

    arrays = {name: np.concatenate(parts, axis=0) for name, parts in chunks.items()}
    arrays["origins"] = arrays["origins"].astype(np.int64)
    arrays["relative_phase"] = arrays["relative_phase"].astype(np.int64)
    arrays["valid"] = arrays["valid"].astype(bool)
    for name in ("target_raw", "base_raw", "center_raw", "residual_raw"):
        arrays[name] = arrays[name].astype(np.float32)
        arrays[name][~arrays["valid"]] = 0.0

    identity = residual_identity(
        cfg=cfg,
        bundle=bundle,
        center_checkpoint=center_checkpoint,
        split=split,
    )
    identity["base_checkpoint_hash"] = str(trainer.hashes.get("base_checkpoint_hash"))
    identity["batch_limit"] = batch_limit
    # A full export of a smoke-trained center is still a smoke artifact.
    from sbona.training.checkpoint import load_checkpoint

    checkpoint_payload = load_checkpoint(center_checkpoint, map_location="cpu")
    identity["center_smoke_batches"] = checkpoint_payload.get("smoke_batches")
    identity["base_smoke_batches"] = checkpoint_payload.get("base_smoke_batches")
    if batch_limit is not None:
        identity["origins_hash"] = sha256_array(arrays["origins"])

    import math

    valid_count = int(arrays["valid"].sum())
    per_sample_valid = arrays["valid"].reshape(arrays["valid"].shape[0], -1).sum(axis=1)
    zero_mask = per_sample_valid > 0
    residual_flat = arrays["residual_raw"].reshape(arrays["residual_raw"].shape[0], -1)
    abs_sum = float(np.abs(residual_flat[:, :]).sum())
    sq_sum = float((residual_flat.astype(np.float64) ** 2).sum())
    exact_zero = int(np.sum(np.all(residual_flat == 0.0, axis=1) & zero_mask))
    counts = {
        "samples": int(arrays["origins"].shape[0]),
        "valid_elements": valid_count,
        "total_elements": int(arrays["valid"].size),
        "coverage": valid_count / float(arrays["valid"].size),
        "all_zero_residual_samples": exact_zero,
        "abs_sum": abs_sum,
        "sq_sum": sq_sum,
        "residual_mae": abs_sum / valid_count if valid_count else None,
        "residual_rmse": math.sqrt(sq_sum / valid_count) if valid_count else None,
    }
    metadata = {
        "schema_version": RESIDUAL_SCHEMA,
        "created_at": _now(),
        "identity": identity,
        "counts": counts,
        "center_parameter_report": (
            trainer.model.trainable_parameter_report()
            if hasattr(trainer.model, "trainable_parameter_report")
            else None
        ),
        "arrays": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in arrays.items()
        },
    }

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / RESIDUAL_FILE, **arrays)
    write_json(folder / RESIDUAL_METADATA, metadata)
    return ResidualCache(folder=folder, identity=identity, arrays=arrays, metadata=metadata)


def load_residual_cache(
    folder: str | Path,
    *,
    expected_identity: dict[str, Any] | None = None,
) -> ResidualCache:
    folder = Path(folder)
    metadata_path = folder / RESIDUAL_METADATA
    arrays_path = folder / RESIDUAL_FILE
    if not metadata_path.is_file() or not arrays_path.is_file():
        raise ResidualError(f"residual cache is incomplete: {folder}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    identity = dict(metadata.get("identity", {}))
    if identity.get("schema_version") != RESIDUAL_SCHEMA:
        raise ResidualError(f"unsupported residual schema {identity.get('schema_version')!r}")
    if expected_identity is not None:
        for key, value in expected_identity.items():
            if value is None:
                continue
            if identity.get(key) != value:
                raise ResidualError(
                    f"residual cache mismatch for {key}: cache={identity.get(key)!r}, "
                    f"expected={value!r}; re-export from the current center"
                )
    with np.load(arrays_path, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    for name in ("origins", "target_raw", "base_raw", "center_raw", "residual_raw", "valid"):
        if name not in arrays:
            raise ResidualError(f"residual cache missing array {name!r}")
    return ResidualCache(folder=folder, identity=identity, arrays=arrays, metadata=metadata)


# -- PCA diagnostics --------------------------------------------------------


def _flatten(cache: ResidualCache) -> tuple[np.ndarray, np.ndarray]:
    residual = cache.residual.reshape(cache.num_samples, -1).astype(np.float32)
    valid = cache.valid.reshape(cache.num_samples, -1).astype(bool)
    return residual, valid


def _masked_pca_spectrum(
    residual: np.ndarray,
    valid: np.ndarray,
    *,
    with_mean: bool,
    max_components: int,
    max_samples: int,
    seed: int,
) -> dict[str, Any]:
    """One covariance eigendecomposition shared by every requested M.

    Computing an SVD/eigh per candidate dimension would repeat the same work;
    here the spectrum is computed once and slices are taken from it.
    """
    _, features = residual.shape
    usable = np.flatnonzero(valid.any(axis=1))
    if usable.size == 0:
        raise ResidualError("no sample has a valid residual element")
    if with_mean:
        count = valid[usable].sum(axis=0)
        mean = np.divide(
            (residual[usable] * valid[usable]).sum(axis=0),
            count,
            out=np.zeros(features, dtype=np.float32),
            where=count > 0,
        )
    else:
        mean = np.zeros(features, dtype=np.float32)
    if usable.size > max_samples:
        rng = np.random.default_rng(seed)
        fit_index = np.sort(rng.choice(usable, size=max_samples, replace=False))
    else:
        fit_index = usable
    centered = (residual[fit_index] - mean) * valid[fit_index]
    covariance = (centered.T @ centered) / float(max(centered.shape[0] - 1, 1))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance.astype(np.float64))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order], 0.0, None)
    keep = min(max(int(max_components), 1), features)
    return {
        "mean": mean,
        "components": eigenvectors[:, order][:, :keep].astype(np.float32),
        "eigenvalues": eigenvalues,
        "fit_samples": int(fit_index.size),
    }


def _fit_masked_pca(
    residual: np.ndarray,
    valid: np.ndarray,
    *,
    dimension: int,
    with_mean: bool,
    max_samples: int,
    seed: int,
) -> dict[str, Any]:
    if dimension < 1:
        raise ResidualError("PCA dimension must be >= 1")
    spectrum = _masked_pca_spectrum(
        residual,
        valid,
        with_mean=with_mean,
        max_components=dimension,
        max_samples=max_samples,
        seed=seed,
    )
    k = min(int(dimension), int(spectrum["components"].shape[1]))
    eigenvalues = spectrum["eigenvalues"]
    total = float(eigenvalues.sum())
    captured = float(eigenvalues[:k].sum())
    return {
        "mean": spectrum["mean"],
        "components": spectrum["components"][:, :k],
        "explained_variance": eigenvalues[:k],
        "explained_ratio": float(captured / total) if total > 0 else 0.0,
        "fit_samples": spectrum["fit_samples"],
    }


def _reconstruction_error(
    residual: np.ndarray, valid: np.ndarray, reconstruction: np.ndarray
) -> dict[str, Any]:
    difference = (reconstruction - residual) * valid
    count = int(valid.sum())
    if count == 0:
        return {"mae": None, "rmse": None, "count": 0}
    abs_sum = float(np.abs(difference).sum())
    sq_sum = float((difference.astype(np.float64) ** 2).sum())
    return {
        "mae": abs_sum / count,
        "rmse": float(np.sqrt(sq_sum / count)),
        "count": count,
    }


def analyze_residuals(
    train: ResidualCache,
    val: ResidualCache,
    *,
    dimensions: tuple[int, ...] = DEFAULT_PCA_DIMENSIONS,
    with_mean_options: tuple[bool, ...] = (True, False),
    max_fit_samples: int = 4000,
    seed: int = 11,
) -> dict[str, Any]:
    """Fit PCA on train residuals and report validation reconstruction."""
    if train.split != "train" or val.split != "val":
        raise ResidualError("PCA must be fitted on train and evaluated on val")
    train_residual, train_valid = _flatten(train)
    val_residual, val_valid = _flatten(val)
    if train_residual.shape[1] != val_residual.shape[1]:
        raise ResidualError("train/val residual feature dimensions differ")

    max_dimension = max(int(value) for value in dimensions)
    rows: list[dict[str, Any]] = []
    for with_mean in with_mean_options:
        spectrum = _masked_pca_spectrum(
            train_residual,
            train_valid,
            with_mean=with_mean,
            max_components=max_dimension,
            max_samples=max_fit_samples,
            seed=seed,
        )
        eigenvalues = spectrum["eigenvalues"]
        total = float(eigenvalues.sum())
        centered = (val_residual - spectrum["mean"]) * val_valid
        for dimension in dimensions:
            k = min(int(dimension), int(spectrum["components"].shape[1]))
            components = spectrum["components"][:, :k]
            coefficients = centered @ components
            reconstruction = coefficients @ components.T
            if with_mean:
                reconstruction = reconstruction + spectrum["mean"]
            error = _reconstruction_error(val_residual, val_valid, reconstruction)
            captured = float(eigenvalues[:k].sum())
            rows.append(
                {
                    "dimension": int(dimension),
                    "with_mean": bool(with_mean),
                    "explained_ratio": float(captured / total) if total > 0 else 0.0,
                    "explained_variance": captured,
                    "fit_samples": spectrum["fit_samples"],
                    "val_reconstruction_mae": error["mae"],
                    "val_reconstruction_rmse": error["rmse"],
                    "val_elements": error["count"],
                }
            )

    train_valid_count = int(train_valid.sum())
    val_valid_count = int(val_valid.sum())
    train_abs = float(np.abs(train_residual * train_valid).sum())
    val_abs = float(np.abs(val_residual * val_valid).sum())
    return {
        "schema_version": "physics_residual_analysis_v1",
        "created_at": _now(),
        "mask_policy": MASK_POLICY,
        "train": {
            "folder": str(train.folder),
            "samples": train.num_samples,
            "valid_elements": train_valid_count,
            "residual_mae": train_abs / train_valid_count if train_valid_count else None,
            "identity": dict(train.identity),
        },
        "val": {
            "folder": str(val.folder),
            "samples": val.num_samples,
            "valid_elements": val_valid_count,
            "residual_mae": val_abs / val_valid_count if val_valid_count else None,
            "identity": dict(val.identity),
        },
        "dimensions": [int(value) for value in dimensions],
        "with_mean_options": [bool(value) for value in with_mean_options],
        "max_fit_samples": int(max_fit_samples),
        "seed": int(seed),
        "rows": rows,
        "identity_hash": sha256_payload({"train": train.identity, "val": val.identity}),
    }


def write_residual_analysis(folder: str | Path, document: dict[str, Any]) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / ANALYSIS_FILE, document)
    table = folder / ANALYSIS_TABLE
    rows = document.get("rows", [])
    columns = (
        "dimension",
        "with_mean",
        "explained_ratio",
        "explained_variance",
        "fit_samples",
        "val_reconstruction_mae",
        "val_reconstruction_rmse",
        "val_elements",
    )
    import csv

    with table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in columns})
    return table


@dataclass(frozen=True)
class PcaBasis:
    """A static residual PCA basis in ``[M, T, N, 1]`` template form."""

    mean: np.ndarray  # [D]
    components: np.ndarray  # [k, D]
    dimension: int
    shape: tuple[int, ...]

    def templates(self) -> np.ndarray:
        return self.components.reshape((self.dimension, *self.shape))

    def mean_template(self) -> np.ndarray:
        return self.mean.reshape(self.shape)


def fit_pca_basis(
    residual: ResidualCache,
    *,
    dimension: int,
    with_mean: bool = True,
    max_samples: int = 4000,
    seed: int = 11,
) -> PcaBasis:
    """Fit a PCA basis on one (normally train) residual cache."""
    values, valid = _flatten(residual)
    fit = _fit_masked_pca(
        values,
        valid,
        dimension=dimension,
        with_mean=with_mean,
        max_samples=max_samples,
        seed=seed,
    )
    shape = tuple(residual.residual.shape[1:])
    return PcaBasis(
        mean=fit["mean"],
        components=fit["components"].T,
        dimension=int(fit["components"].shape[1]),
        shape=shape,
    )


__all__ = [
    "RESIDUAL_SCHEMA",
    "RESIDUAL_FILE",
    "RESIDUAL_METADATA",
    "ANALYSIS_FILE",
    "ANALYSIS_TABLE",
    "DEFAULT_PCA_DIMENSIONS",
    "MASK_POLICY",
    "ResidualError",
    "ResidualCache",
    "PcaBasis",
    "residual_identity",
    "residual_dir",
    "export_residual_cache",
    "load_residual_cache",
    "analyze_residuals",
    "write_residual_analysis",
    "fit_pca_basis",
]
