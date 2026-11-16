"""Clustering initialisation for the physics dictionary (C=8/16/32).

Initialisation is a *training-time* decision.  Clusters are fitted on train
residuals; medoids, mean templates and bounded operator-strength priors are
exported, but the deployed forward pass never receives a cluster label, a
future descriptor or the target suffix.

Four controls are kept distinct and reported:

* ``manual``      - caller-supplied atoms (no clustering);
* ``residual``    - clusters on residual shape only;
* ``physics``     - clusters on residual + train future q/o/v descriptors;
* ``pca``/``learned`` - non-cluster baselines handled by ``dictionary.py``.

Only ``train`` caches are accepted, so a validation split can never influence
cluster centres or operator priors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from sbona.physics.descriptors import (
    DescriptorNormalizer,
    combined_descriptors,
    fit_descriptor_normalizer,
    residual_descriptors,
)
from sbona.physics.dictionary import Dictionary, template_dictionary
from sbona.physics.residuals import ResidualCache

CLUSTER_MODES: tuple[str, ...] = ("residual", "physics")
DEFAULT_CLUSTERS = 16


class InitializationError(ValueError):
    """Raised for invalid clustering initialisation requests."""


@dataclass(frozen=True)
class ClusteringConfig:
    clusters: int = DEFAULT_CLUSTERS
    mode: str = "residual"
    seed: int = 11
    max_samples: int = 20000
    standardize: bool = True
    stability_seeds: tuple[int, ...] = ()
    small_residual_quantile: float = 0.1
    strength_bounds: tuple[float, float] = (0.1, 4.0)
    representation: str = "trajectory"
    shape_normalize: bool = False

    def __post_init__(self) -> None:
        if self.clusters < 1:
            raise InitializationError("clusters must be >= 1")
        if self.representation not in ("trajectory", "summary"):
            raise InitializationError("representation must be trajectory or summary")
        if self.mode not in CLUSTER_MODES:
            raise InitializationError(f"unknown clustering mode {self.mode!r}")
        if not (0.0 <= self.small_residual_quantile < 1.0):
            raise InitializationError("small_residual_quantile must be in [0, 1)")
        low, high = self.strength_bounds
        if low <= 0 or high < low:
            raise InitializationError("strength_bounds must be positive and ordered")
        if self.stability_seeds:
            if len(set(self.stability_seeds)) != len(self.stability_seeds):
                raise InitializationError("stability_seeds must not repeat")

    def to_dict(self) -> dict[str, Any]:
        return {
            "clusters": int(self.clusters),
            "mode": self.mode,
            "seed": int(self.seed),
            "max_samples": int(self.max_samples),
            "standardize": bool(self.standardize),
            "stability_seeds": [int(value) for value in self.stability_seeds],
            "small_residual_quantile": float(self.small_residual_quantile),
            "strength_bounds": [float(value) for value in self.strength_bounds],
            "representation": self.representation,
            "shape_normalize": self.shape_normalize,
        }


@dataclass(frozen=True)
class ClusterInitResult:
    labels: np.ndarray  # int64 [n]
    centroids: np.ndarray  # float32 [C, d] standardized space
    descriptor_names: tuple[str, ...]
    normalizer: DescriptorNormalizer | None
    mean_templates: np.ndarray  # float32 [C, T, N, 1]
    medoid_templates: np.ndarray  # float32 [C, T, N, 1]
    medoid_indices: np.ndarray  # int64 [C]
    sizes: np.ndarray  # int64 [C]
    operator_init: list[dict[str, Any]] = field(default_factory=list)
    stability: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    sample_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "physics_cluster_init_v1",
            "config": dict(self.config),
            "descriptor_names": list(self.descriptor_names),
            "descriptor_dim": int(self.centroids.shape[1]),
            "sample_count": int(self.sample_count),
            "cluster_count": int(self.centroids.shape[0]),
            "sizes": [int(value) for value in self.sizes],
            "medoid_indices": [int(value) for value in self.medoid_indices],
            "operator_init": list(self.operator_init),
            "stability": dict(self.stability),
            "normalizer": None if self.normalizer is None else self.normalizer.to_dict(),
        }


def _kmeans(
    values: np.ndarray,
    clusters: int,
    *,
    seed: int,
    n_init: int = 4,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """sklearn KMeans when available, deterministic NumPy fallback otherwise."""
    try:
        from sklearn.cluster import KMeans

        model = KMeans(
            n_clusters=int(clusters),
            n_init=int(n_init),
            max_iter=int(max_iter),
            random_state=int(seed),
        )
        labels = model.fit_predict(values)
        return labels.astype(np.int64), model.cluster_centers_.astype(np.float32)
    except ImportError:
        return _numpy_kmeans(values, clusters, seed=seed, n_init=n_init, max_iter=max_iter)


def _numpy_kmeans(
    values: np.ndarray,
    clusters: int,
    *,
    seed: int,
    n_init: int = 4,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    best_inertia = np.inf
    best_labels = np.zeros(values.shape[0], dtype=np.int64)
    best_centers = np.zeros((clusters, values.shape[1]), dtype=np.float32)
    for _ in range(max(1, n_init)):
        first = rng.integers(values.shape[0])
        centers = [values[first]]
        distance = ((values - centers[0]) ** 2).sum(axis=1)
        for _ in range(1, clusters):
            probability = distance / max(distance.sum(), 1e-12)
            index = int(rng.choice(values.shape[0], p=probability))
            centers.append(values[index])
            distance = np.minimum(distance, ((values - values[index]) ** 2).sum(axis=1))
        center_array = np.stack(centers).astype(np.float32)
        labels = np.zeros(values.shape[0], dtype=np.int64)
        for _ in range(max_iter):
            distances = (
                (values**2).sum(axis=1)[:, None]
                - 2.0 * values @ center_array.T
                + (center_array**2).sum(axis=1)[None, :]
            )
            new_labels = distances.argmin(axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for cluster in range(clusters):
                members = values[labels == cluster]
                if members.size:
                    center_array[cluster] = members.mean(axis=0)
        inertia = float(((values - center_array[labels]) ** 2).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centers = center_array
    return best_labels, best_centers


def _adjusted_rand(labels_a: np.ndarray, labels_b: np.ndarray) -> float | None:
    try:
        from sklearn.metrics import adjusted_rand_score

        return float(adjusted_rand_score(labels_a, labels_b))
    except ImportError:
        return None


def _subsample(values: np.ndarray, limit: int, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
    if values.shape[0] <= limit:
        return values, None
    rng = np.random.default_rng(seed)
    index = np.sort(rng.choice(values.shape[0], size=int(limit), replace=False))
    return values[index], index


def cluster_residuals(
    cache: ResidualCache,
    *,
    config: ClusteringConfig | None = None,
    history: np.ndarray | None = None,
    future: np.ndarray | None = None,
) -> ClusterInitResult:
    """Fit train-only clusters and export templates/operator priors."""
    config = config or ClusteringConfig()
    if cache.split != "train":
        raise InitializationError("clustering may only use the train residual cache")
    if config.representation == "trajectory":
        values = np.where(cache.valid, cache.residual, 0).reshape(cache.num_samples, -1)
        if config.shape_normalize:
            values = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-6)
        blocks = [values]
        names = [f"residual.coordinate_{i}" for i in range(values.shape[1])]
    else:
        blocks = [residual_descriptors(cache)]
        names = [f"residual.{name}" for name in _residual_names()]
    if config.mode == "physics":
        if future is None:
            raise InitializationError(
                "physics-guided clustering needs train future q/o/v descriptors"
            )
        blocks.append(np.asarray(future, dtype=np.float32))
        names.extend(f"future.{index}" for index in range(future.shape[1]))
    if history is not None:
        blocks.append(np.asarray(history, dtype=np.float32))
        names.extend(f"history.{index}" for index in range(history.shape[1]))
    matrix = combined_descriptors(blocks)
    if matrix.shape[0] != cache.num_samples:
        raise InitializationError("descriptor row count must match the residual cache sample count")

    normalizer = fit_descriptor_normalizer(matrix) if config.standardize else None
    values = normalizer.transform(matrix) if normalizer is not None else matrix
    fit_values, fit_index = _subsample(values, config.max_samples, config.seed)
    labels_fit, centroids = _kmeans(fit_values, config.clusters, seed=config.seed)
    labels = np.full(cache.num_samples, -1, dtype=np.int64)
    if fit_index is None:
        labels = labels_fit
    else:
        distances = (
            (values**2).sum(axis=1)[:, None]
            - 2.0 * values @ centroids.T
            + (centroids**2).sum(axis=1)[None, :]
        )
        labels = distances.argmin(axis=1).astype(np.int64)

    residual = cache.residual
    valid = cache.valid
    mean_templates = np.zeros((config.clusters, *residual.shape[1:]), dtype=np.float32)
    medoid_templates = np.zeros_like(mean_templates)
    medoid_indices = np.zeros((config.clusters,), dtype=np.int64)
    sizes = np.zeros((config.clusters,), dtype=np.int64)
    for cluster in range(config.clusters):
        members = np.flatnonzero(labels == cluster)
        sizes[cluster] = members.size
        if members.size == 0:
            continue
        member_residual = residual[members]
        member_valid = valid[members]
        count = np.maximum(member_valid.sum(axis=0), 1)
        mean = (member_residual * member_valid).sum(axis=0) / count
        mean_templates[cluster] = mean.astype(np.float32)
        local = values[members] - centroids[cluster]
        medoid = members[int(np.argmin((local**2).sum(axis=1)))]
        medoid_indices[cluster] = int(medoid)
        medoid_templates[cluster] = residual[medoid]

    magnitudes = np.abs(mean_templates).reshape(config.clusters, -1).mean(axis=1)
    reference = float(np.median(magnitudes[magnitudes > 0])) if np.any(magnitudes > 0) else 1.0
    low, high = config.strength_bounds
    threshold = (
        float(np.quantile(magnitudes, config.small_residual_quantile))
        if config.clusters > 1
        else 0.0
    )
    operator_init = []
    for cluster in range(config.clusters):
        magnitude = float(magnitudes[cluster])
        strength = float(np.clip(magnitude / max(reference, 1e-9), low, high))
        operator_init.append(
            {
                "cluster": int(cluster),
                "mean_abs_residual": magnitude,
                "strength": strength,
                "small_residual": bool(magnitude <= threshold),
                "size": int(sizes[cluster]),
                "medoid_index": int(medoid_indices[cluster]),
            }
        )

    stability: dict[str, Any] = {}
    if config.stability_seeds:
        scores: list[float | None] = []
        for seed in config.stability_seeds:
            repeated, _ = _kmeans(fit_values, config.clusters, seed=int(seed), n_init=1)
            scores.append(_adjusted_rand(labels_fit, repeated))
        stability = {
            "seeds": [int(value) for value in config.stability_seeds],
            "adjusted_rand": scores,
            "adjusted_rand_mean": (
                float(np.mean([value for value in scores if value is not None]))
                if any(value is not None for value in scores)
                else None
            ),
            "method": "sklearn.adjusted_rand_score"
            if scores and scores[0] is not None
            else "unavailable",
        }

    return ClusterInitResult(
        labels=labels,
        centroids=centroids,
        descriptor_names=tuple(names),
        normalizer=normalizer,
        mean_templates=mean_templates,
        medoid_templates=medoid_templates,
        medoid_indices=medoid_indices,
        sizes=sizes,
        operator_init=operator_init,
        stability=stability,
        config=config.to_dict(),
        sample_count=int(cache.num_samples),
    )


def _residual_names() -> tuple[str, ...]:
    from sbona.physics.descriptors import RESIDUAL_FEATURE_NAMES

    return RESIDUAL_FEATURE_NAMES


def cluster_dictionary(
    init: ClusterInitResult,
    *,
    use_medoids: bool = False,
    seed: int = 11,
) -> Dictionary:
    templates = init.medoid_templates if use_medoids else init.mean_templates
    names = tuple(f"cluster_{index:02d}" for index in range(int(init.centroids.shape[0])))
    return template_dictionary(
        torch.from_numpy(np.ascontiguousarray(templates)),
        kind="cluster",
        names=names,
        seed=seed,
        metadata={
            "initialization": init.to_dict(),
            "template_source": "medoid" if use_medoids else "cluster_mean",
        },
    )


__all__ = [
    "CLUSTER_MODES",
    "DEFAULT_CLUSTERS",
    "InitializationError",
    "ClusteringConfig",
    "ClusterInitResult",
    "cluster_residuals",
    "cluster_dictionary",
]
