"""Clustering initialisation and the history-only coefficient closed loop."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sbona.physics.coefficients import (
    CoefficientError,
    load_predictor,
    save_predictor,
    train_coefficients,
)
from sbona.physics.descriptors import (
    align_descriptors,
    future_descriptors,
    history_descriptors,
    residual_descriptors,
)
from sbona.physics.dictionary import Dictionary
from sbona.physics.initialization import (
    ClusteringConfig,
    ClusterInitResult,
    InitializationError,
    cluster_dictionary,
    cluster_residuals,
)


def test_residual_descriptors_align_with_cache(residual_caches) -> None:
    train = residual_caches["train"]
    values = residual_descriptors(train)
    assert values.shape[0] == train.num_samples
    assert np.isfinite(values).all()


def test_history_descriptors_are_finite_and_aligned(bundle) -> None:
    values = history_descriptors(bundle, "train")
    assert values.shape[0] == int(bundle.starts["train"].size)
    assert np.isfinite(values).all()


def test_future_descriptors_are_train_only(bundle) -> None:
    values = future_descriptors(bundle, "train")
    assert values.shape[0] == int(bundle.starts["train"].size)
    with pytest.raises(Exception, match="train-only"):
        future_descriptors(bundle, "val")


def test_residual_clustering_exports_templates_and_priors(
    residual_caches, bundle
) -> None:
    train = residual_caches["train"]
    init = cluster_residuals(
        train,
        config=ClusteringConfig(
            clusters=3,
            mode="residual",
            seed=11,
            stability_seeds=(11, 12),
            max_samples=200,
        ),
        history=align_descriptors(
            history_descriptors(bundle, "train"), bundle, "train", train
        ),
    )
    assert isinstance(init, ClusterInitResult)
    assert init.labels.shape == (train.num_samples,)
    assert int(init.sizes.sum()) == train.num_samples
    assert init.mean_templates.shape == (3, *train.residual.shape[1:])
    assert init.medoid_templates.shape == init.mean_templates.shape
    assert len(init.operator_init) == 3
    for entry in init.operator_init:
        assert 0.1 <= entry["strength"] <= 4.0
        assert entry["size"] >= 0
    assert init.stability["adjusted_rand_mean"] is not None
    dictionary = cluster_dictionary(init)
    assert dictionary.kind == "cluster"
    assert dictionary.count == 3
    document = init.to_dict()
    assert document["cluster_count"] == 3
    assert len(document["medoid_indices"]) == 3


def test_physics_guided_clustering_uses_future_descriptors(
    residual_caches, bundle
) -> None:
    train = residual_caches["train"]
    init = cluster_residuals(
        train,
        config=ClusteringConfig(clusters=2, mode="physics", seed=11, max_samples=200),
        future=align_descriptors(
            future_descriptors(bundle, "train"),
            bundle,
            "train",
            residual_caches["train"],
        ),
    )
    assert init.mean_templates.shape[0] == 2
    assert any(name.startswith("future.") for name in init.descriptor_names)


def test_physics_clustering_requires_future_descriptors(residual_caches) -> None:
    with pytest.raises(InitializationError, match="future"):
        cluster_residuals(
            residual_caches["train"],
            config=ClusteringConfig(clusters=2, mode="physics"),
        )


def test_clustering_rejects_val_cache(residual_caches) -> None:
    with pytest.raises(InitializationError, match="train"):
        cluster_residuals(residual_caches["val"])


def _dictionary(residual_caches, bundle, clusters: int = 3) -> Dictionary:
    init = cluster_residuals(
        residual_caches["train"],
        config=ClusteringConfig(clusters=clusters, seed=11, max_samples=200),
        history=align_descriptors(
            history_descriptors(bundle, "train"),
            bundle,
            "train",
            residual_caches["train"],
        ),
    )
    return cluster_dictionary(init)


def test_train_coefficients_reports_center_oracle_and_predicted(
    physics_config, bundle, residual_caches, tmp_path
) -> None:
    dictionary = _dictionary(residual_caches, bundle)
    result = train_coefficients(
        dictionary,
        bundle,
        residual_caches["train"],
        residual_caches["val"],
        physics_config,
        device=torch.device("cpu"),
        kind="linear",
        ridge=1e-4,
        batch_limit=3,
    )
    document = result["document"]
    assert document["schema_version"] == "physics_coefficients_v1"
    assert document["evaluation_scope"] == "limited_smoke"
    assert document["scientific"] is False
    for method in ("center", "oracle", "predicted"):
        assert document["methods"][method]["raw_mae_all"] is not None
    assert document["methods"]["oracle"]["raw_mae_all"] <= document["methods"]["center"][
        "raw_mae_all"
    ] + 1e-6
    predictor = result["predictor"]
    features = history_descriptors(bundle, "val")[:3 * physics_config.training.eval_batch_size]
    predicted = predictor.predict(features)
    assert predicted.shape == (features.shape[0], dictionary.count)
    path = save_predictor(tmp_path / "predictor", predictor)
    reloaded = load_predictor(path)
    np.testing.assert_allclose(reloaded.predict(features), predicted, rtol=1e-5, atol=1e-6)


def test_mean_predictor_is_constant(physics_config, bundle, residual_caches) -> None:
    dictionary = _dictionary(residual_caches, bundle, clusters=2)
    result = train_coefficients(
        dictionary,
        bundle,
        residual_caches["train"],
        residual_caches["val"],
        physics_config,
        device=torch.device("cpu"),
        kind="mean",
        batch_limit=2,
    )
    predictor = result["predictor"]
    features = history_descriptors(bundle, "val")[:4]
    predicted = predictor.predict(features)
    assert np.allclose(predicted, predicted[0])
    assert result["document"]["methods"]["predicted"]["raw_mae_all"] is not None


def test_mlp_predictor_runs_with_output_space_loss(
    physics_config, bundle, residual_caches
) -> None:
    dictionary = _dictionary(residual_caches, bundle, clusters=2)
    result = train_coefficients(
        dictionary,
        bundle,
        residual_caches["train"],
        residual_caches["val"],
        physics_config,
        device=torch.device("cpu"),
        kind="mlp",
        batch_limit=2,
        mlp_hidden=8,
        mlp_epochs=1,
        mlp_patience=1,
    )
    assert result["predictor"].kind == "mlp"
    assert result["document"]["methods"]["predicted"]["raw_mae_all"] is not None


def test_coefficient_training_rejects_mismatched_caches(
    physics_config, bundle, residual_caches
) -> None:
    dictionary = _dictionary(residual_caches, bundle, clusters=2)
    val = residual_caches["val"]
    forged = type(val)(
        folder=val.folder,
        identity={**val.identity, "center_checkpoint_hash": "0" * 64},
        arrays=val.arrays,
        metadata=val.metadata,
    )
    with pytest.raises(CoefficientError, match="different centers"):
        train_coefficients(
            dictionary,
            bundle,
            residual_caches["train"],
            forged,
            physics_config,
            device=torch.device("cpu"),
            kind="mean",
            batch_limit=1,
        )
