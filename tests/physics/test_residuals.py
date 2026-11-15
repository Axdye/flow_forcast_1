"""Residual export/identity and PCA diagnostics on a synthetic bundle."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from sbona.evaluation.artifacts import RunArtifacts
from sbona.physics.residuals import (
    ResidualError,
    analyze_residuals,
    export_residual_cache,
    load_residual_cache,
    residual_identity,
    write_residual_analysis,
)
from sbona.physics.training import CenterTrainer


@pytest.fixture(scope="module")
def trained_center(physics_config, base_config, bundle, base_checkpoint, tmp_path_factory):
    root = tmp_path_factory.mktemp("residual_center")
    run = RunArtifacts(root / "center")
    trainer = CenterTrainer(
        physics_config, base_config, bundle, base_checkpoint, run, torch.device("cpu")
    )
    result = trainer.fit(max_epochs=1, patience_override=1, smoke_batches=1)
    assert result.best_checkpoint is not None
    return trainer, result.best_checkpoint


def test_residual_export_roundtrip_and_identity(
    physics_config, bundle, trained_center, tmp_path
) -> None:
    trainer, center_checkpoint = trained_center
    folder = tmp_path / "train"
    cache = export_residual_cache(
        trainer,
        cfg=physics_config,
        bundle=bundle,
        center_checkpoint=center_checkpoint,
        split="train",
        output_dir=folder,
        batch_limit=3,
    )
    assert cache.num_samples == 3 * physics_config.training.eval_batch_size
    assert cache.residual.shape[1:] == (bundle.horizon, bundle.num_nodes, 1)
    assert cache.valid.shape == cache.residual.shape
    np.testing.assert_array_equal(
        cache.arrays["residual_raw"],
        np.where(
            cache.valid,
            cache.arrays["target_raw"] - cache.arrays["center_raw"],
            0.0,
        ),
    )
    # Invalid targets never contribute a residual value.
    assert float(np.abs(cache.residual[~cache.valid]).max(initial=0.0)) == 0.0
    stored = json.loads((folder / "metadata.json").read_text())
    assert stored["identity"]["center_checkpoint_hash"] == cache.identity["center_checkpoint_hash"]

    reloaded = load_residual_cache(folder, expected_identity=cache.identity)
    np.testing.assert_array_equal(reloaded.arrays["origins"], cache.arrays["origins"])
    with pytest.raises(ResidualError, match="center_checkpoint_hash"):
        load_residual_cache(
            folder, expected_identity={"center_checkpoint_hash": "0" * 64}
        )

    expected = residual_identity(
        cfg=physics_config,
        bundle=bundle,
        center_checkpoint=center_checkpoint,
        split="train",
    )
    for key in (
        "dataset",
        "bundle_fingerprint",
        "flow_scaler_hash",
        "node_order_hash",
        "split_hash",
        "window_key",
        "graph_variant_hash",
        "center_config_hash",
        "center_checkpoint_hash",
    ):
        assert expected[key] == cache.identity[key]


def test_test_split_export_is_refused(physics_config, bundle, trained_center, tmp_path) -> None:
    trainer, center_checkpoint = trained_center
    with pytest.raises(ResidualError, match="train/val"):
        export_residual_cache(
            trainer,
            cfg=physics_config,
            bundle=bundle,
            center_checkpoint=center_checkpoint,
            split="test",
            output_dir=tmp_path / "test",
        )


def test_pca_analysis_reports_reconstruction(
    physics_config, bundle, trained_center, tmp_path
) -> None:
    trainer, center_checkpoint = trained_center
    train = export_residual_cache(
        trainer,
        cfg=physics_config,
        bundle=bundle,
        center_checkpoint=center_checkpoint,
        split="train",
        output_dir=tmp_path / "train",
        batch_limit=3,
    )
    val = export_residual_cache(
        trainer,
        cfg=physics_config,
        bundle=bundle,
        center_checkpoint=center_checkpoint,
        split="val",
        output_dir=tmp_path / "val",
        batch_limit=2,
    )
    document = analyze_residuals(
        train,
        val,
        dimensions=(2, 4),
        with_mean_options=(True, False),
        max_fit_samples=64,
    )
    assert len(document["rows"]) == 4
    dimensions = {row["dimension"] for row in document["rows"]}
    assert dimensions == {2, 4}
    for row in document["rows"]:
        assert row["val_reconstruction_mae"] is not None
        assert row["val_reconstruction_rmse"] is not None
        assert 0.0 <= row["explained_ratio"] <= 1.0 + 1e-6
    table = write_residual_analysis(tmp_path / "analysis", document)
    assert table.is_file()
    assert (tmp_path / "analysis" / "residual_analysis.json").is_file()


def test_pca_rejects_wrong_split_order(trained_center, physics_config, bundle, tmp_path) -> None:
    trainer, center_checkpoint = trained_center
    val_only = export_residual_cache(
        trainer,
        cfg=physics_config,
        bundle=bundle,
        center_checkpoint=center_checkpoint,
        split="val",
        output_dir=tmp_path / "val",
        batch_limit=1,
    )
    with pytest.raises(ResidualError, match="train"):
        analyze_residuals(val_only, val_only, dimensions=(2,), max_fit_samples=16)
