"""Base-checkpoint verification and a one-epoch center training smoke test."""

from __future__ import annotations

import json

import pytest
import torch

from sbona.evaluation.artifacts import RunArtifacts
from sbona.physics.config import PhysicsConfig
from sbona.physics.evaluation import PHYSICS_METRICS_SCHEMA
from sbona.physics.training import (
    CenterTrainer,
    PhysicsTrainError,
    build_center_model,
    center_hashes,
    center_run_dir,
    create_run_manifest,
    finish_center_run,
    resolve_base_checkpoint,
    verify_base_checkpoint,
)
from sbona.training.checkpoint import load_checkpoint, save_checkpoint


def _load_payload(path):
    return load_checkpoint(path, map_location="cpu")


def test_base_checkpoint_identity_accepts_matching_stage_a(
    bundle, base_config, base_checkpoint
) -> None:
    payload = _load_payload(base_checkpoint)
    assert payload["stage"] == "A"
    verify_base_checkpoint(bundle, base_config, payload, base_checkpoint)
    hashes = center_hashes(
        cfg=PhysicsConfig.from_dict(
            {
                "bundle": {
                    "dataset": bundle.dataset,
                    "history": bundle.history,
                    "horizon": bundle.horizon,
                },
                "base": {"config_file": "unused"},
            }
        ),
        bundle=bundle,
        base_cfg=base_config,
        base_checkpoint=base_checkpoint,
    )
    for key in (
        "center_config_hash",
        "bundle_fingerprint",
        "flow_scaler_hash",
        "graph_variant_hash",
        "backbone_identity_hash",
        "base_checkpoint_hash",
    ):
        assert key in hashes


def test_wrong_base_data_hash_is_rejected(
    bundle, base_config, base_checkpoint, tmp_path
) -> None:
    payload = _load_payload(base_checkpoint)
    payload = {**payload, "hashes": {**payload["hashes"], "data_hash": "0" * 64}}
    bogus = tmp_path / "checkpoint_best.pt"
    save_checkpoint(bogus, payload)
    with pytest.raises(PhysicsTrainError, match="data_hash"):
        verify_base_checkpoint(bundle, base_config, _load_payload(bogus), bogus)
    with pytest.raises(PhysicsTrainError, match="data_hash"):
        build_center_model(
            cfg=PhysicsConfig.from_dict(
                {
                    "bundle": {
                        "dataset": bundle.dataset,
                        "history": bundle.history,
                        "horizon": bundle.horizon,
                    },
                    "base": {"config_file": "unused"},
                }
            ),
            base_cfg=base_config,
            bundle=bundle,
            base_checkpoint=bogus,
            device=torch.device("cpu"),
        )


def test_missing_base_checkpoint_is_explicit(physics_config, tmp_path) -> None:
    with pytest.raises(PhysicsTrainError, match="no base checkpoint"):
        resolve_base_checkpoint(physics_config, tmp_path)
    with pytest.raises(PhysicsTrainError, match="not found"):
        resolve_base_checkpoint(physics_config, tmp_path, explicit=tmp_path / "absent.pt")


@pytest.mark.slow
def test_one_epoch_center_training_publishes_run(
    physics_config, base_config, bundle, base_checkpoint, tmp_path
) -> None:
    payload = physics_config.to_dict()
    payload["training"]["max_epochs"] = 1
    payload["training"]["patience"] = 1
    payload["training"]["batch_size"] = 32
    payload["training"]["eval_batch_size"] = 64
    cfg = PhysicsConfig.from_dict(payload)
    output_root = tmp_path / "outputs"
    run_dir = center_run_dir(output_root, cfg, "smoke")
    run = RunArtifacts(run_dir)
    trainer = CenterTrainer(
        cfg, base_config, bundle, base_checkpoint, run, torch.device("cpu")
    )
    manifest = create_run_manifest(
        cfg=cfg,
        base_cfg=base_config,
        base_config_path=tmp_path / "base_config.json",
        base_checkpoint=base_checkpoint,
        bundle=bundle,
        run=run,
        hashes=trainer.hashes,
    )
    result = trainer.fit(max_epochs=1, patience_override=1)
    assert result.best_checkpoint is not None
    assert result.best_checkpoint.is_file()
    document = finish_center_run(
        cfg=cfg,
        bundle=bundle,
        run=run,
        output_root=output_root,
        manifest=manifest,
        trainer=trainer,
        best_checkpoint=result.best_checkpoint,
        base_checkpoint=base_checkpoint,
        best_metric=result.best_metric,
        epochs_run=result.epochs_run,
    )
    assert document["schema_version"] == PHYSICS_METRICS_SCHEMA
    assert document["methods"]["center"]["raw_mae_all"] is not None
    stored = json.loads((run_dir / "metrics.json").read_text())
    assert stored["selection"]["split"] == "val"
    assert (output_root / "experiments_physics.csv").is_file()
    assert not (run_dir / "failure.json").exists()
    # The center is selected on deployed raw MAE, not on an oracle reconstruction.
    assert stored["methods"]["center"]["raw_mae_all"] == pytest.approx(
        stored["selection"]["best"]
    )
    assert stored["evaluation_scope"] == "full_split"
    assert stored["scientific"] is True
    assert manifest["evaluation_scope"] == "full_split"


@pytest.mark.slow
def test_smoke_batches_are_marked_and_skip_the_experiment_table(
    physics_config, base_config, bundle, base_checkpoint, tmp_path
) -> None:
    payload = physics_config.to_dict()
    payload["training"]["max_epochs"] = 1
    payload["training"]["patience"] = 1
    payload["training"]["batch_size"] = 32
    payload["training"]["eval_batch_size"] = 64
    cfg = PhysicsConfig.from_dict(payload)
    output_root = tmp_path / "outputs"
    run_dir = center_run_dir(output_root, cfg, "smoke-limited")
    run = RunArtifacts(run_dir)
    trainer = CenterTrainer(
        cfg, base_config, bundle, base_checkpoint, run, torch.device("cpu")
    )
    manifest = create_run_manifest(
        cfg=cfg,
        base_cfg=base_config,
        base_config_path=tmp_path / "base_config.json",
        base_checkpoint=base_checkpoint,
        bundle=bundle,
        run=run,
        hashes=trainer.hashes,
        smoke_batches=2,
    )
    assert manifest["evaluation_scope"] == "limited_smoke"
    assert manifest["smoke_batches"] == 2
    result = trainer.fit(max_epochs=1, patience_override=1, smoke_batches=2)
    assert result.best_checkpoint is not None
    assert result.best_metric is not None
    document = finish_center_run(
        cfg=cfg,
        bundle=bundle,
        run=run,
        output_root=output_root,
        manifest=manifest,
        trainer=trainer,
        best_checkpoint=result.best_checkpoint,
        base_checkpoint=base_checkpoint,
        best_metric=result.best_metric,
        epochs_run=result.epochs_run,
        smoke_batches=2,
    )
    assert document["evaluation_scope"] == "limited_smoke"
    assert document["smoke_batches"] == 2
    assert document["scientific"] is False
    assert document["counts"]["samples"] <= 2 * 64
    stored = json.loads((run_dir / "metrics.json").read_text())
    assert stored["scientific"] is False
    final_manifest = json.loads((run_dir / "manifest.json").read_text())
    assert final_manifest["evaluation_scope"] == "limited_smoke"
    assert final_manifest["scientific"] is False
    assert final_manifest["experiment_table"] is None
    # Partial validation must never reach the shared experiment table.
    assert not (output_root / "experiments_physics.csv").exists()


def test_smoke_batches_must_be_positive(
    physics_config, base_config, bundle, base_checkpoint, tmp_path
) -> None:
    run = RunArtifacts(tmp_path / "run")
    trainer = CenterTrainer(
        physics_config, base_config, bundle, base_checkpoint, run, torch.device("cpu")
    )
    with pytest.raises(PhysicsTrainError, match="smoke_batches"):
        trainer.fit(max_epochs=1, smoke_batches=0)
