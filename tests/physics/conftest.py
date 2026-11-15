"""Shared synthetic bundle and Stage-A checkpoint fixtures.

The bundle is built with the *delivered* ``rebuild_pems_data.build_bundle`` so
the tests exercise the same manifest, window and graph contracts as a real
PEMS08 bundle.  The frozen "base" checkpoint is a freshly initialized STAEformer
saved with the exact hashes ``verify_base_checkpoint`` recomputes; it is not a
trained model and is never used for a scientific claim.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from sbona.backbones import build_backbone
from sbona.config import Config, load_config
from sbona.data.manifest import sha256_array
from sbona.physics.config import PhysicsConfig
from sbona.physics.data import PhysicsBundle, load_bundle
from sbona.training.checkpoint import save_checkpoint
from sbona.training.trainer import backbone_identity_hash

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_SCRIPTS = REPO_ROOT / "scripts" / "physics_data_v1"
DATASET = "PEMS08"
NUM_STEPS = 600
NUM_NODES = 4
HISTORY = 12
HORIZON = 12
STEPS_PER_DAY = 288
SEED = 11


def _import_builder():
    sys.path.insert(0, str(DATA_SCRIPTS))
    importlib.invalidate_caches()
    return importlib.import_module("rebuild_pems_data")


def _write_source(root: Path):
    _import_builder()  # puts the delivered scripts on sys.path for pems_physics
    from pems_physics import SOURCE_COMMIT, file_hash

    folder = root / "raw" / f"{DATASET}_ASTGCN"
    folder.mkdir(parents=True)
    t = np.arange(NUM_STEPS)[:, None]
    n = np.arange(NUM_NODES)[None, :]
    raw = np.stack(
        np.broadcast_arrays(
            100.0 + 30.0 * np.sin(t / 20.0 + n) + n,
            0.1 + 0.03 * np.sin(t / 23.0 + n),
            50.0 + 10.0 * np.cos(t / 25.0 + n),
        ),
        axis=-1,
    ).astype(np.float32)
    # q=o=0 is a valid flow target but an unreliable physical observation.
    raw[0, 0, :2] = 0.0
    np.savez_compressed(folder / f"{DATASET}.npz", data=raw)
    (folder / f"{DATASET}.csv").write_text("from,to,cost\n0,1,2\n0,1,2\n1,2,3\n", encoding="utf-8")
    files = []
    for name in (f"{DATASET}.npz", f"{DATASET}.csv"):
        path = folder / name
        files.append(
            {
                "name": name,
                "size_bytes": path.stat().st_size,
                "sha256": file_hash(path),
                "url": f"https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/{SOURCE_COMMIT}/data/{DATASET}/{name}",
            }
        )
    spec = {"dataset": DATASET, "shape": list(raw.shape), "files": files}
    return folder, spec, raw


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("physics_data")
    raw_folder, spec, raw = _write_source(root)
    builder = _import_builder()
    folder = builder.build_bundle(
        raw_folder,
        root,
        spec,
        history=HISTORY,
        horizons=(HORIZON,),
        policy="target_only",
    )
    return {"root": root, "folder": Path(folder), "raw": raw}


@pytest.fixture(scope="session")
def physics_config(synthetic_dataset) -> PhysicsConfig:
    root = synthetic_dataset["root"]
    return PhysicsConfig.from_dict(
        {
            "schema_version": 1,
            "protocol_id": "qov_center_test",
            "seed": SEED,
            "bundle": {
                "dataset": DATASET,
                "history": HISTORY,
                "horizon": HORIZON,
                "steps_per_day": STEPS_PER_DAY,
                "window_policy": "from_bundle",
                "verify_files": True,
            },
            "base": {
                "config_file": f"{DATASET}/configs/staeformer_L{HISTORY}_T{HORIZON}_s{SEED}.json",
            },
            "center": {
                "channels": ["flow", "occupancy", "speed"],
                "hidden_dim": 16,
                "temporal_dim": 8,
                "temporal_kernel": 3,
                "head_hidden_dim": 32,
            },
            "training": {
                "batch_size": 16,
                "eval_batch_size": 32,
                "max_epochs": 2,
                "patience": 1,
                "num_workers": 0,
            },
            "evaluation": {"horizons": [3, 6, 12]},
            "paths": {"data_root": str(root), "output_root": str(root / "outputs")},
        }
    )


@pytest.fixture(scope="session")
def bundle(physics_config: PhysicsConfig, synthetic_dataset) -> PhysicsBundle:
    return load_bundle(
        synthetic_dataset["root"],
        DATASET,
        history=HISTORY,
        horizon=HORIZON,
        steps_per_day=STEPS_PER_DAY,
        window_policy="from_bundle",
        verify_files=True,
    )


@pytest.fixture(scope="session")
def base_config(synthetic_dataset, physics_config: PhysicsConfig) -> Config:
    path = synthetic_dataset["root"] / physics_config.base.config_file
    return load_config(path)


@pytest.fixture(scope="session")
def base_checkpoint(
    synthetic_dataset,
    physics_config: PhysicsConfig,
    bundle: PhysicsBundle,
    base_config: Config,
) -> Path:
    """A Stage-A checkpoint that matches this bundle identity exactly."""
    path = synthetic_dataset["root"] / "outputs" / "base" / "checkpoint_best.pt"
    backbone = build_backbone(
        base_config.backbone,
        num_nodes=bundle.num_nodes,
        in_steps=HISTORY,
        out_steps=HORIZON,
        steps_per_day=STEPS_PER_DAY,
    )
    payload = {
        "stage": "A",
        "model_kind": "backbone",
        "state_dict": backbone.state_dict(),
        "optimizer": {},
        "scheduler": None,
        "amp": None,
        "epoch": 0,
        "global_step": 0,
        "best_metric": None,
        "resolved_config": base_config.to_dict(),
        "hashes": {
            "backbone_identity_hash": backbone_identity_hash(base_config),
            "data_hash": sha256_array(bundle.flow),
            "valid_hash": sha256_array(bundle.flow_valid.astype(np.uint8)),
            "graph_hash": bundle.legacy_graph.graph_hash,
            "split_hash": bundle.identity["split_hash"],
            "scaler_hash": bundle.identity["flow_scaler_hash"],
            "num_nodes": int(bundle.num_nodes),
        },
    }
    save_checkpoint(path, payload)
    return path


@pytest.fixture(scope="session")
def tiny_batch(bundle: PhysicsBundle):
    from sbona.physics.data import make_physics_loader

    loader = make_physics_loader(bundle, "val", batch_size=2, shuffle=False, seed=SEED)
    return next(iter(loader))


@pytest.fixture(scope="session")
def residual_caches(
    physics_config: PhysicsConfig,
    base_config: Config,
    bundle: PhysicsBundle,
    base_checkpoint: Path,
    tmp_path_factory: pytest.TempPathFactory,
):
    """Train a one-epoch center once, then export bounded train/val caches."""
    import torch

    from sbona.evaluation.artifacts import RunArtifacts
    from sbona.physics.residuals import export_residual_cache
    from sbona.physics.training import CenterTrainer

    root = tmp_path_factory.mktemp("physics_residuals")
    run = RunArtifacts(root / "center")
    trainer = CenterTrainer(
        physics_config, base_config, bundle, base_checkpoint, run, torch.device("cpu")
    )
    result = trainer.fit(max_epochs=1, patience_override=1, smoke_batches=1)
    assert result.best_checkpoint is not None
    train = export_residual_cache(
        trainer,
        cfg=physics_config,
        bundle=bundle,
        center_checkpoint=result.best_checkpoint,
        split="train",
        output_dir=root / "train",
        batch_limit=6,
    )
    val = export_residual_cache(
        trainer,
        cfg=physics_config,
        bundle=bundle,
        center_checkpoint=result.best_checkpoint,
        split="val",
        output_dir=root / "val",
        batch_limit=4,
    )
    return {
        "train": train,
        "val": val,
        "folder": root,
        "checkpoint": result.best_checkpoint,
    }
