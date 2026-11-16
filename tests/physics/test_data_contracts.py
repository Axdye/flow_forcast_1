"""Bundle verification, split semantics and the physics tensor contracts."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
import torch

from sbona.physics.data import (
    PhysicsBundleError,
    PhysicsWindowDataset,
    collate_physics_samples,
    expected_starts,
    load_bundle,
    make_physics_loader,
    move_physics_sample,
)


def test_bundle_shape_and_window_counts(bundle, synthetic_dataset) -> None:
    assert bundle.num_steps == synthetic_dataset["raw"].shape[0]
    assert bundle.num_nodes == synthetic_dataset["raw"].shape[1]
    assert bundle.train_end == int(np.floor(0.6 * bundle.num_steps))
    assert bundle.val_end == int(np.floor(0.8 * bundle.num_steps))
    counts = bundle.manifest["window_counts"][str(bundle.horizon)]
    for split in ("train", "val", "test"):
        assert bundle.starts[split].size == counts[split]
        assert np.array_equal(
            bundle.starts[split],
            expected_starts(bundle.num_steps, bundle.history, bundle.horizon, bundle.window_policy)[
                split
            ],
        )


def test_dataset_item_contracts(bundle) -> None:
    dataset = PhysicsWindowDataset(bundle, "train")
    sample = dataset[0]
    physics = sample.physics_input
    origin = int(dataset.starts[0])

    assert physics.batch_size == 1
    assert physics.input_steps == bundle.history
    assert physics.num_nodes == bundle.num_nodes
    assert physics.base_input.history.shape == (1, bundle.history, bundle.num_nodes, 1)
    assert physics.traffic_raw.shape == (1, bundle.history, bundle.num_nodes, 3)
    assert physics.traffic_z.shape == physics.traffic_raw.shape
    assert physics.feature_valid.dtype is torch.bool
    assert physics.physical_reliability.dtype is torch.bool
    assert physics.relative_phase.shape == (1, bundle.history)
    assert sample.target.values_raw.shape == (1, bundle.horizon, bundle.num_nodes, 1)
    assert sample.target.valid.dtype is torch.bool
    assert int(physics.origins[0]) == origin
    assert int(sample.target.sample_ids[0]) == origin

    history = slice(origin - bundle.history, origin)
    np.testing.assert_allclose(
        physics.base_input.history[0, ..., 0].numpy(),
        bundle.base_history_z[history],
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        physics.traffic_z[0].numpy(), bundle.traffic_z[history], rtol=0, atol=0
    )
    np.testing.assert_array_equal(
        physics.traffic_raw[0].numpy(), bundle.raw[history].astype(np.float32)
    )
    # The q=o=0 step is a valid flow observation but an unreliable physical one.
    assert bool(physics.feature_valid[0, 0, 0].all())
    assert not bool(physics.physical_reliability[0, 0, 0])
    assert bool(physics.base_input.day_of_week.eq(0).all())
    tod = physics.base_input.time_of_day
    assert float(tod.min()) >= 0.0 and float(tod.max()) < 1.0


def test_target_mask_controls_invalid_values(bundle) -> None:
    dataset = PhysicsWindowDataset(bundle, "test")
    for index in (0, len(dataset) // 2, len(dataset) - 1):
        sample = dataset[index]
        values = sample.target.values_raw
        valid = sample.target.valid
        assert torch.isfinite(values).all()
        assert bool(values[~valid].eq(0).all())
        origin = int(sample.physics_input.origins[0])
        raw_flow = bundle.flow[origin : origin + bundle.horizon]
        np.testing.assert_allclose(
            values[0, ..., 0].numpy(), np.where(valid[0, ..., 0].numpy(), raw_flow, 0.0)
        )


def test_collate_and_device_move_preserve_contracts(bundle, tiny_batch) -> None:
    dataset = PhysicsWindowDataset(bundle, "val")
    batch = collate_physics_samples([dataset[0], dataset[1]])
    assert batch.physics_input.batch_size == 2
    assert batch.target.values_raw.shape[0] == 2
    moved = move_physics_sample(tiny_batch, torch.device("cpu"))
    assert moved.physics_input.traffic_raw.shape == tiny_batch.physics_input.traffic_raw.shape
    assert moved.target.values_raw.shape == tiny_batch.target.values_raw.shape

    loader = make_physics_loader(bundle, "val", batch_size=4, shuffle=False, seed=11)
    first = next(iter(loader))
    assert first.physics_input.batch_size == 4


def test_wrong_horizon_is_rejected(bundle, synthetic_dataset) -> None:
    with pytest.raises(PhysicsBundleError, match="no T="):
        load_bundle(
            synthetic_dataset["root"],
            bundle.dataset,
            history=bundle.history,
            horizon=bundle.horizon + 1,
            verify_files=False,
        )


def test_tampered_bundle_is_rejected(bundle, synthetic_dataset, tmp_path) -> None:
    copied = tmp_path / bundle.dataset
    shutil.copytree(synthetic_dataset["folder"], copied)
    target = copied / "physics" / "traffic_z.npy"
    array = np.load(target)
    array[0, 0, 0] = np.float32(array[0, 0, 0] + 1.0)
    np.save(target, array)
    with pytest.raises(PhysicsBundleError, match="SHA256 mismatch"):
        load_bundle(
            tmp_path,
            bundle.dataset,
            history=bundle.history,
            horizon=bundle.horizon,
            verify_files=True,
        )
