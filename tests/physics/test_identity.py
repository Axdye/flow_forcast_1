"""Identity hashes must agree with the legacy trainer where they overlap."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml

from sbona.physics.config import PhysicsConfig, PhysicsConfigError, center_kind_for
from sbona.physics.identity import scaler_hash, sha256_payload, split_hash, window_key
from sbona.training.trainer import make_hashes


def test_split_and_scaler_hashes_match_legacy_trainer(bundle, base_config) -> None:
    prepared = SimpleNamespace(
        scheme=SimpleNamespace(starts=bundle.starts),
        scaler=bundle.flow_scaler,
        data=bundle.flow,
        valid=bundle.flow_valid,
        graph=bundle.legacy_graph,
        num_nodes=bundle.num_nodes,
    )
    legacy = make_hashes(prepared, base_config, num_candidates=1)
    assert bundle.identity["split_hash"] == legacy["split_hash"]
    assert bundle.identity["flow_scaler_hash"] == legacy["scaler_hash"]
    assert bundle.identity["flow_scaler_hash"] == scaler_hash(bundle.flow_scaler)
    assert split_hash(bundle.starts) == legacy["split_hash"]


def test_window_key_is_explicit() -> None:
    assert window_key(12, 12, "target_only") == "L12_T12_target_only"
    assert window_key(12, 24, "strict") == "L12_T24_strict"


@pytest.mark.parametrize(
    ("channels", "kind"),
    [
        (("flow",), "flow_residual"),
        (("flow", "occupancy"), "flow_occ_residual"),
        (("flow", "speed"), "flow_speed_residual"),
        (("flow", "occupancy", "speed"), "qov_residual"),
    ],
)
def test_center_kind_names_are_unique(channels, kind) -> None:
    assert center_kind_for(channels) == kind


def test_config_roundtrip_and_strict_keys(physics_config: PhysicsConfig) -> None:
    text = physics_config.to_yaml()
    restored = PhysicsConfig.from_dict(yaml.safe_load(text))
    assert restored.to_dict() == physics_config.to_dict()
    assert restored.hash == physics_config.hash

    payload = physics_config.to_dict()
    payload["center"]["unknown_switch"] = 1
    with pytest.raises(PhysicsConfigError, match="unknown key"):
        PhysicsConfig.from_dict(payload)


@pytest.mark.parametrize(
    "channels",
    [
        ("occupancy", "flow"),
        ("flow", "flow"),
        ("flow", "pressure"),
    ],
)
def test_channels_must_be_canonical(physics_config: PhysicsConfig, channels) -> None:
    payload = physics_config.to_dict()
    payload["center"]["channels"] = list(channels)
    with pytest.raises(ValueError):
        PhysicsConfig.from_dict(payload)


def test_center_identity_changes_with_channels_and_seed(physics_config: PhysicsConfig) -> None:
    base = physics_config.center_identity_hash(170)
    flow_payload = physics_config.to_dict()
    flow_payload["center"]["channels"] = ["flow"]
    flow = PhysicsConfig.from_dict(flow_payload).center_identity_hash(170)
    seed_payload = physics_config.to_dict()
    seed_payload["seed"] = physics_config.seed + 1
    seeded = PhysicsConfig.from_dict(seed_payload).center_identity_hash(170)
    assert len({base, flow, seeded}) == 3
    assert sha256_payload({"a": 1}) == sha256_payload({"a": 1})
