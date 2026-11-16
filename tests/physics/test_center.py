"""Center architecture: zero initialization, frozen backbone and parameter parity."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from sbona.backbones import build_backbone
from sbona.physics.center import PhysicsCenter, PhysicsCenterError
from sbona.physics.config import PhysicsConfig, load_physics_config
from sbona.physics.training import build_center_model

REPO_ROOT = Path(__file__).resolve().parents[2]


def _center(
    cfg: PhysicsConfig,
    bundle,
    base_config,
    base_checkpoint,
    channels,
) -> PhysicsCenter:
    payload = cfg.to_dict()
    payload["center"]["channels"] = list(channels)
    variant = PhysicsConfig.from_dict(payload)
    center, _ = build_center_model(
        cfg=variant,
        base_cfg=base_config,
        bundle=bundle,
        base_checkpoint=base_checkpoint,
        device=torch.device("cpu"),
    )
    return center


def test_zero_init_makes_center_identical_to_base(
    physics_config, bundle, base_config, base_checkpoint, tiny_batch
) -> None:
    center = _center(
        physics_config,
        bundle,
        base_config,
        base_checkpoint,
        ("flow", "occupancy", "speed"),
    )
    center.eval()
    with torch.no_grad():
        output = center(
            tiny_batch.physics_input,
            bundle.legacy_graph,
            bundle.graph,
            bundle.flow_scaler,
        )
    assert torch.equal(output.delta_z, torch.zeros_like(output.delta_z))
    assert torch.equal(output.center_pred_z, output.base_pred_z)
    assert torch.equal(output.center_pred_raw, output.base_pred_raw)
    expected_raw = bundle.flow_scaler.inverse(output.center_pred_z)
    assert torch.equal(output.center_pred_raw, expected_raw)


def test_backbone_stays_frozen_and_in_eval(
    physics_config, bundle, base_config, base_checkpoint
) -> None:
    center = _center(
        physics_config, bundle, base_config, base_checkpoint, ("flow", "occupancy", "speed")
    )
    center.train()
    assert not center.backbone.model.training
    assert all(not parameter.requires_grad for parameter in center.backbone.parameters())
    assert any(parameter.requires_grad for parameter in center.projector.parameters())
    assert any(parameter.requires_grad for parameter in center.qov_encoder.parameters())
    report = center.trainable_parameter_report()
    assert report["frozen_backbone_parameters"] > 0
    assert report["trainable_parameters"] > 0


def test_qov_variant_differs_from_flow_only_in_the_encoder(
    physics_config, bundle, base_config, base_checkpoint
) -> None:
    flow = _center(physics_config, bundle, base_config, base_checkpoint, ("flow",))
    qov = _center(
        physics_config, bundle, base_config, base_checkpoint, ("flow", "occupancy", "speed")
    )
    flow_params = sum(parameter.numel() for parameter in flow.parameters())
    qov_params = sum(parameter.numel() for parameter in qov.parameters())
    expected = 2 * physics_config.center.temporal_dim * physics_config.center.temporal_kernel
    assert qov_params - flow_params == expected
    assert flow.kind == "flow_residual"
    assert qov.kind == "qov_residual"

    flow_state = {
        name: value
        for name, value in flow.state_dict().items()
        if not name.startswith("qov_encoder.conv.")
    }
    qov_state = {
        name: value
        for name, value in qov.state_dict().items()
        if not name.startswith("qov_encoder.conv.")
    }
    assert set(flow_state) == set(qov_state)
    for name, value in flow_state.items():
        assert value.shape == qov_state[name].shape


def test_zero_init_can_be_disabled(
    physics_config, bundle, base_config, base_checkpoint, tiny_batch
) -> None:
    payload = physics_config.to_dict()
    payload["center"]["zero_init"] = False
    random_cfg = PhysicsConfig.from_dict(payload)
    center, _ = build_center_model(
        cfg=random_cfg,
        base_cfg=base_config,
        bundle=bundle,
        base_checkpoint=base_checkpoint,
        device=torch.device("cpu"),
    )
    center.eval()
    with torch.no_grad():
        output = center(
            tiny_batch.physics_input,
            bundle.legacy_graph,
            bundle.graph,
            bundle.flow_scaler,
        )
    assert not torch.equal(output.delta_z, torch.zeros_like(output.delta_z))


def test_invalid_channel_contract_is_rejected(bundle, base_config, physics_config) -> None:
    backbone = build_backbone(
        base_config.backbone,
        num_nodes=bundle.num_nodes,
        in_steps=bundle.history,
        out_steps=bundle.horizon,
        steps_per_day=bundle.steps_per_day,
    )
    with pytest.raises(PhysicsCenterError):
        PhysicsCenter(
            backbone,
            channels=("occupancy",),
            in_steps=bundle.history,
            out_steps=bundle.horizon,
            num_nodes=bundle.num_nodes,
        )
    with pytest.raises(PhysicsCenterError):
        PhysicsCenter(
            backbone,
            channels=("flow", "flow"),
            in_steps=bundle.history,
            out_steps=bundle.horizon,
            num_nodes=bundle.num_nodes,
        )


def test_shipped_configs_are_a_single_architecture_switch() -> None:
    qov = load_physics_config(REPO_ROOT / "configs" / "physics" / "pems08_center_qov.yaml")
    flow = load_physics_config(REPO_ROOT / "configs" / "physics" / "pems08_center_flow.yaml")
    assert qov.bundle == flow.bundle
    assert qov.base == flow.base
    assert qov.training == flow.training
    assert qov.center.channels == ("flow", "occupancy", "speed")
    assert flow.center.channels == ("flow",)
    assert 2 * qov.center.temporal_dim * qov.center.temporal_kernel == 192
    assert qov.center == replace(flow.center, channels=qov.center.channels)
