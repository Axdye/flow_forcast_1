"""Full retrieve/adapt/distribution/deploy boundary and exact moment checks."""

from __future__ import annotations

import inspect
from dataclasses import replace

import numpy as np
import pytest
import torch

from sbona.physics.base import train_base
from sbona.physics.data import PhysicsWindowDataset, collate_physics_samples
from sbona.physics.descriptors import history_descriptors, input_history_descriptors
from sbona.physics.dictionary import dynamics_dictionary
from sbona.physics.distribution import (
    energy_score,
    mixture_moments,
    probabilistic_metrics,
    synthesize_candidates,
)
from sbona.physics.dynamics import manual_dynamics
from sbona.physics.forecast import (
    TrafficForecaster,
    evaluate_forecast,
    load_forecaster,
    train_forecast,
)
from sbona.physics.memory import CoefficientMemory, build_memory
from sbona.physics.training import build_center_model, verify_base_checkpoint
from sbona.training.checkpoint import load_checkpoint


def test_memory_purges_self_overlap_and_unobserved_future():
    bank = CoefficientMemory(
        keys=np.zeros((4, 2), dtype=np.float32),
        coefficients=np.arange(4, dtype=np.float32)[:, None],
        origins=np.array([30, 42, 54, 66]),
        mean=np.zeros(2),
        scale=np.ones(2),
        identity={"history": 12, "horizon": 12},
    )
    context, indices, weights = bank.retrieve(np.zeros((2, 2)), np.array([54, 42]), 3)
    np.testing.assert_array_equal(indices[0], [0, -1, -1])
    assert np.all(indices[1] == -1)
    np.testing.assert_array_equal(weights[0], [1, 0, 0])
    assert np.isfinite(context).all()
    assert bank.retrieve(np.zeros((1, 2)), np.array([54]), 0)[1].shape == (1, 0)


@pytest.mark.parametrize("k", [1, 2, 8])
def test_exact_first_second_moments_and_gradient(k):
    generator = torch.Generator().manual_seed(5)
    center = torch.randn(2, 5, 3, 1, generator=generator)
    basis = torch.randn(2, 4, 5, 3, 1, generator=generator)
    coefficients = torch.randn(2, k, 4, generator=generator, requires_grad=True)
    weights = torch.randn(2, k, generator=generator).softmax(1)
    output = mixture_moments(center, basis, coefficients, weights)
    explicit = synthesize_candidates(center, basis, coefficients)
    mean = (weights[:, :, None, None, None] * explicit).sum(1)
    variance = (weights[:, :, None, None, None] * (explicit - mean[:, None]).square()).sum(1)
    torch.testing.assert_close(output["mean"], mean, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(output["variance"], variance, atol=2e-6, rtol=1e-5)
    if k == 1:
        assert torch.count_nonzero(output["variance"]) == 0
    output["mean"].sum().backward()
    assert torch.isfinite(coefficients.grad).all()


def test_energy_score_has_correct_known_value_and_finite_zero_gradient():
    samples = torch.tensor([[[[[0.0]]], [[[2.0]]]]], requires_grad=True)
    target = torch.ones(1, 1, 1, 1)
    weights = torch.tensor([[0.5, 0.5]])
    mask = torch.ones_like(target, dtype=torch.bool)
    score = energy_score(samples, weights, target, mask)
    torch.testing.assert_close(score, torch.tensor(0.5))
    score.backward()
    assert torch.isfinite(samples.grad).all()
    point = probabilistic_metrics(samples.detach(), weights, target, mask)
    assert point["crps"] == pytest.approx(0.5)
    zero = samples.detach().clone().requires_grad_(True)
    energy_score(zero, weights, target, torch.zeros_like(mask)).backward()
    assert torch.count_nonzero(zero.grad) == 0


def test_online_features_equal_cached_history_features(bundle):
    dataset = PhysicsWindowDataset(bundle, "val")
    inp = collate_physics_samples([dataset[0], dataset[1]]).physics_input
    np.testing.assert_allclose(
        input_history_descriptors(inp), history_descriptors(bundle, "val")[:2], atol=1e-6
    )
    assert "target" not in inspect.signature(TrafficForecaster.forward).parameters
    assert "future" not in inspect.signature(CoefficientMemory.retrieve).parameters


@pytest.fixture
def deployment_run(bundle, base_config, base_checkpoint, physics_config, residual_caches, tmp_path):
    dictionary = dynamics_dictionary(manual_dynamics(8))
    memory = build_memory(
        dictionary, bundle, residual_caches["train"], physics_config, device=torch.device("cpu")
    )
    center, _ = build_center_model(
        cfg=physics_config,
        base_cfg=base_config,
        bundle=bundle,
        base_checkpoint=base_checkpoint,
        device=torch.device("cpu"),
    )
    center.load_state_dict(
        load_checkpoint(residual_caches["checkpoint"], map_location="cpu")["state_dict"]
    )
    snapshot = {k: v.clone() for k, v in center.state_dict().items()}
    model, document = train_forecast(
        center,
        dictionary,
        memory,
        bundle,
        residual_caches["train"],
        residual_caches["val"],
        physics_config,
        base_config,
        tmp_path / "forecast",
        device=torch.device("cpu"),
        candidates=2,
        neighbors=2,
        hidden=8,
        epochs=1,
    )
    for k, v in center.state_dict().items():
        torch.testing.assert_close(v, snapshot[k], rtol=0, atol=0)
    return model, document, tmp_path / "forecast"


def test_full_model_reload_and_default_analytic_deployment(deployment_run, bundle, tiny_batch):
    model, doc, folder = deployment_run
    loaded, _ = load_forecaster(folder, bundle, torch.device("cpu"))
    inp = tiny_batch.physics_input
    args = (inp, bundle.legacy_graph, bundle.graph, bundle.flow_scaler)
    with torch.no_grad():
        output = model(*args)
        replay = loaded(*args)
        all_candidates = loaded(*args, candidates=True)
    assert "candidates" not in output
    torch.testing.assert_close(output["mean"], replay["mean"])
    torch.testing.assert_close(output["variance"], replay["variance"])
    explicit = (
        all_candidates["weights"][:, :, None, None, None] * all_candidates["candidates"]
    ).sum(1)
    torch.testing.assert_close(output["mean"], explicit, atol=2e-5, rtol=1e-5)
    assert doc["scientific"] is False
    assert all(not p.requires_grad for p in model.center.parameters())


def test_frozen_model_evaluation_and_predictions(deployment_run, bundle, physics_config, tmp_path):
    model, _, _ = deployment_run
    path = tmp_path / "predictions.npz"
    result = evaluate_forecast(
        model,
        bundle,
        "test",
        physics_config,
        device=torch.device("cpu"),
        batch_limit=1,
        predictions=path,
    )
    assert result["scientific"] is False
    assert np.isfinite(result["methods"]["mean"]["raw_mae_all"])
    assert np.isfinite(result["probabilistic"]["crps"])
    with np.load(path) as arrays:
        assert arrays["mean"].shape == arrays["variance"].shape
        assert np.all(arrays["variance"] >= 0)


def test_new_base_is_compatible_with_center_loader(bundle, base_config, physics_config, tmp_path):
    path = train_base(
        physics_config,
        base_config,
        bundle,
        tmp_path / "base",
        torch.device("cpu"),
        epochs=1,
        smoke_batches=1,
    )
    payload = load_checkpoint(path, map_location="cpu")
    verify_base_checkpoint(bundle, base_config, payload, path)
    assert payload["smoke_batches"] == 1


def test_wrong_memory_and_val_memory_are_rejected(bundle, residual_caches, physics_config):
    dictionary = dynamics_dictionary(manual_dynamics(4))
    with pytest.raises(ValueError, match="train"):
        build_memory(
            dictionary, bundle, residual_caches["val"], physics_config, device=torch.device("cpu")
        )
    forged = replace(
        residual_caches["train"],
        identity={**residual_caches["train"].identity, "window_key": "wrong"},
    )
    with pytest.raises(Exception, match="window_key"):
        build_memory(dictionary, bundle, forged, physics_config, device=torch.device("cpu"))


def test_forecast_checkpoint_resume(
    deployment_run, bundle, physics_config, base_config, residual_caches
):
    model, _, folder = deployment_run
    _, document = train_forecast(
        model.center,
        model.dictionary,
        model.memory,
        bundle,
        residual_caches["train"],
        residual_caches["val"],
        physics_config,
        base_config,
        folder,
        device=torch.device("cpu"),
        candidates=2,
        neighbors=2,
        hidden=8,
        epochs=2,
        resume=folder / "checkpoint_latest.pt",
    )
    assert len(document["history"]) == 2
    assert document["history"][-1]["epoch"] == 1


def test_probability_metrics_all_masked_are_undefined():
    target = torch.zeros((1, 2, 3, 1))
    scores = probabilistic_metrics(
        target[:, None], torch.ones(1, 1), target, torch.zeros_like(target, dtype=torch.bool)
    )
    assert all(value is None for value in scores.values())
