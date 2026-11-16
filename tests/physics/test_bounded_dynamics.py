"""Physics parameters must change shape, remain bounded and survive deployment."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from sbona.physics.coefficients import train_coefficients
from sbona.physics.data import PhysicsWindowDataset, collate_physics_samples
from sbona.physics.dictionary import (
    Dictionary,
    DictionaryError,
    dynamics_dictionary,
    hybrid_dictionary,
    random_dictionary,
)
from sbona.physics.dictionary_training import (
    cluster_dynamics_dictionary,
    fit_conditional_dictionary,
)
from sbona.physics.dynamics import (
    BoundedDynamics,
    DynamicsAtom,
    DynamicsConfig,
    dynamics_basis,
    manual_dynamics,
)
from sbona.physics.initialization import ClusteringConfig, cluster_residuals
from sbona.physics.operators import _recent_slope
from sbona.physics.projection import masked_ridge


@pytest.mark.parametrize("count", [8, 16, 32, 64])
def test_dimension_scan_and_history_conditioning(tiny_batch, bundle, count):
    inp = tiny_batch.physics_input
    dictionary = dynamics_dictionary(manual_dynamics(count))
    basis = dictionary.basis_for(inp, bundle.graph, out_steps=12)
    assert basis.shape == (2, count, 12, bundle.num_nodes, 1)
    assert len(set(dictionary.names)) == count
    assert torch.isfinite(basis).all()
    changed = replace(inp, traffic_raw=inp.traffic_raw * 1.1)
    assert not torch.allclose(basis, dictionary.basis_for(changed, bundle.graph, out_steps=12))


def test_rate_and_delay_gradients_and_inactive_atoms(tiny_batch, bundle):
    config = manual_dynamics(4)
    bank = BoundedDynamics(config)
    # An unsupported empirical FD and a zero pressure column must not create
    # NaNs in the gradient through the normalised ridge solve.
    graph = replace(bundle.graph, fd_supported=torch.zeros_like(bundle.graph.fd_supported))
    basis = bank(tiny_batch.physics_input, graph, out_steps=12)
    residual = torch.randn((2, 12, bundle.num_nodes, 1), generator=torch.Generator().manual_seed(4))
    solution = masked_ridge(
        basis, residual, torch.ones_like(residual, dtype=torch.bool), ridge=1e-3
    )
    solution.reconstruction.square().mean().backward()
    assert torch.isfinite(bank.raw.grad).all()
    assert bank.raw.grad[0, 0].abs() > 0  # trend rate
    assert bank.raw.grad[1, 1].abs() > 0  # hop delay
    assert torch.count_nonzero(basis[:, 3]) == 0
    values = bank.values()
    assert bool(((values[:, 0] >= 0.01) & (values[:, 0] <= 1)).all())
    assert bool(((values[:, 1] >= 0.25) & (values[:, 1] <= 3)).all())


def test_missing_step_slope_is_unbiased():
    values = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0]).view(1, 5, 1)
    valid = torch.tensor([True, True, False, False, True]).view(1, 5, 1)
    torch.testing.assert_close(_recent_slope(values, valid, 5), torch.tensor([[2.0]]))


def test_signed_combinations_remain_linear(tiny_batch, bundle):
    basis = dynamics_dictionary(manual_dynamics(8)).basis_for(
        tiny_batch.physics_input, bundle.graph, out_steps=12
    )
    generator = torch.Generator().manual_seed(3)
    coefficients = torch.randn((2, 8), generator=generator)
    target = torch.einsum("bm,bmtnc->btnc", coefficients, basis)
    result = masked_ridge(basis, target, torch.ones_like(target, dtype=torch.bool), ridge=1e-8)
    torch.testing.assert_close(result.reconstruction, target, atol=2e-3, rtol=1e-3)


def test_variable_projection_recovers_known_decay(bundle, residual_caches):
    cache = residual_caches["train"]
    dataset = PhysicsWindowDataset(bundle, "train")
    rows = np.arange(12)
    inp = collate_physics_samples([dataset[int(i)] for i in rows]).physics_input
    true_config = DynamicsConfig((DynamicsAtom("trend_00", "trend", rate=0.6),))
    truth = dynamics_basis(inp, bundle.graph, true_config, out_steps=12)[:, 0]
    amplitudes = torch.linspace(-1.5, 2, len(rows)).view(-1, 1, 1, 1)
    arrays = {k: v.copy() for k, v in cache.arrays.items()}
    arrays["residual_raw"][rows] = (truth * amplitudes).numpy()
    arrays["valid"][rows] = True
    supervised = replace(cache, arrays=arrays)
    initial = dynamics_dictionary(DynamicsConfig((DynamicsAtom("trend_00", "trend", rate=0.05),)))
    trained = fit_conditional_dictionary(
        initial,
        bundle,
        supervised,
        epochs=80,
        learning_rate=0.1,
        ridge=1e-5,
        batch_size=12,
        sample_indices=rows,
    )
    assert abs(trained.dynamics.atoms[0].rate - 0.6) < 0.08
    history = trained.metadata["fit"]["history"]
    assert history[-1]["mse"] < history[0]["mse"] * 0.05
    assert initial.dynamics.atoms[0].rate == 0.05
    assert trained.metadata["fit"]["samples"] == len(rows)


def test_cluster_fitting_is_not_static_templates(bundle, residual_caches):
    cache = residual_caches["train"]
    init = cluster_residuals(cache, config=ClusteringConfig(clusters=2))
    dictionary = cluster_dynamics_dictionary(
        init,
        bundle,
        cache,
        atoms=8,
        epochs=1,
        max_samples_per_cluster=8,
        batch_size=4,
    )
    assert dictionary.count == 8
    assert dictionary.templates is None
    report = dictionary.metadata["operator_initialization"]
    assert report["cluster_count"] == 2
    assert report["atom_count"] == 8
    assert len(report["cluster_fits"]) == 2
    for cluster in report["cluster_fits"]:
        assert cluster["fit"]["method"] == "differentiable_masked_ridge"
        assert cluster["fit"]["samples"] <= 8
    with pytest.raises(ValueError, match="train"):
        cluster_dynamics_dictionary(init, bundle, residual_caches["val"], atoms=8)


def test_hybrid_training_preserves_physics(bundle, residual_caches, tiny_batch, tmp_path):
    physics = dynamics_dictionary(manual_dynamics(4))
    static = random_dictionary(out_steps=12, num_nodes=bundle.num_nodes, count=2)
    dictionary = hybrid_dictionary(physics, static)
    trained = fit_conditional_dictionary(
        dictionary,
        bundle,
        residual_caches["train"],
        epochs=1,
        sample_indices=np.arange(4),
    )
    assert trained.kind == "hybrid" and trained.count == 6
    loaded = Dictionary.load(trained.save(tmp_path / "dictionary"))
    for d in (trained, loaded):
        assert d.dynamics is not None and d.static_count == 2
    before = trained.basis_for(tiny_batch.physics_input, bundle.graph, out_steps=12)
    after = loaded.basis_for(tiny_batch.physics_input, bundle.graph, out_steps=12)
    torch.testing.assert_close(before, after)
    with pytest.raises(ValueError, match="train"):
        fit_conditional_dictionary(dictionary, bundle, residual_caches["val"], epochs=1)


def test_modified_physics_parameter_is_rejected(tmp_path):
    dictionary = dynamics_dictionary(manual_dynamics(8))
    folder = dictionary.save(tmp_path / "dictionary")
    path = folder / "dictionary.json"
    data = json.loads(path.read_text())
    data["definition"]["dynamics"]["atoms"][0]["rate"] = 0.9
    path.write_text(json.dumps(data))
    with pytest.raises(DictionaryError, match="identity"):
        Dictionary.load(folder)


def test_smoke_status_survives_downstream_full_cache_pass(bundle, physics_config, residual_caches):
    # The caches were bounded upstream. Omitting batch_limit here cannot turn
    # the same cache into a scientific full-split result.
    dictionary = dynamics_dictionary(manual_dynamics(4))
    result = train_coefficients(
        dictionary,
        bundle,
        residual_caches["train"],
        residual_caches["val"],
        physics_config,
        kind="mean",
        device=torch.device("cpu"),
    )
    assert result["document"]["scientific"] is False
    assert result["document"]["evaluation_scope"] == "limited_smoke"


def test_same_shape_wrong_bundle_is_rejected(bundle, residual_caches):
    cache = residual_caches["train"]
    forged = replace(cache, identity={**cache.identity, "bundle_fingerprint": "wrong"})
    with pytest.raises(Exception, match="bundle_fingerprint"):
        fit_conditional_dictionary(
            dynamics_dictionary(manual_dynamics(4)), bundle, forged, epochs=1
        )


def test_regional_physics_and_learned_support_are_preserved(
    tiny_batch, bundle, residual_caches, tmp_path
):
    from sbona.physics.dictionary import fit_dictionary_templates
    from sbona.physics.regions import graph_regions, regionalize_dictionary

    regions = graph_regions(bundle.graph, 2)
    np.testing.assert_array_equal(regions.sum(0), np.ones(bundle.num_nodes))
    physical = regionalize_dictionary(dynamics_dictionary(manual_dynamics(4)), regions)
    assert physical.count == 8
    before = physical.basis_for(tiny_batch.physics_input, bundle.graph, out_steps=12)
    reloaded = Dictionary.load(physical.save(tmp_path / "regional"))
    torch.testing.assert_close(
        before, reloaded.basis_for(tiny_batch.physics_input, bundle.graph, out_steps=12)
    )
    static = regionalize_dictionary(
        random_dictionary(out_steps=12, num_nodes=bundle.num_nodes, count=2), regions
    )
    cache = residual_caches["train"]
    trained = fit_dictionary_templates(
        static, torch.from_numpy(cache.residual[:8]), torch.from_numpy(cache.valid[:8]), epochs=1
    )
    masks = torch.from_numpy(np.tile(regions, (2, 1)))[:, None, :, None]
    assert torch.count_nonzero(trained.templates * (1 - masks)) == 0
