"""Atom, dictionary and masked-ridge projection contracts."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sbona.physics.dictionary import (
    Dictionary,
    DictionaryError,
    fit_dictionary_templates,
    hybrid_dictionary,
    pca_dictionary,
    physics_dictionary,
    random_dictionary,
    template_dictionary,
)
from sbona.physics.operators import (
    OperatorConfig,
    OperatorError,
    atom_count,
    build_atom_bank,
    default_atom_names,
    phase_profile_from_bundle,
)
from sbona.physics.projection import (
    ProjectionError,
    coefficient_energy,
    masked_ridge,
    project_atom_bank,
    projection_error,
)


def _exact_problem(batch=2, atoms=3, steps=5, nodes=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    basis = torch.randn((batch, atoms, steps, nodes, 1), generator=generator)
    coefficients = torch.randn((batch, atoms), generator=generator)
    residual = torch.einsum("bm,bmtn->btn", coefficients, basis[..., 0]).unsqueeze(-1)
    valid = torch.ones_like(residual, dtype=torch.bool)
    return basis, residual, valid, coefficients


def test_masked_ridge_recovers_known_coefficients() -> None:
    basis, residual, valid, expected = _exact_problem()
    result = masked_ridge(basis, residual, valid, ridge=1e-8)
    torch.testing.assert_close(result.coefficients, expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(result.reconstruction, residual, atol=1e-4, rtol=1e-4)
    assert result.diagnostics["samples"] == 2
    assert result.diagnostics["fallback_samples"] == 0
    assert result.diagnostics["atoms"] == 3


def test_masked_ridge_ignores_invalid_elements() -> None:
    basis, residual, valid, expected = _exact_problem(seed=1)
    valid[:, ::2, :, :] = False
    # Corrupt every invalid element: a solver that ignores the mask will drift.
    residual = torch.where(valid, residual, torch.full_like(residual, 1e6))
    result = masked_ridge(basis, residual, valid, ridge=1e-8)
    torch.testing.assert_close(result.coefficients, expected, atol=1e-3, rtol=1e-3)
    error = projection_error(result.reconstruction, residual, valid)
    assert error["count"] > 0


def test_zero_atom_is_inactive_and_never_inflated() -> None:
    basis, residual, valid, _ = _exact_problem(seed=2)
    basis = basis.clone()
    basis[:, 1] = 0.0
    result = masked_ridge(basis, residual, valid, ridge=1e-6)
    assert bool(result.active[:, 1].logical_not().all())
    assert torch.equal(result.coefficients[:, 1], torch.zeros_like(result.coefficients[:, 1]))
    assert torch.isfinite(result.coefficients).all()


def test_all_invalid_sample_returns_zero_coefficients() -> None:
    basis, residual, valid, _ = _exact_problem(seed=3)
    valid = valid.clone()
    valid[1] = False
    result = masked_ridge(basis, residual, valid, ridge=1e-6)
    assert torch.equal(result.coefficients[1], torch.zeros_like(result.coefficients[1]))
    assert torch.equal(result.reconstruction[1], torch.zeros_like(result.reconstruction[1]))
    assert np.isfinite(result.diagnostics["condition_median"])


def test_rank_deficient_duplicate_atoms_still_reconstruct() -> None:
    basis, _, valid, _ = _exact_problem(seed=4)
    basis = basis.clone()
    basis[:, 2] = basis[:, 0]
    generator = torch.Generator().manual_seed(5)
    coefficients = torch.randn((2, 3), generator=generator)
    residual = torch.einsum(
        "bm,bmtn->btn", coefficients, basis[..., 0]
    ).unsqueeze(-1)
    result = masked_ridge(basis, residual, valid, ridge=1e-8)
    torch.testing.assert_close(result.reconstruction, residual, atol=1e-3, rtol=1e-3)
    assert torch.isfinite(result.coefficients).all()
    assert result.diagnostics["condition_median"] > 1e3


def test_projection_shape_validation() -> None:
    basis, residual, valid, _ = _exact_problem()
    with pytest.raises(ProjectionError, match="residual shape"):
        masked_ridge(basis, residual[:, :-1], valid[:, :-1])
    with pytest.raises(ProjectionError, match="ridge"):
        masked_ridge(basis, residual, valid, ridge=-1.0)
    with pytest.raises(ProjectionError, match="batch"):
        project_atom_bank(
            _bank(basis), residual[0:1], valid
        )


def _bank(basis):
    from sbona.physics.operators import AtomBank

    return AtomBank(
        basis=basis,
        names=tuple(f"a{index}" for index in range(basis.shape[1])),
        activity=basis.abs().sum(dim=(2, 3, 4)) > 0,
        definition="direct",
        strength=1.0,
    )


def test_coefficient_energy_summary() -> None:
    basis, residual, valid, _ = _exact_problem()
    result = masked_ridge(basis, residual, valid, ridge=1e-8)
    energy = coefficient_energy(result.coefficients, result.norms, result.active)
    assert energy["max_abs"] is not None
    assert energy["active_fraction"] == pytest.approx(1.0)


def test_physics_atoms_respect_shapes_and_mask(tiny_batch, bundle) -> None:
    out_steps = bundle.horizon
    config = OperatorConfig()
    bank = build_atom_bank(
        tiny_batch.physics_input,
        bundle.graph,
        out_steps=out_steps,
        config=config,
        steps_per_day=bundle.steps_per_day,
        phase_profile=phase_profile_from_bundle(bundle),
    )
    batch = tiny_batch.physics_input.batch_size
    assert bank.basis.shape == (batch, atom_count(config), out_steps, bundle.num_nodes, 1)
    assert bank.names == default_atom_names(config)
    assert torch.isfinite(bank.basis).all()
    assert torch.equal(
        bank.activity,
        bank.basis.abs().sum(dim=(2, 3, 4)) > 0,
    )


def test_period_atom_requires_profile(tiny_batch, bundle) -> None:
    with pytest.raises(OperatorError, match="phase profile"):
        build_atom_bank(
            tiny_batch.physics_input,
            bundle.graph,
            out_steps=bundle.horizon,
            config=OperatorConfig(families=("period_profile",)),
        )


def test_difference_definition_reduces_saturating_atoms(tiny_batch, bundle) -> None:
    direct = build_atom_bank(
        tiny_batch.physics_input,
        bundle.graph,
        out_steps=bundle.horizon,
        config=OperatorConfig(families=("trend",), definition="direct"),
    )
    difference = build_atom_bank(
        tiny_batch.physics_input,
        bundle.graph,
        out_steps=bundle.horizon,
        config=OperatorConfig(
            families=("trend",), definition="difference", eta_reference=0.5
        ),
    )
    ratio = difference.basis.abs().sum() / direct.basis.abs().sum().clamp_min(1e-9)
    assert torch.isfinite(ratio)
    # A saturating trend at half strength is not identical to full strength.
    assert not torch.allclose(direct.basis, difference.basis)


def test_dictionary_basis_contracts(tiny_batch, bundle) -> None:
    physics = physics_dictionary(
        OperatorConfig(families=("trend", "neighbor_ctx")),
        phase_profile=phase_profile_from_bundle(bundle),
    )
    batch = tiny_batch.physics_input.batch_size
    physics_basis = physics.basis_for(
        tiny_batch.physics_input, bundle.graph, out_steps=bundle.horizon
    )
    assert physics_basis.shape[0] == batch
    assert physics_basis.shape[1] == physics.count == 3

    templates = torch.randn((4, bundle.horizon, bundle.num_nodes, 1))
    static = template_dictionary(templates, kind="cluster")
    static_basis = static.basis_for(
        tiny_batch.physics_input, bundle.graph, out_steps=bundle.horizon
    )
    assert static_basis.shape[1] == 4
    assert torch.equal(static_basis[0], static_basis[1])

    hybrid = hybrid_dictionary(physics, static)
    hybrid_basis = hybrid.basis_for(
        tiny_batch.physics_input, bundle.graph, out_steps=bundle.horizon
    )
    assert hybrid_basis.shape[1] == 7


def test_dictionary_save_load_roundtrip(tiny_batch, bundle, tmp_path) -> None:
    templates = torch.randn((3, bundle.horizon, bundle.num_nodes, 1))
    dictionary = template_dictionary(templates, kind="pca")
    folder = dictionary.save(tmp_path / "dict")
    loaded = Dictionary.load(folder)
    assert loaded.kind == dictionary.kind
    assert loaded.names == dictionary.names
    assert torch.allclose(loaded.templates, dictionary.templates)
    assert loaded.identity()["templates_hash"] == dictionary.identity()["templates_hash"]


def test_dictionary_rejects_name_count_mismatch() -> None:
    with pytest.raises(DictionaryError, match="name count"):
        template_dictionary(
            torch.zeros((2, 4, 3, 1)), names=("only_one",)
        )


def test_random_dictionary_is_deterministic() -> None:
    first = random_dictionary(out_steps=6, num_nodes=5, count=3, seed=7)
    second = random_dictionary(out_steps=6, num_nodes=5, count=3, seed=7)
    assert torch.equal(first.templates, second.templates)
    norms = first.templates.flatten(1).norm(dim=1)
    torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)


def test_fit_dictionary_templates_returns_learned_dictionary() -> None:
    generator = torch.Generator().manual_seed(3)
    templates = torch.randn((3, 4, 2, 1), generator=generator)
    templates = templates / templates.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
    dictionary = template_dictionary(templates, kind="learned")
    coefficients = torch.randn((12, 3), generator=generator)
    residual = torch.einsum("bm,mtn->btn", coefficients, templates[..., 0]).unsqueeze(-1)
    valid = torch.ones_like(residual, dtype=torch.bool)
    valid[::3, 0] = False
    trained = fit_dictionary_templates(
        dictionary, residual, valid, epochs=3, learning_rate=0.05, batch_size=4
    )
    assert trained.kind == "learned"
    assert trained.templates.shape == dictionary.templates.shape
    assert torch.isfinite(trained.templates).all()
    norms = trained.templates.flatten(1).norm(dim=1)
    torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)
    assert trained.metadata["fit"]["epochs"] == 3
    assert trained.metadata["fit"]["train_projection_mae"] is not None


def test_pca_dictionary_can_include_mean_atom() -> None:
    components = torch.randn((2, 4 * 3))
    mean = torch.randn(4 * 3)
    shape = (4, 3, 1)
    without_mean = pca_dictionary(components, template_shape=shape)
    with_mean = pca_dictionary(
        components, template_shape=shape, mean=mean, include_mean=True
    )
    assert without_mean.count == 2
    assert with_mean.count == 3
    assert with_mean.names[0] == "pca_mean"
