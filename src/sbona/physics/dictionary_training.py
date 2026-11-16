"""Train-only variable projection and cluster-to-dynamics initialisation.

No router, discrete oracle winner or five-dimensional action bottleneck is
used. Inner masked ridge and outer squared reconstruction use the SAME
normalised-coordinate ridge objective, differentiating through the solve.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from sbona.data.manifest import sha256_array
from sbona.physics.data import PhysicsWindowDataset, collate_physics_samples, move_physics_sample
from sbona.physics.dictionary import Dictionary, dynamics_dictionary, template_support
from sbona.physics.dynamics import BoundedDynamics, DynamicsConfig, manual_dynamics
from sbona.physics.projection import masked_ridge
from sbona.physics.residuals import assert_cache_matches_bundle, cache_evaluation_scope


def assert_dictionary_matches_cache(dictionary, cache) -> None:
    source = dictionary.metadata.get("source_cache", {})
    for key in (
        "bundle_fingerprint",
        "flow_scaler_hash",
        "node_order_hash",
        "window_key",
        "graph_variant_hash",
        "split_hash",
        "center_checkpoint_hash",
    ):
        if key in source and source[key] != cache.identity.get(key):
            raise ValueError(f"dictionary/source cache mismatch for {key}")


def fit_conditional_dictionary(
    dictionary: Dictionary,
    bundle,
    cache,
    *,
    epochs=20,
    learning_rate=0.03,
    ridge=1e-4,
    batch_size=32,
    seed=11,
    device="cpu",
    sample_indices=None,
) -> Dictionary:
    """Fit bounded P(X;η), optionally with a static learned complement.

    Supervised residuals stay trainer-side; the bank receives history only.
    The center and backbone are never loaded or updated by this trainer.
    """
    if cache.split != "train":
        raise ValueError("dictionary fitting requires a train cache")
    device = torch.device(device)
    if epochs < 1 or batch_size < 1 or ridge <= 0 or learning_rate <= 0:
        raise ValueError("positive epochs, batch size, learning rate and ridge required")
    assert_cache_matches_bundle(cache, bundle)
    assert_dictionary_matches_cache(dictionary, cache)
    indices = np.arange(cache.num_samples) if sample_indices is None else np.asarray(sample_indices)
    if indices.size == 0 or np.any(indices < 0) or np.any(indices >= cache.num_samples):
        raise ValueError("nonempty training sample indices required")
    bank = None if dictionary.dynamics is None else BoundedDynamics(dictionary.dynamics).to(device)
    templates = None
    parameters = [] if bank is None else list(bank.parameters())
    if dictionary.templates is not None:
        templates = torch.nn.Parameter(dictionary.templates.detach().to(device).clone())
        parameters.append(templates)
    if not parameters:
        raise ValueError("no trainable bounded dynamics or static templates")
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    support = template_support(dictionary, device)
    rng = np.random.default_rng(seed)
    dataset = PhysicsWindowDataset(bundle, "train")
    graph = bundle.graph.to(device)
    history = []
    for epoch in range(epochs):
        order = rng.permutation(indices)
        total, total_mse, count = 0.0, 0.0, 0
        for start in range(0, order.size, batch_size):
            rows = order[start : start + batch_size]
            sample = collate_physics_samples([dataset[int(i)] for i in rows])
            inp = move_physics_sample(sample, device).physics_input
            # Targets from the dataset are intentionally not passed to the bank.
            residual = torch.from_numpy(cache.residual[rows]).to(device)
            valid = torch.from_numpy(cache.valid[rows]).to(device)
            valid_count = int(valid.sum())
            if valid_count == 0:
                continue
            parts = []
            if bank is not None:
                parts.append(bank(inp, graph, out_steps=bundle.horizon))
            elif dictionary.physics is not None:
                fixed = replace(
                    dictionary,
                    templates=None,
                    names=dictionary.names[: dictionary.physics_count],
                    kind="physics",
                )
                parts.append(
                    fixed.basis_for(
                        inp, graph, out_steps=bundle.horizon, steps_per_day=bundle.steps_per_day
                    )
                )
            if templates is not None:
                parts.append(templates[None].expand(len(rows), -1, -1, -1, -1))
            basis = torch.cat(parts, dim=1)
            solution = masked_ridge(basis, residual, valid, ridge=ridge, compute_diagnostics=False)
            squared = torch.where(valid, (solution.reconstruction - residual).square(), 0.0).sum()
            penalty = ridge * (solution.coefficients * solution.norms).square().sum()
            loss = (squared + penalty) / valid_count
            if not bool(torch.isfinite(loss)):
                raise ValueError("non-finite dictionary loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 10.0, error_if_nonfinite=True)
            optimizer.step()
            if templates is not None and support is not None:
                with torch.no_grad():
                    templates.mul_(support)
            total += float(loss.detach()) * valid_count
            total_mse += float(squared.detach())
            count += valid_count
        if count == 0:
            raise ValueError("no valid training targets for dictionary fitting")
        history.append({"epoch": epoch, "objective": total / count, "mse": total_mse / count})
    return replace(
        dictionary,
        dynamics=None if bank is None else bank.export(),
        templates=None if templates is None else templates.detach().cpu(),
        metadata={
            **dictionary.metadata,
            "source_cache": dict(cache.identity),
            **cache_evaluation_scope([cache], bundle),
            "fit": {
                "method": "differentiable_masked_ridge",
                "epochs": epochs,
                "learning_rate": learning_rate,
                "ridge": ridge,
                "seed": seed,
                "batch_size": batch_size,
                "samples": int(indices.size),
                "origins_hash": sha256_array(cache.arrays["origins"][indices]),
                "history": history,
                "objective": "masked_squared_error_plus_normalized_coordinate_ridge",
            },
        },
    )


def cluster_dynamics_dictionary(
    init,
    bundle,
    cache,
    *,
    atoms=16,
    epochs=20,
    max_samples_per_cluster=128,
    batch_size=32,
    learning_rate=0.03,
    ridge=1e-4,
    seed=11,
    device="cpu",
) -> Dictionary:
    """Fit the SAME mechanisms on each train residual cluster, then pool η.

    C (clusters) and M (dictionary columns) remain independent. Each cluster
    is fitted with a signed linear combination of all mechanisms: it is never
    declared to be one physical law. Unexplained residuals remain unexplained.
    M is allocated across mechanisms; within each mechanism clusters are
    visited in descending size. Extra columns retain manual scales instead of
    duplicating a cluster parameter. No query needs its true cluster label.
    """
    if cache.split != "train":
        raise ValueError("cluster dynamics initialisation is train-only")
    assert_cache_matches_bundle(cache, bundle)
    if init.labels.shape != (cache.num_samples,) or max_samples_per_cluster < 1:
        raise ValueError("cluster labels/sample limit do not match the train cache")
    families = tuple(dict.fromkeys(a.family for a in manual_dynamics(atoms).atoms))
    pools = {family: [] for family in families}
    cards = []
    rng = np.random.default_rng(seed)
    for cluster in np.argsort(-init.sizes, kind="stable"):
        rows = np.flatnonzero(init.labels == cluster)
        if not rows.size:
            continue
        if rows.size > max_samples_per_cluster:
            rows = np.sort(rng.choice(rows, max_samples_per_cluster, replace=False))
        if not bool(cache.valid[rows].any()):
            continue
        initial = dynamics_dictionary(manual_dynamics(len(families), families), seed=seed)
        trained = fit_conditional_dictionary(
            initial,
            bundle,
            cache,
            epochs=epochs,
            learning_rate=learning_rate,
            ridge=ridge,
            batch_size=batch_size,
            seed=seed,
            device=device,
            sample_indices=rows,
        )
        for atom in trained.dynamics.atoms:
            pools[atom.family].append((int(cluster), atom))
        cards.append(
            {
                "cluster": int(cluster),
                "members": int(init.sizes[cluster]),
                "fit": trained.metadata["fit"],
                "parameters": trained.dynamics.to_dict(),
            }
        )
    config = manual_dynamics(atoms)
    counts = dict.fromkeys(families, 0)
    fitted_atoms, assignments = [], []
    for atom in config.atoms:
        index = counts[atom.family]
        counts[atom.family] += 1
        pool = pools[atom.family]
        if index < len(pool):
            cluster, fitted = pool[index]
            fitted_atoms.append(replace(fitted, name=atom.name))
            assignments.append({"atom": atom.name, "cluster": cluster})
        else:
            fitted_atoms.append(atom)
            assignments.append({"atom": atom.name, "cluster": None, "fallback": "manual_scale"})
    dictionary = dynamics_dictionary(DynamicsConfig(tuple(fitted_atoms)), seed=seed)
    dictionary.metadata.update(
        {
            "source_cache": dict(cache.identity),
            **cache_evaluation_scope([cache], bundle),
            "initialization": init.to_dict(),
            "operator_initialization": {
                "method": "cluster_to_bounded_dynamics",
                "cluster_count": len(init.sizes),
                "atom_count": atoms,
                "max_samples_per_cluster": max_samples_per_cluster,
                "cluster_fits": cards,
                "assignments": assignments,
                "claim": "traffic-inspired directions; cluster labels are not physical laws",
            },
        }
    )
    return dictionary
