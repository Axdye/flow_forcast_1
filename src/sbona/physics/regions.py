"""Deterministic topology-only region capacity controls."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from sbona.physics.dictionary import Dictionary


def graph_regions(graph, count):
    """Balanced BFS groups; these are not discovered traffic communities."""
    if count < 1 or count > graph.num_nodes:
        raise ValueError("region count must lie in [1,N]")
    adjacency = graph.A_ctx.cpu().numpy()
    seen, order = set(), []
    for start in range(graph.num_nodes):
        if start in seen:
            continue
        queue = [start]
        seen.add(start)
        for node in queue:
            order.append(node)
            for neighbor in np.flatnonzero(adjacency[node]):
                if int(neighbor) not in seen:
                    seen.add(int(neighbor))
                    queue.append(int(neighbor))
    weights = np.zeros((count, graph.num_nodes), dtype=np.float32)
    for region, nodes in enumerate(np.array_split(order, count)):
        weights[region, nodes] = 1
    return weights


def regionalize_dictionary(dictionary, weights):
    """Total M = base_M * G; all candidates still share the resulting P(X)."""
    weights = np.asarray(weights, dtype=np.float32)
    if weights.ndim != 2 or not np.allclose(weights.sum(0), 1):
        raise ValueError("region weights must cover nodes and sum to one")
    dynamics, names = None, []
    if dictionary.dynamics is not None:
        atoms = []
        for atom in dictionary.dynamics.atoms:
            for r, mask in enumerate(weights):
                atoms.append(
                    replace(
                        atom,
                        name=f"{atom.name}_region{r:02d}",
                        region_weights=tuple(float(v) for v in mask),
                    )
                )
        dynamics = replace(dictionary.dynamics, atoms=tuple(atoms))
        names.extend(a.name for a in atoms)
    elif dictionary.physics is not None:
        raise ValueError("use bounded dynamics for region expansion")
    templates = None
    if dictionary.templates is not None:
        pieces = []
        for i, template in enumerate(dictionary.templates):
            for r, mask in enumerate(weights):
                pieces.append(template * torch.from_numpy(mask)[None, :, None])
                names.append(f"{dictionary.names[dictionary.physics_count + i]}_region{r:02d}")
        templates = torch.stack(pieces)
    return Dictionary(
        kind=dictionary.kind,
        names=tuple(names),
        templates=templates,
        dynamics=dynamics,
        seed=dictionary.seed,
        metadata={
            **dictionary.metadata,
            "regions": {
                "count": len(weights),
                "method": "balanced_topology_bfs",
                "weights": weights.tolist(),
            },
        },
    )
