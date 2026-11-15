"""Directed graph orientation, normalization and fundamental-diagram tables."""

from __future__ import annotations

import numpy as np
import torch

from sbona.physics.graph import row_normalize


def test_csv_orientation_and_duplicate_costs(bundle) -> None:
    graph = bundle.graph
    assert graph.num_nodes == bundle.num_nodes
    assert graph.edge_index.shape == (2, 3)
    assert graph.edge_index[:, 0].tolist() == [0, 1]
    assert graph.edge_index[:, 1].tolist() == [0, 1]
    assert graph.edge_index[:, 2].tolist() == [1, 2]
    assert graph.edge_cost.tolist() == [2.0, 2.0, 3.0]
    assert int(graph.edge_multiplicity[0, 1]) == 2
    assert float(graph.cost_min[0, 1]) == 2.0
    assert float(graph.cost_min[1, 2]) == 3.0
    assert not bool(graph.A_down[1, 0])
    assert np.isinf(graph.cost_min.numpy()[1, 0])


def test_matrix_invariants(bundle) -> None:
    graph = bundle.graph
    a_down = graph.A_down.numpy()
    assert torch.equal(graph.A_up, graph.A_down.T)
    assert torch.equal(graph.A_ctx, torch.maximum(graph.A_down, graph.A_up))
    np.testing.assert_allclose(graph.P_down.numpy(), row_normalize(a_down.T), atol=1e-12)
    np.testing.assert_allclose(graph.P_up.numpy(), row_normalize(a_down), atol=1e-12)
    np.testing.assert_allclose(
        graph.P_ctx.numpy(),
        row_normalize(graph.A_ctx.numpy().astype(np.uint8) + np.eye(graph.num_nodes)),
        atol=1e-12,
    )
    assert bool(((graph.P_ctx >= 0) & (graph.P_ctx <= 1)).all())
    np.testing.assert_allclose(graph.P_ctx.sum(dim=1).numpy(), np.ones(graph.num_nodes), atol=1e-6)


def test_fundamental_diagram_tables(bundle) -> None:
    graph = bundle.graph
    assert graph.fd_occupancy.shape[0] == bundle.num_nodes
    assert graph.fd_occupancy.shape == graph.fd_flow.shape
    finite = torch.isfinite(graph.fd_occupancy)
    assert torch.equal(finite, torch.isfinite(graph.fd_flow))
    assert bool(((graph.fd_occupancy[finite] >= 0) & (graph.fd_occupancy[finite] <= 1)).all())
    assert bool((graph.fd_capacity[graph.fd_supported].isfinite()).all())
    assert bool((graph.fd_train_q995 >= 0).all())
    assert graph.fd_hash and graph.graph_variant_hash and graph.node_order_hash


def test_legacy_graph_stays_undirected(bundle) -> None:
    legacy = bundle.legacy_graph
    # The frozen backbone was trained on the published undirected adjacency.
    dense = legacy.diffusion.to_dense()
    assert torch.equal(dense > 0, (dense > 0).T)
    assert torch.allclose(dense.sum(dim=1), torch.ones(legacy.num_nodes))
    assert bool((legacy.edge_index[0] < legacy.edge_index[1]).all())
    assert legacy.num_nodes == bundle.num_nodes
