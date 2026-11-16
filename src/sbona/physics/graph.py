"""Directed physical graphs and train-only fundamental-diagram tables.

The delivered bundle already contains row-normalized ``P_*`` matrices and the
CSV orientation.  This module verifies those invariants once and wraps them in
:class:`~sbona.physics.contracts.PhysicalGraphContext`; it never reverses the
graph based on an exploratory diagnostic and never recomputes normalization
differently from the data builder.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from sbona.physics.contracts import PhysicalGraphContext
from sbona.physics.identity import sha256_arrays, sha256_payload

GRAPH_VARIANT = "pems_qov_directed_csv_row_normalized_v1"


class PhysicalGraphError(ValueError):
    """Raised when the bundle graph violates a documented invariant."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PhysicalGraphError(message)


def row_normalize(matrix: np.ndarray) -> np.ndarray:
    """Same rule as the data builder: zero rows stay zero."""
    degree = matrix.sum(axis=1, keepdims=True)
    return np.divide(
        matrix,
        degree,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=degree > 0,
    )


def node_order_hash(node_ids: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(node_ids, dtype=np.int64).tobytes())
    return digest.hexdigest()


def graph_variant_hash(
    node_ids: np.ndarray,
    edge_index: np.ndarray,
    edge_cost: np.ndarray,
    matrices: tuple[np.ndarray, ...],
) -> str:
    arrays_hash = sha256_arrays(node_ids, edge_index, edge_cost, *matrices)
    return sha256_payload({"variant": GRAPH_VARIANT, "arrays": arrays_hash})


def fd_hash(
    occupancy: np.ndarray,
    flow: np.ndarray,
    capacity: np.ndarray,
    supported: np.ndarray,
    q995: np.ndarray,
) -> str:
    return sha256_payload(
        {
            "variant": GRAPH_VARIANT + "_fd",
            "arrays": sha256_arrays(occupancy, flow, capacity, supported, q995),
        }
    )


def load_physical_graph(physics_dir: str | Path) -> PhysicalGraphContext:
    """Load and verify ``graphs.npz`` + ``fundamental_diagrams.npz``."""
    physics_dir = Path(physics_dir)
    graph_path = physics_dir / "graphs.npz"
    fd_path = physics_dir / "fundamental_diagrams.npz"
    if not graph_path.is_file() or not fd_path.is_file():
        raise PhysicalGraphError(f"physical graph files not found under {physics_dir}")

    with np.load(graph_path, allow_pickle=False) as archive:
        required = {
            "node_ids",
            "edge_index",
            "edge_cost",
            "A_down",
            "A_up",
            "A_ctx",
            "P_down",
            "P_up",
            "P_ctx",
            "cost_min",
            "edge_multiplicity",
        }
        missing = required - set(archive.files)
        if missing:
            raise PhysicalGraphError(f"graphs.npz missing keys: {sorted(missing)}")
        arrays = {name: np.asarray(archive[name]) for name in archive.files}

    node_ids = arrays["node_ids"].astype(np.int64)
    edge_index = arrays["edge_index"].astype(np.int64)
    edge_cost = arrays["edge_cost"].astype(np.float32)
    a_down = arrays["A_down"].astype(bool)
    a_up = arrays["A_up"].astype(bool)
    a_ctx = arrays["A_ctx"].astype(bool)
    p_down = arrays["P_down"].astype(np.float32)
    p_up = arrays["P_up"].astype(np.float32)
    p_ctx = arrays["P_ctx"].astype(np.float32)
    cost_min = arrays["cost_min"].astype(np.float32)
    multiplicity = arrays["edge_multiplicity"].astype(np.int64)

    nodes = node_ids.shape[0]
    _require(nodes >= 1, "empty node order")
    _require(edge_index.shape[0] == 2, "edge_index must be [2, E]")
    _require(edge_cost.shape == (edge_index.shape[1],), "edge_cost length mismatch")
    for name, matrix in (
        ("A_down", a_down),
        ("A_up", a_up),
        ("A_ctx", a_ctx),
        ("P_down", p_down),
        ("P_up", p_up),
        ("P_ctx", p_ctx),
        ("cost_min", cost_min),
        ("edge_multiplicity", multiplicity),
    ):
        _require(matrix.shape == (nodes, nodes), f"{name} must be [N, N]")
    _require(bool((edge_cost > 0).all()), "edge costs must be positive")
    if edge_index.size:
        _require(int(edge_index.min()) >= 0, "negative edge endpoint")
        _require(int(edge_index.max()) < nodes, "edge endpoint out of range")
    _require(np.array_equal(a_up, a_down.T), "A_up must equal A_down.T")
    _require(np.array_equal(a_ctx, np.maximum(a_down, a_up)), "A_ctx mismatch")

    # Normalization is recomputed only to verify the stored matrices; training
    # always consumes the stored matrices, so a builder change is caught here.
    _require(
        np.allclose(p_down, row_normalize(a_down.T), atol=1e-12),
        "P_down is not row_normalize(A_down.T)",
    )
    _require(
        np.allclose(p_up, row_normalize(a_down), atol=1e-12),
        "P_up is not row_normalize(A_down)",
    )
    eye = np.eye(nodes, dtype=np.uint8)
    _require(
        np.allclose(p_ctx, row_normalize(a_ctx.astype(np.uint8) + eye), atol=1e-12),
        "P_ctx is not row_normalize(A_ctx + I)",
    )
    _require(
        np.isfinite(cost_min[a_down]).all() and bool((cost_min[a_down] > 0).all()),
        "finite positive cost expected where a directed edge exists",
    )
    _require(
        np.isinf(cost_min[~a_down]).all(),
        "cost_min must be +inf where no directed edge exists",
    )
    _require(
        np.array_equal(multiplicity > 0, a_down),
        "edge_multiplicity support must match A_down",
    )

    with np.load(fd_path, allow_pickle=False) as archive:
        fd_required = {
            "occupancy_grid",
            "flow_grid",
            "capacity_flow_per_5min",
            "supported_two_branches",
            "train_flow_q995",
        }
        missing = fd_required - set(archive.files)
        if missing:
            raise PhysicalGraphError(f"fundamental_diagrams.npz missing keys: {sorted(missing)}")
        fd_occupancy = np.asarray(archive["occupancy_grid"], dtype=np.float32)
        fd_flow = np.asarray(archive["flow_grid"], dtype=np.float32)
        fd_capacity = np.asarray(archive["capacity_flow_per_5min"], dtype=np.float32)
        fd_supported = np.asarray(archive["supported_two_branches"], dtype=bool)
        fd_q995 = np.asarray(archive["train_flow_q995"], dtype=np.float32)

    _require(
        fd_occupancy.ndim == 2 and fd_occupancy.shape[0] == nodes,
        "occupancy_grid must be [N, bins]",
    )
    _require(fd_flow.shape == fd_occupancy.shape, "flow_grid shape mismatch")
    _require(fd_capacity.shape == (nodes,), "capacity must be [N]")
    _require(fd_supported.shape == (nodes,), "supported mask must be [N]")
    _require(fd_q995.shape == (nodes,), "train_flow_q995 must be [N]")
    finite_occ = np.isfinite(fd_occupancy)
    finite_flow = np.isfinite(fd_flow)
    _require(
        np.array_equal(finite_occ, finite_flow),
        "occupancy/flow grids must share their NaN padding",
    )
    _require(
        bool((fd_occupancy[finite_occ] >= 0).all() and (fd_occupancy[finite_occ] <= 1).all()),
        "finite occupancy-grid entries must be in [0, 1]",
    )
    _require(
        bool((fd_supported <= np.isfinite(fd_capacity)).all()),
        "a supported two-branch fit must have a finite capacity",
    )
    _require(
        bool((fd_q995 >= 0).all()),
        "train flow q995 must be non-negative",
    )

    order_hash = node_order_hash(node_ids)
    variant_hash = graph_variant_hash(
        node_ids, edge_index, edge_cost, (a_down, p_down, p_up, p_ctx)
    )
    return PhysicalGraphContext(
        node_ids=torch.from_numpy(node_ids),
        edge_index=torch.from_numpy(edge_index),
        edge_cost=torch.from_numpy(edge_cost),
        A_down=torch.from_numpy(a_down),
        A_up=torch.from_numpy(a_up),
        A_ctx=torch.from_numpy(a_ctx),
        P_down=torch.from_numpy(p_down),
        P_up=torch.from_numpy(p_up),
        P_ctx=torch.from_numpy(p_ctx),
        cost_min=torch.from_numpy(cost_min),
        edge_multiplicity=torch.from_numpy(multiplicity),
        node_order_hash=order_hash,
        graph_variant_hash=variant_hash,
        fd_occupancy=torch.from_numpy(fd_occupancy),
        fd_flow=torch.from_numpy(fd_flow),
        fd_capacity=torch.from_numpy(fd_capacity),
        fd_supported=torch.from_numpy(fd_supported),
        fd_train_q995=torch.from_numpy(fd_q995),
        fd_hash=fd_hash(fd_occupancy, fd_flow, fd_capacity, fd_supported, fd_q995),
    )


__all__ = [
    "PhysicalGraphError",
    "GRAPH_VARIANT",
    "load_physical_graph",
    "row_normalize",
    "node_order_hash",
    "graph_variant_hash",
    "fd_hash",
]
