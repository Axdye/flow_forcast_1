"""Tensor contracts for the three-variable physics route.

The legacy :class:`sbona.contracts.ModelInput` stays authoritative for the
flow-only backbone input.  This module only adds the multivariate tensors that
the new center/dictionary stages consume, plus a directed physical graph that
must never be confused with the legacy undirected ``GraphContext``.

Shapes are documented explicitly because most bugs in this project are axis,
scale or validity-mask bugs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from sbona.contracts import ModelInput, TargetBatch

CHANNELS: tuple[str, ...] = ("flow", "occupancy", "speed")
"""Canonical channel order of the delivered bundle; never reorder silently."""

CHANNEL_INDEX: dict[str, int] = {name: index for index, name in enumerate(CHANNELS)}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_tensor(name: str, value: Tensor, ndim: int, dtype: torch.dtype) -> None:
    _require(isinstance(value, Tensor), f"{name} must be a torch.Tensor")
    _require(value.dim() == ndim, f"{name} must have {ndim} dims, got {tuple(value.shape)}")
    _require(value.dtype == dtype, f"{name} must be {dtype}, got {value.dtype}")


def _check_same_device(*tensors: Tensor) -> None:
    devices = {tensor.device for tensor in tensors}
    _require(len(devices) <= 1, f"tensors must share one device, got {devices}")


@dataclass(frozen=True)
class PhysicsInput:
    """Everything the physics center may see.

    base_input:             flow-only ``ModelInput`` for the frozen backbone.
    traffic_raw:            float32 ``[B, L, N, 3]`` raw q/o/v (disk keeps the
                            source dtype; models always see float32).
    traffic_z:              float32 ``[B, L, N, 3]`` bundle per-channel z-space.
    feature_valid:          bool    ``[B, L, N, 3]`` per-channel finite mask.
    physical_reliability:   bool    ``[B, L, N]`` q=o=0 reliability proxy.  It is
                            **not** a target validity mask.
    relative_phase:         int64   ``[B, L]`` index modulo ``steps_per_day``.
                            Phase zero is not certified midnight.
    origins:                int64   ``[B]`` absolute index of the first future
                            step; identifies the window.
    """

    base_input: ModelInput
    traffic_raw: Tensor
    traffic_z: Tensor
    feature_valid: Tensor
    physical_reliability: Tensor
    relative_phase: Tensor
    origins: Tensor

    def __post_init__(self) -> None:
        _require(isinstance(self.base_input, ModelInput), "base_input must be a ModelInput")
        _check_tensor("traffic_raw", self.traffic_raw, 4, torch.float32)
        _check_tensor("traffic_z", self.traffic_z, 4, torch.float32)
        _check_tensor("feature_valid", self.feature_valid, 4, torch.bool)
        _check_tensor("physical_reliability", self.physical_reliability, 3, torch.bool)
        _check_tensor("relative_phase", self.relative_phase, 2, torch.int64)
        _check_tensor("origins", self.origins, 1, torch.int64)

        batch, length, nodes, channels = self.traffic_raw.shape
        _require(channels == len(CHANNELS), f"traffic_raw channel must be 3, got {channels}")
        _require(
            self.traffic_z.shape == self.traffic_raw.shape,
            f"traffic_z shape {tuple(self.traffic_z.shape)} != traffic_raw {tuple(self.traffic_raw.shape)}",
        )
        _require(
            self.feature_valid.shape == self.traffic_raw.shape,
            "feature_valid shape must match traffic_raw",
        )
        _require(
            self.physical_reliability.shape == (batch, length, nodes),
            "physical_reliability must be [B, L, N]",
        )
        _require(
            self.relative_phase.shape == (batch, length),
            "relative_phase must be [B, L]",
        )
        _require(self.origins.shape == (batch,), "origins must be [B]")
        _require(bool((self.relative_phase >= 0).all()), "relative_phase must be non-negative")
        _require(
            self.base_input.history.shape == (batch, length, nodes, 1),
            "base_input.history shape must be [B, L, N, 1]",
        )
        _require(
            self.base_input.observed.shape == self.base_input.history.shape,
            "base_input.observed shape mismatch",
        )
        _require(
            self.base_input.time_of_day.shape == (batch, length),
            "base_input.time_of_day shape mismatch",
        )
        _require(
            self.base_input.day_of_week.shape == (batch, length),
            "base_input.day_of_week shape mismatch",
        )
        _check_same_device(
            self.traffic_raw,
            self.traffic_z,
            self.feature_valid,
            self.physical_reliability,
            self.relative_phase,
            self.origins,
            self.base_input.history,
        )

    @property
    def batch_size(self) -> int:
        return self.traffic_raw.shape[0]

    @property
    def input_steps(self) -> int:
        return self.traffic_raw.shape[1]

    @property
    def num_nodes(self) -> int:
        return self.traffic_raw.shape[2]


@dataclass(frozen=True)
class PhysicsSample:
    """One collated batch: model-visible input plus loader-side target."""

    physics_input: PhysicsInput
    target: TargetBatch

    def __post_init__(self) -> None:
        _require(isinstance(self.target, TargetBatch), "target must be a TargetBatch")
        _require(
            self.physics_input.batch_size == self.target.values_raw.shape[0],
            "physics_input and target batch mismatch",
        )
        _require(
            self.target.values_raw.shape[1] >= 1,
            "target must contain at least one future step",
        )
        _require(
            self.target.values_raw.shape[2] == self.physics_input.num_nodes,
            "target node count must match physics_input",
        )


@dataclass(frozen=True)
class PhysicalGraphContext:
    """Directed physical graph plus the train-only fundamental-diagram tables.

    ``A_down[u, v] = 1`` means the published CSV row ``u -> v``.  ``P_down``
    aggregates a column-vector node signal along that direction
    (``P_down[v, u] = 1/deg``); ``P_up`` is the reverse.  ``P_ctx`` is the
    row-normalized undirected context with self loops.  The matrices are dense
    because PEMS08 has 170 nodes; every matrix here is a train-time constant.
    """

    node_ids: Tensor  # int64 [N]
    edge_index: Tensor  # int64 [2, E], CSV orientation, duplicates preserved
    edge_cost: Tensor  # float32 [E]
    A_down: Tensor  # bool [N, N]
    A_up: Tensor  # bool [N, N]
    A_ctx: Tensor  # bool [N, N]
    P_down: Tensor  # float32 [N, N]
    P_up: Tensor  # float32 [N, N]
    P_ctx: Tensor  # float32 [N, N]
    cost_min: Tensor  # float32 [N, N], inf where no directed edge
    edge_multiplicity: Tensor  # int64 [N, N]
    node_order_hash: str
    graph_variant_hash: str
    fd_occupancy: Tensor  # float32 [N, bins], NaN padded
    fd_flow: Tensor  # float32 [N, bins], NaN padded
    fd_capacity: Tensor  # float32 [N], NaN when unsupported
    fd_supported: Tensor  # bool [N]
    fd_train_q995: Tensor  # float32 [N]
    fd_hash: str

    def __post_init__(self) -> None:
        _check_tensor("node_ids", self.node_ids, 1, torch.int64)
        _check_tensor("edge_index", self.edge_index, 2, torch.int64)
        _check_tensor("edge_cost", self.edge_cost, 1, torch.float32)
        _check_tensor("A_down", self.A_down, 2, torch.bool)
        _check_tensor("A_up", self.A_up, 2, torch.bool)
        _check_tensor("A_ctx", self.A_ctx, 2, torch.bool)
        _check_tensor("P_down", self.P_down, 2, torch.float32)
        _check_tensor("P_up", self.P_up, 2, torch.float32)
        _check_tensor("P_ctx", self.P_ctx, 2, torch.float32)
        _check_tensor("cost_min", self.cost_min, 2, torch.float32)
        _check_tensor("edge_multiplicity", self.edge_multiplicity, 2, torch.int64)
        _check_tensor("fd_occupancy", self.fd_occupancy, 2, torch.float32)
        _check_tensor("fd_flow", self.fd_flow, 2, torch.float32)
        _check_tensor("fd_capacity", self.fd_capacity, 1, torch.float32)
        _check_tensor("fd_supported", self.fd_supported, 1, torch.bool)
        _check_tensor("fd_train_q995", self.fd_train_q995, 1, torch.float32)

        nodes = self.node_ids.shape[0]
        _require(nodes >= 1, "physical graph needs at least one node")
        _require(self.edge_index.shape[0] == 2, "edge_index must be [2, E]")
        _require(
            self.edge_cost.shape == (self.edge_index.shape[1],),
            "edge_cost length must match E",
        )
        for name, matrix in (
            ("A_down", self.A_down),
            ("A_up", self.A_up),
            ("A_ctx", self.A_ctx),
            ("P_down", self.P_down),
            ("P_up", self.P_up),
            ("P_ctx", self.P_ctx),
            ("cost_min", self.cost_min),
            ("edge_multiplicity", self.edge_multiplicity),
        ):
            _require(matrix.shape == (nodes, nodes), f"{name} must be [N, N]")
        _require(
            self.fd_occupancy.shape[0] == nodes and self.fd_flow.shape == self.fd_occupancy.shape,
            "fundamental-diagram grids must be [N, bins] with a shared shape",
        )
        fd_len = self.fd_capacity.shape[0]
        _require(fd_len == nodes, "fd_capacity must be [N]")
        _require(self.fd_supported.shape == (nodes,), "fd_supported must be [N]")
        _require(self.fd_train_q995.shape == (nodes,), "fd_train_q995 must be [N]")
        _require(bool((self.edge_cost > 0).all()), "edge costs must be positive")
        if self.edge_index.numel():
            _require(int(self.edge_index.min()) >= 0, "edge endpoint must be non-negative")
            _require(int(self.edge_index.max()) < nodes, "edge endpoint out of range")
        _require(
            bool(torch.equal(self.A_up, self.A_down.transpose(0, 1))),
            "A_up must equal A_down.T",
        )
        _require(
            bool(torch.equal(self.A_ctx, torch.maximum(self.A_down, self.A_up))),
            "A_ctx must equal max(A_down, A_up)",
        )
        _require(
            bool((self.P_down >= 0).all() and (self.P_down <= 1).all()),
            "P_down must stay in [0, 1]",
        )
        _check_same_device(
            self.node_ids,
            self.edge_index,
            self.edge_cost,
            self.A_down,
            self.A_up,
            self.A_ctx,
            self.P_down,
            self.P_up,
            self.P_ctx,
            self.fd_occupancy,
            self.fd_flow,
            self.fd_capacity,
            self.fd_supported,
            self.fd_train_q995,
        )

    @property
    def num_nodes(self) -> int:
        return self.node_ids.shape[0]

    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]

    def to(self, device: torch.device | str) -> PhysicalGraphContext:
        return PhysicalGraphContext(
            node_ids=self.node_ids.to(device),
            edge_index=self.edge_index.to(device),
            edge_cost=self.edge_cost.to(device),
            A_down=self.A_down.to(device),
            A_up=self.A_up.to(device),
            A_ctx=self.A_ctx.to(device),
            P_down=self.P_down.to(device),
            P_up=self.P_up.to(device),
            P_ctx=self.P_ctx.to(device),
            cost_min=self.cost_min.to(device),
            edge_multiplicity=self.edge_multiplicity.to(device),
            node_order_hash=self.node_order_hash,
            graph_variant_hash=self.graph_variant_hash,
            fd_occupancy=self.fd_occupancy.to(device),
            fd_flow=self.fd_flow.to(device),
            fd_capacity=self.fd_capacity.to(device),
            fd_supported=self.fd_supported.to(device),
            fd_train_q995=self.fd_train_q995.to(device),
            fd_hash=self.fd_hash,
        )


@dataclass
class CenterOutput:
    """Center prediction in both spaces.

    ``center_pred_z = base_pred_z + delta_z`` and
    ``center_pred_raw = flow_scaler.inverse(center_pred_z)``.  The flow scale is
    always the legacy flow-only scaler, never a q/o/v channel scaler.
    """

    base_pred_z: Tensor  # [B, T, N, 1]
    base_pred_raw: Tensor  # [B, T, N, 1]
    delta_z: Tensor  # [B, T, N, 1]
    center_pred_z: Tensor  # [B, T, N, 1]
    center_pred_raw: Tensor  # [B, T, N, 1]

    def __post_init__(self) -> None:
        for name in ("base_pred_z", "base_pred_raw", "delta_z", "center_pred_z", "center_pred_raw"):
            tensor = getattr(self, name)
            _check_tensor(name, tensor, 4, torch.float32)
            _require(tensor.shape[-1] == 1, f"{name} channel must be 1")
        shape = self.base_pred_z.shape
        for name in ("base_pred_raw", "delta_z", "center_pred_z", "center_pred_raw"):
            _require(getattr(self, name).shape == shape, f"{name} shape must match base_pred_z")
        _check_same_device(
            self.base_pred_z,
            self.base_pred_raw,
            self.delta_z,
            self.center_pred_z,
            self.center_pred_raw,
        )


__all__ = [
    "CHANNELS",
    "CHANNEL_INDEX",
    "PhysicsInput",
    "PhysicsSample",
    "PhysicalGraphContext",
    "CenterOutput",
]
