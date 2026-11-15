"""High-dimensional public correction center.

Architecture (first executable version, not a tuned optimum)::

    Backbone node_hidden [B,N,D_b] -> FeatureProjector -> H [B,N,64]
    qov history [B,L,N,C] -> per-node temporal encoder -> Z [B,N,64]
    P_ctx @ Z -> spatial context S [B,N,64]
    concat(H, Z, S) -> MLP(192 -> 128 -> T) -> delta_z [B,T,N,1]
    center_z = base_z + delta_z;  center_raw = flow_scaler.inverse(center_z)

The backbone is frozen and kept in eval mode.  Only the projector, the q/o/v
encoder and the shared residual head are trained.  Variants differ *only* in
``Conv1d(in_channels=C)``; every other tensor shape and parameter is shared.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from sbona.backbones.base import BackboneWrapper
from sbona.contracts import GraphContext, ScalerStats
from sbona.models.projector import FeatureProjector
from sbona.physics.contracts import (
    CHANNEL_INDEX,
    CenterOutput,
    PhysicalGraphContext,
    PhysicsInput,
)


class PhysicsCenterError(ValueError):
    """Raised for an invalid center configuration or tensor contract."""


class QoVEncoder(nn.Module):
    """Per-node temporal encoder over the selected q/o/v channels.

    Masked invalid steps are zeroed before convolution and excluded from the
    temporal mean.  The convolution is causal-neutral (symmetric padding), so
    the center cannot see a future step.
    """

    def __init__(self, in_channels: int, temporal_dim: int, hidden_dim: int, kernel: int) -> None:
        super().__init__()
        if in_channels < 1 or temporal_dim < 1 or hidden_dim < 1:
            raise PhysicsCenterError("encoder dimensions must be >= 1")
        if kernel < 1 or kernel % 2 == 0:
            raise PhysicsCenterError("temporal kernel must be a positive odd number")
        self.in_channels = int(in_channels)
        self.temporal_dim = int(temporal_dim)
        self.hidden_dim = int(hidden_dim)
        self.conv = nn.Conv1d(
            in_channels, temporal_dim, kernel_size=kernel, padding=kernel // 2
        )
        self.norm = nn.LayerNorm(temporal_dim)
        self.act = nn.GELU()
        self.proj = nn.Linear(temporal_dim, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        traffic_z: Tensor,
        feature_valid: Tensor,
        channel_indices: Sequence[int],
    ) -> Tensor:
        if traffic_z.dim() != 4:
            raise PhysicsCenterError(
                f"traffic_z must be [B, L, N, C], got {tuple(traffic_z.shape)}"
            )
        indices = list(channel_indices)
        if len(indices) != self.in_channels:
            raise PhysicsCenterError(
                f"encoder expects {self.in_channels} channels, got {len(indices)}"
            )
        x = traffic_z[..., indices]  # [B, L, N, C]
        valid = feature_valid[..., indices]  # [B, L, N, C]
        if not bool(valid.any()):
            # Every step invalid: return an exact zero descriptor rather than
            # dividing by a clamped count and inventing evidence.
            batch, _, nodes, _ = x.shape
            return x.new_zeros((batch, nodes, self.hidden_dim))
        x = torch.where(valid, x, torch.zeros_like(x))
        batch, length, nodes, channels = x.shape
        # [B, L, N, C] -> [B*N, C, L]
        sequence = x.permute(0, 2, 3, 1).reshape(batch * nodes, channels, length)
        hidden = self.conv(sequence)  # [B*N, temporal, L]
        hidden = self.act(self.norm(hidden.transpose(1, 2)))  # [B*N, L, temporal]
        hidden = self.proj(hidden)  # [B*N, L, hidden]
        step_valid = valid.any(dim=-1).permute(0, 2, 1).reshape(batch * nodes, length)
        weights = step_valid.to(hidden.dtype)
        count = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (hidden * weights[..., None]).sum(dim=1) / count
        return self.out_norm(pooled).reshape(batch, nodes, self.hidden_dim)


class PhysicsCenter(nn.Module):
    """Frozen backbone + trainable projector/qov encoder/shared residual head."""

    def __init__(
        self,
        backbone: BackboneWrapper,
        *,
        channels: Sequence[str],
        in_steps: int,
        out_steps: int,
        num_nodes: int,
        hidden_dim: int = 64,
        temporal_dim: int = 32,
        temporal_kernel: int = 3,
        head_hidden_dim: int = 128,
        dropout: float = 0.0,
        zero_init: bool = True,
        spatial_context: str = "P_ctx",
    ) -> None:
        super().__init__()
        names = tuple(str(name) for name in channels)
        if not names or names[0] != "flow":
            raise PhysicsCenterError("center channels must start with 'flow'")
        unknown = [name for name in names if name not in CHANNEL_INDEX]
        if unknown:
            raise PhysicsCenterError(f"unknown center channels: {unknown}")
        if len(set(names)) != len(names):
            raise PhysicsCenterError("center channels must not repeat")
        if names != tuple(sorted(names, key=CHANNEL_INDEX.__getitem__)):
            raise PhysicsCenterError(f"center channels must use canonical order: {names}")
        if spatial_context not in ("P_ctx", "P_down", "P_up", "none"):
            raise PhysicsCenterError(f"unknown spatial_context {spatial_context!r}")
        if in_steps < 1 or out_steps < 1 or num_nodes < 1:
            raise PhysicsCenterError("in_steps/out_steps/num_nodes must be >= 1")

        self.backbone = backbone
        self.backbone.set_mode("frozen")
        self.channels = names
        self.channel_indices = tuple(CHANNEL_INDEX[name] for name in names)
        self.in_steps = int(in_steps)
        self.out_steps = int(out_steps)
        self.num_nodes = int(num_nodes)
        self.hidden_dim = int(hidden_dim)
        self.spatial_context = spatial_context

        self.projector = FeatureProjector(backbone.node_feature_dim, hidden_dim)
        self.qov_encoder = QoVEncoder(
            len(names), temporal_dim, hidden_dim, temporal_kernel
        )
        self.head_norm = nn.LayerNorm(3 * hidden_dim)
        self.head_fc1 = nn.Linear(3 * hidden_dim, head_hidden_dim)
        self.head_act = nn.GELU()
        self.head_drop = nn.Dropout(dropout)
        self.head_fc2 = nn.Linear(head_hidden_dim, out_steps)
        if zero_init:
            nn.init.zeros_(self.head_fc2.weight)
            nn.init.zeros_(self.head_fc2.bias)
        self.register_buffer(
            "_center_feature_dim", torch.tensor(3 * hidden_dim), persistent=False
        )

    @property
    def kind(self) -> str:
        if self.channels == ("flow",):
            return "flow_residual"
        if self.channels == ("flow", "occupancy"):
            return "flow_occ_residual"
        if self.channels == ("flow", "speed"):
            return "flow_speed_residual"
        return "qov_residual"

    def train(self, mode: bool = True) -> PhysicsCenter:
        super().train(mode)
        # ``BackboneWrapper.train`` already enforces frozen/eval; reapply after
        # the parent switch so dropout/BN cannot be re-enabled by a later caller.
        self.backbone.set_mode("frozen")
        return self

    def _spatial(self, z: Tensor, graph: PhysicalGraphContext) -> Tensor:
        if self.spatial_context == "none":
            return torch.zeros_like(z)
        matrix = getattr(graph, self.spatial_context)
        return torch.einsum("ij,bjd->bid", matrix, z)

    def forward(
        self,
        inp: PhysicsInput,
        graph: GraphContext,
        physical_graph: PhysicalGraphContext,
        scaler: ScalerStats,
    ) -> CenterOutput:
        if inp.num_nodes != self.num_nodes or physical_graph.num_nodes != self.num_nodes:
            raise PhysicsCenterError(
                f"node count mismatch: center={self.num_nodes}, input={inp.num_nodes}, "
                f"graph={physical_graph.num_nodes}"
            )
        if inp.input_steps != self.in_steps:
            raise PhysicsCenterError(
                f"center expects L={self.in_steps}, got L={inp.input_steps}"
            )

        base = self.backbone.encode_and_predict(inp.base_input, graph)
        if base.base_pred_z.shape[1] != self.out_steps:
            raise PhysicsCenterError(
                f"backbone produced T={base.base_pred_z.shape[1]}, expected {self.out_steps}"
            )
        hidden, _ = self.projector(base.node_hidden)
        qov = self.qov_encoder(inp.traffic_z, inp.feature_valid, self.channel_indices)
        spatial = self._spatial(qov, physical_graph)
        features = torch.cat([hidden, qov, spatial], dim=-1)
        delta = self.head_fc2(
            self.head_drop(self.head_act(self.head_fc1(self.head_norm(features))))
        )
        delta_z = delta.transpose(1, 2).unsqueeze(-1)  # [B, T, N, 1]
        center_z = base.base_pred_z + delta_z
        base_raw = scaler.inverse(base.base_pred_z)
        center_raw = scaler.inverse(center_z)
        return CenterOutput(
            base_pred_z=base.base_pred_z,
            base_pred_raw=base_raw,
            delta_z=delta_z,
            center_pred_z=center_z,
            center_pred_raw=center_raw,
        )

    def trainable_parameter_report(self) -> dict[str, object]:
        groups: dict[str, int] = {}
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            prefix = name.split(".", 1)[0]
            groups[prefix] = groups.get(prefix, 0) + int(parameter.numel())
        return {
            "trainable_groups": groups,
            "trainable_parameters": int(
                sum(p.numel() for p in self.parameters() if p.requires_grad)
            ),
            "all_parameters": int(sum(p.numel() for p in self.parameters())),
            "frozen_backbone_parameters": int(
                sum(p.numel() for p in self.backbone.parameters() if not p.requires_grad)
            ),
        }


__all__ = ["PhysicsCenter", "PhysicsCenterError", "QoVEncoder"]
