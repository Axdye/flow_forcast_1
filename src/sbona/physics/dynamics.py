"""History-conditioned, bounded traffic-dynamics dictionary.

These are traffic-inspired correction directions, not identified conservation
laws: occupancy is not density and a graph hop has no certified distance unit.
Only the dictionary's *shape* parameters are trained here. Signed amplitudes
remain sample-specific coefficients, with no candidate-specific nonlinearity.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import torch
from torch import Tensor, nn

from sbona.physics.contracts import PhysicalGraphContext, PhysicsInput
from sbona.physics.operators import _last_valid, _recent_slope, _saturate, _step_scale

FAMILIES = ("trend", "neighbor_down", "neighbor_up", "neighbor_ctx", "pressure", "fd_recovery")
DEFAULT_DYNAMICS = ("trend", "neighbor_down", "pressure", "fd_recovery")
RATE_BOUNDS = (0.01, 1.0)  # inverse forecast steps
DELAY_BOUNDS = (0.25, 3.0)  # forecast steps / graph hop, not physical speed


@dataclass(frozen=True)
class DynamicsAtom:
    name: str
    family: str
    rate: float = 0.15
    delay: float = 1.0
    region_weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"unknown dynamics family: {self.family}")
        if self.region_weights is not None and (
            not self.region_weights
            or not all(math.isfinite(v) and 0 <= v <= 1 for v in self.region_weights)
        ):
            raise ValueError("region weights must be finite values in [0,1]")
        for label, value, bounds in (
            ("rate", self.rate, RATE_BOUNDS),
            ("delay", self.delay, DELAY_BOUNDS),
        ):
            if not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
                raise ValueError(f"{label} must be finite and in {bounds}")


@dataclass(frozen=True)
class DynamicsConfig:
    atoms: tuple[DynamicsAtom, ...]
    hops: int = 3
    clip_fraction: float = 0.5
    trend_window: int = 3

    def __post_init__(self) -> None:
        if not self.atoms or len({a.name for a in self.atoms}) != len(self.atoms):
            raise ValueError("dynamics atoms must have nonempty, unique names")
        if self.hops < 1 or self.trend_window < 2 or not 0 < self.clip_fraction <= 1:
            raise ValueError("invalid dynamics hops, trend window or clip fraction")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> DynamicsConfig:
        return cls(**{**payload, "atoms": tuple(DynamicsAtom(**a) for a in payload["atoms"])})


def manual_dynamics(
    count: int = 16, families: tuple[str, ...] = DEFAULT_DYNAMICS
) -> DynamicsConfig:
    """Allocate M columns across mechanisms and logarithmically spaced rates."""
    if count < 1 or not families or len(set(families)) != len(families):
        raise ValueError("positive atom count and unique families required")
    atoms = []
    for i in range(count):
        family = families[i % len(families)]
        scale = i // len(families)
        scales = (count - 1 - i % len(families)) // len(families) + 1
        fraction = (scale + 0.5) / scales
        atoms.append(
            DynamicsAtom(
                name=f"{family}_{scale:02d}",
                family=family,
                rate=0.03 * (0.7 / 0.03) ** fraction,
                delay=0.4 + 2.2 * fraction,
            )
        )
    return DynamicsConfig(tuple(atoms))


def _last_pair(values: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    last, index = _last_valid(values, valid)
    steps = torch.arange(values.shape[1], device=values.device).view(1, -1, 1)
    previous, previous_index = _last_valid(values, valid & (steps < index[:, None]))
    elapsed = (index - previous_index).clamp_min(1).to(values.dtype)
    change = torch.where(previous_index >= 0, (last - previous) / elapsed, 0.0)
    return last, change, index >= 0


def _equilibrium_flow(occupancy: Tensor, graph: PhysicalGraphContext) -> tuple[Tensor, Tensor]:
    """Interpolate train-only empirical q(o); unsupported nodes stay inactive."""
    x, y = graph.fd_occupancy, graph.fd_flow
    if x.shape[1] < 2:
        return torch.zeros_like(occupancy), torch.zeros_like(graph.fd_supported)
    valid = torch.isfinite(x) & torch.isfinite(y)
    count = valid.sum(1)
    supported = graph.fd_supported & (count >= 2)
    ordered, permutation = torch.where(valid, x, float("inf")).sort(1)
    safe_x = torch.where(torch.isfinite(ordered), ordered, 0)
    safe_y = torch.where(valid, y, 0).gather(1, permutation)
    upper = safe_x.gather(1, (count - 1).clamp_min(0)[:, None])
    query = occupancy.T.contiguous().maximum(safe_x[:, :1]).minimum(upper)
    right = torch.searchsorted(ordered.contiguous(), query.contiguous()).clamp_min(1)
    right = right.minimum((count - 1).clamp_min(1)[:, None])
    left = right - 1
    x0, x1 = safe_x.gather(1, left), safe_x.gather(1, right)
    y0, y1 = safe_y.gather(1, left), safe_y.gather(1, right)
    weight = (query - x0) / (x1 - x0).clamp_min(1e-6)
    result = y0 + weight * (y1 - y0)
    return torch.where(supported[:, None], result, 0).T, supported


def dynamics_basis(
    inp: PhysicsInput,
    graph: PhysicalGraphContext,
    config: DynamicsConfig,
    *,
    out_steps: int,
    parameters: Tensor | None = None,
) -> Tensor:
    """Produce shared P(X) [B,M,T,N,1] using history only."""
    if out_steps < 1 or inp.num_nodes != graph.num_nodes:
        raise ValueError("invalid horizon or node count")
    raw = inp.traffic_raw
    if parameters is None:
        parameters = raw.new_tensor([[a.rate, a.delay] for a in config.atoms])
    valid = inp.feature_valid & inp.physical_reliability[..., None]
    q, dq, q_active = _last_pair(raw[..., 0], valid[..., 0])
    occ, _, occ_active = _last_pair(raw[..., 1], valid[..., 1])
    _, do, _ = _last_pair(inp.traffic_z[..., 1], valid[..., 1])
    _, dv, v_active = _last_pair(inp.traffic_z[..., 2], valid[..., 2])
    slope = _recent_slope(raw[..., 0], valid[..., 0], config.trend_window)
    limit = _step_scale(graph, config.clip_fraction).view(1, -1)
    t = torch.arange(out_steps, device=raw.device, dtype=raw.dtype).view(1, -1, 1)
    equilibrium, fd_active = _equilibrium_flow(occ, graph)
    propagated: dict[str, list[Tensor]] = {}
    for family in {a.family for a in config.atoms if a.family.startswith("neighbor_")}:
        matrix = getattr(graph, "P_" + family.removeprefix("neighbor_"))
        state = dq
        propagated[family] = []
        for _ in range(config.hops):
            state = torch.einsum("ij,bj->bi", matrix, state)
            propagated[family].append(_saturate(state, limit))

    atoms = []
    for i, atom in enumerate(config.atoms):
        rate, delay = parameters[i]
        decay = torch.exp(-rate * t)
        active = q_active
        if atom.family == "trend":
            direction = _saturate(slope, limit)
            value = direction[:, None] * (t + 1) * decay
        elif atom.family.startswith("neighbor_"):
            value = torch.zeros_like(q[:, None] * t)
            for hop, direction in enumerate(propagated[atom.family], start=1):
                arrival = delay * hop
                # Smooth delayed impulse; delay and decay both affect shape.
                envelope = torch.exp(-0.5 * (t - arrival).square())
                envelope = envelope * torch.exp(-rate * torch.relu(t - arrival))
                value = value + direction[:, None] * envelope / config.hops
        elif atom.family == "pressure":
            # Dimensionless pressure proxy converted to raw-flow scale.
            pressure = do.clamp_min(0) * (-dv).clamp_min(0)
            value = (-limit * torch.tanh(pressure))[:, None] * decay
            active = q_active & occ_active & v_active
        else:  # empirical FD relaxation, not a density-based CTM law
            gap = torch.where(fd_active[None], equilibrium - q, 0.0)
            value = _saturate(gap, limit)[:, None] * (1 - torch.exp(-rate * (t + 1)))
            active = q_active & occ_active & fd_active[None]
        if atom.region_weights is not None:
            if len(atom.region_weights) != inp.num_nodes:
                raise ValueError("region weight node order/size mismatch")
            value = value * raw.new_tensor(atom.region_weights)[None, None]
        atoms.append((value * active[:, None]).unsqueeze(-1))
    return torch.stack(atoms, dim=1)


class BoundedDynamics(nn.Module):
    """Learn bounded decay/recovery rates and graph-hop delays, not amplitudes."""

    def __init__(self, config: DynamicsConfig) -> None:
        super().__init__()
        self.config = config
        initial = torch.tensor([[a.rate, a.delay] for a in config.atoms])
        self.register_buffer("low", torch.tensor([RATE_BOUNDS[0], DELAY_BOUNDS[0]]))
        self.register_buffer("high", torch.tensor([RATE_BOUNDS[1], DELAY_BOUNDS[1]]))
        fraction = ((initial - self.low) / (self.high - self.low)).clamp(1e-5, 1 - 1e-5)
        self.raw = nn.Parameter(torch.logit(fraction))

    def values(self) -> Tensor:
        return self.low + (self.high - self.low) * self.raw.sigmoid()

    def forward(self, inp: PhysicsInput, graph: PhysicalGraphContext, *, out_steps: int) -> Tensor:
        return dynamics_basis(
            inp, graph, self.config, out_steps=out_steps, parameters=self.values()
        )

    def export(self) -> DynamicsConfig:
        values = self.values().detach().cpu().tolist()
        return replace(
            self.config,
            atoms=tuple(
                replace(atom, rate=values[i][0], delay=values[i][1])
                for i, atom in enumerate(self.config.atoms)
            ),
        )
