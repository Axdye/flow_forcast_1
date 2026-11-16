"""Interpretable flow-scale atoms used by the physics dictionary.

Every atom is a correction *template* in the legacy flow scale, ``[B, M, T, N,
1]``.  It is a function of history only: q/o/v history, the directed graph, the
train-time fundamental-diagram tables and an optional train-only phase profile.
No target, residual or future q/o/v value can enter this module.

Two definitions are supported:

``direct``
    The atom is the correction template itself at ``strength``.
``difference``
    The atom is ``F(X; eta) - F(X; eta_ref)``.  For the linear trend/neighbour
    families the two definitions coincide; for saturating families (pressure,
    capacity recovery) they do not.  The definition is recorded in the report
    so the two cannot be mixed silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from sbona.physics.contracts import PhysicalGraphContext, PhysicsInput

ATOM_FAMILIES: tuple[str, ...] = (
    "trend",
    "trend_slow",
    "neighbor_ctx",
    "neighbor_down",
    "neighbor_up",
    "pressure",
    "capacity_recovery",
    "period_profile",
)
DEFAULT_FAMILIES: tuple[str, ...] = (
    "trend",
    "neighbor_ctx",
    "pressure",
    "capacity_recovery",
)


class OperatorError(ValueError):
    """Raised for an invalid atom request or an unusable graph table."""


@dataclass(frozen=True)
class OperatorConfig:
    """Configuration of the fixed physics atom bank."""

    families: tuple[str, ...] = DEFAULT_FAMILIES
    definition: str = "direct"
    strength: float = 1.0
    eta_reference: float = 0.0
    clip_fraction: float = 0.5
    trend_window: int = 3
    use_reliability: bool = True
    extra: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.families:
            raise OperatorError("at least one atom family is required")
        unknown = [name for name in self.families if name not in ATOM_FAMILIES]
        if unknown:
            raise OperatorError(f"unknown atom families: {unknown}")
        if len(set(self.families)) != len(self.families):
            raise OperatorError("atom families must not repeat")
        if self.definition not in ("direct", "difference"):
            raise OperatorError("definition must be 'direct' or 'difference'")
        if self.strength < 0 or self.eta_reference < 0:
            raise OperatorError("strength and eta_reference must be >= 0")
        if not (0.0 < self.clip_fraction <= 1.0):
            raise OperatorError("clip_fraction must be in (0, 1]")
        if self.trend_window < 2:
            raise OperatorError("trend_window must be >= 2")

    def to_dict(self) -> dict[str, object]:
        return {
            "families": list(self.families),
            "definition": self.definition,
            "strength": float(self.strength),
            "eta_reference": float(self.eta_reference),
            "clip_fraction": float(self.clip_fraction),
            "trend_window": int(self.trend_window),
            "use_reliability": bool(self.use_reliability),
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class AtomBank:
    """``basis`` is ``[B, M, T, N, 1]``; one shared channel (flow)."""

    basis: Tensor
    names: tuple[str, ...]
    activity: Tensor  # bool [B, M]
    definition: str
    strength: float

    def __post_init__(self) -> None:
        if self.basis.dim() != 5:
            raise OperatorError(
                f"atom basis must be [B, M, T, N, 1], got {tuple(self.basis.shape)}"
            )
        batch, count = self.basis.shape[0], self.basis.shape[1]
        if len(self.names) != count:
            raise OperatorError("atom name count must match M")
        if self.activity.shape != (batch, count):
            raise OperatorError("activity must be [B, M]")

    @property
    def count(self) -> int:
        return int(self.basis.shape[1])

    def metadata(self) -> dict[str, object]:
        return {
            "families": list(self.names),
            "count": self.count,
            "definition": self.definition,
            "strength": float(self.strength),
            "activity_rate": float(self.activity.float().mean()) if self.count else 0.0,
        }


def _last_valid(values: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Return the last valid value and its index; all-invalid -> 0 / -1."""
    length = values.shape[1]
    index = torch.arange(length, device=values.device).view(1, length, 1)
    masked_index = torch.where(valid, index, torch.full_like(index, -1))
    last_index = masked_index.max(dim=1).values  # [B, N]
    safe_index = last_index.clamp_min(0)
    gathered = values.gather(1, safe_index.unsqueeze(1)).squeeze(1)
    gathered = torch.where(last_index >= 0, gathered, torch.zeros_like(gathered))
    return gathered, last_index


def _step_scale(graph: PhysicalGraphContext, clip_fraction: float) -> Tensor:
    scale = graph.fd_train_q995.float().clone()
    finite = torch.isfinite(scale) & (scale > 0)
    if not bool(finite.any()):
        scale = torch.ones_like(scale)
    else:
        fallback = torch.nanmedian(scale[finite])
        scale = torch.where(finite, scale, fallback)
    return scale * float(clip_fraction)


def _recent_slope(values: Tensor, valid: Tensor, window: int) -> Tensor:
    """Per-node least-squares slope over the last ``window`` steps."""
    length = values.shape[1]
    span = min(int(window), length)
    values = values[:, length - span :]
    valid = valid[:, length - span :]
    steps = torch.arange(span, device=values.device, dtype=values.dtype)
    steps = steps - steps.mean()
    weights = valid.to(values.dtype)
    x = values * weights
    count = weights.sum(dim=1).clamp_min(1.0)
    mean_x = x.sum(dim=1) / count
    numerator = ((x - mean_x.unsqueeze(1)) * steps.view(1, span, 1) * weights).sum(dim=1)
    mean_step = (steps.view(1, span, 1) * weights).sum(dim=1) / count
    centered = steps.view(1, span, 1) - mean_step.unsqueeze(1)
    denominator = (centered.square() * weights).sum(dim=1).clamp_min(1e-6)
    return numerator / denominator


def _decay(out_steps: int, rate: float, device: torch.device, dtype: torch.dtype) -> Tensor:
    steps = torch.arange(1, out_steps + 1, device=device, dtype=dtype)
    return torch.exp(-float(rate) * (steps - 1.0))


def _saturate(values: Tensor, limit: Tensor) -> Tensor:
    limit = limit.clamp_min(1e-6)
    return torch.tanh(values / limit) * limit


def _shift_prev(values: Tensor) -> Tensor:
    if values.shape[1] <= 1:
        return torch.zeros_like(values)
    return torch.cat([torch.zeros_like(values[:, :1]), values[:, :-1]], dim=1)


def _active_reliability(inp: PhysicsInput) -> Tensor:
    return inp.physical_reliability


def _build_once(
    inp: PhysicsInput,
    graph: PhysicalGraphContext,
    *,
    out_steps: int,
    config: OperatorConfig,
    strength: float,
    steps_per_day: int,
    phase_profile: Tensor | None,
) -> tuple[list[Tensor], list[str]]:
    raw = inp.traffic_raw[..., 0]  # [B, L, N]
    flow_valid = inp.feature_valid[..., 0]
    occupancy_z = inp.traffic_z[..., 1]
    speed_z = inp.traffic_z[..., 2]
    occupancy_valid = inp.feature_valid[..., 1]
    speed_valid = inp.feature_valid[..., 2]
    reliability = _active_reliability(inp)
    if config.use_reliability:
        flow_valid = flow_valid & reliability
        occupancy_valid = occupancy_valid & reliability
        speed_valid = speed_valid & reliability

    device = raw.device
    dtype = raw.dtype
    batch, length, nodes = raw.shape
    if out_steps < 1:
        raise OperatorError("out_steps must be >= 1")

    scale = _step_scale(graph, config.clip_fraction)
    limit = scale.view(1, nodes)
    fast = _decay(out_steps, 0.35, device, dtype).view(1, out_steps, 1)
    slow = _decay(out_steps, 0.08, device, dtype).view(1, out_steps, 1)

    last_flow, last_index = _last_valid(raw, flow_valid)
    prev_flow, _ = _last_valid(_shift_prev(raw), _shift_prev(flow_valid))
    last_occ, _ = _last_valid(occupancy_z, occupancy_valid)
    prev_occ, _ = _last_valid(_shift_prev(occupancy_z), _shift_prev(occupancy_valid))
    last_speed, _ = _last_valid(speed_z, speed_valid)
    prev_speed, _ = _last_valid(_shift_prev(speed_z), _shift_prev(speed_valid))
    slope = _recent_slope(raw, flow_valid, config.trend_window)  # [B, N]
    active = last_index >= 0  # [B, N]
    mask = active.to(dtype).view(batch, 1, nodes, 1)

    atoms: list[Tensor] = []
    names: list[str] = []

    def add(name: str, template: Tensor) -> None:
        if template.dim() != 3:
            raise OperatorError(f"atom {name} must be [B, T, N]")
        atoms.append((template.unsqueeze(-1) * mask).to(dtype))
        names.append(name)

    for family in config.families:
        if family == "trend":
            increment = _saturate(slope * strength, limit)
            add(family, increment.unsqueeze(1) * fast)
            add(f"{family}_ramp", increment.unsqueeze(1) * slow)
        elif family == "trend_slow":
            increment = _saturate(slope * 0.5 * strength, limit)
            add(family, increment.unsqueeze(1) * slow)
        elif family in ("neighbor_ctx", "neighbor_down", "neighbor_up"):
            matrix = {
                "neighbor_ctx": graph.P_ctx,
                "neighbor_down": graph.P_down,
                "neighbor_up": graph.P_up,
            }[family].to(device=device, dtype=dtype)
            change = (last_flow - prev_flow).unsqueeze(-1)
            direction = torch.einsum("ij,bjd->bid", matrix, change).squeeze(-1)
            increment = _saturate(direction * strength, limit)
            add(family, increment.unsqueeze(1) * fast)
        elif family == "pressure":
            d_occ = (last_occ - prev_occ).clamp_min(0.0)
            d_speed = (prev_speed - last_speed).clamp_min(0.0)
            pressure = d_occ * d_speed
            decrement = -_saturate(pressure * strength, limit)
            add(family, decrement.unsqueeze(1) * fast)
        elif family == "capacity_recovery":
            capacity = graph.fd_capacity.float().to(device=device).view(1, nodes)
            supported = graph.fd_supported.to(device=device).view(1, nodes)
            gap = ((capacity - last_flow) / capacity.clamp_min(1e-6)).clamp(0.0, 1.0)
            gap = torch.where(supported, gap, torch.zeros_like(gap))
            recovery = _saturate(gap * scale.view(1, nodes) * strength, limit)
            add(family, recovery.unsqueeze(1) * slow)
        elif family == "period_profile":
            if phase_profile is None:
                raise OperatorError("period_profile atom requires a train-only phase profile")
            profile = phase_profile.to(device=device, dtype=dtype)
            if profile.shape != (steps_per_day, nodes):
                raise OperatorError(
                    f"phase profile must be [{steps_per_day}, {nodes}], got {tuple(profile.shape)}"
                )
            last_phase = inp.relative_phase[:, -1]  # [B]
            offsets = torch.arange(1, out_steps + 1, device=device)
            future = (last_phase.unsqueeze(1) + offsets.unsqueeze(0)) % int(steps_per_day)
            predicted = profile[future]  # [B, T, N]
            baseline = profile[last_phase].unsqueeze(1)  # [B, 1, N]
            add(family, (predicted - baseline) * strength)
        else:  # pragma: no cover - guarded by OperatorConfig
            raise OperatorError(f"unsupported atom family {family!r}")
    return atoms, names


def build_atom_bank(
    inp: PhysicsInput,
    graph: PhysicalGraphContext,
    *,
    out_steps: int,
    config: OperatorConfig | None = None,
    steps_per_day: int = 288,
    phase_profile: Tensor | None = None,
) -> AtomBank:
    """Construct every configured atom for a collated batch."""
    config = config or OperatorConfig()
    if out_steps < 1:
        raise OperatorError("out_steps must be >= 1")
    if inp.num_nodes != graph.num_nodes:
        raise OperatorError("input node count differs from the physical graph")

    atoms, names = _build_once(
        inp,
        graph,
        out_steps=out_steps,
        config=config,
        strength=float(config.strength),
        steps_per_day=steps_per_day,
        phase_profile=phase_profile,
    )
    if config.definition == "difference" and config.eta_reference > 0.0:
        reference, _ = _build_once(
            inp,
            graph,
            out_steps=out_steps,
            config=config,
            strength=float(config.eta_reference),
            steps_per_day=steps_per_day,
            phase_profile=phase_profile,
        )
        atoms = [atom - ref for atom, ref in zip(atoms, reference, strict=True)]
    if not atoms:
        raise OperatorError("no atoms were built")
    basis = torch.stack(atoms, dim=1)
    activity = basis.abs().sum(dim=(2, 3, 4)) > 0
    return AtomBank(
        basis=basis,
        names=tuple(names),
        activity=activity,
        definition=config.definition,
        strength=float(config.strength),
    )


def phase_profile_from_bundle(bundle: object, split: str = "train") -> Tensor:
    """Train-only per-phase mean flow ``[steps_per_day, N]``.

    Only rows belonging to ``split`` are read; the table is a dictionary
    constant, never a future target.
    """
    import numpy as np

    if split != "train":
        raise OperatorError("phase profile fitting is train-only")
    steps = int(bundle.steps_per_day)
    lo, hi = bundle.manifest["splits"][split]
    flow = np.asarray(bundle.flow[lo:hi], dtype=np.float32)
    valid = np.asarray(bundle.flow_valid[lo:hi], dtype=bool)
    phase = np.arange(lo, hi, dtype=np.int64) % steps
    nodes = flow.shape[1]
    sums = np.zeros((steps, nodes), dtype=np.float64)
    counts = np.zeros((steps, nodes), dtype=np.float64)
    np.add.at(sums, phase, np.where(valid, flow, 0.0))
    np.add.at(counts, phase, valid.astype(np.float64))
    global_mean = float(flow[valid].sum() / max(int(valid.sum()), 1)) if bool(valid.any()) else 0.0
    profile = np.divide(
        sums,
        counts,
        out=np.full_like(sums, global_mean),
        where=counts > 0,
    )
    return torch.from_numpy(profile.astype(np.float32))


def atom_count(config: OperatorConfig) -> int:
    """Number of atoms a config expands to."""
    return sum(2 if family == "trend" else 1 for family in config.families)


def default_atom_names(config: OperatorConfig) -> tuple[str, ...]:
    names: list[str] = []
    for family in config.families:
        if family == "trend":
            names.extend([family, f"{family}_ramp"])
        else:
            names.append(family)
    return tuple(names)


def clip_limits(graph: PhysicalGraphContext, fraction: float) -> Tensor:
    """Public helper used by reports to describe atom clipping."""
    return _step_scale(graph, fraction)


__all__ = [
    "ATOM_FAMILIES",
    "DEFAULT_FAMILIES",
    "OperatorError",
    "OperatorConfig",
    "AtomBank",
    "build_atom_bank",
    "phase_profile_from_bundle",
    "atom_count",
    "default_atom_names",
    "clip_limits",
]
