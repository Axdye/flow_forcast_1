"""Retrieve–Adapt coefficient distribution and exact shared-dictionary moments."""

from __future__ import annotations

import torch
from torch import nn


class CoefficientDistribution(nn.Module):
    def __init__(
        self,
        input_dim,
        atoms,
        candidates=8,
        hidden=128,
        seed=11,
        anchors=None,
        uniform_weights=False,
    ):
        super().__init__()
        if candidates < 1 or atoms < 1:
            raise ValueError("positive candidates and atoms required")
        self.spec = dict(
            input_dim=input_dim,
            atoms=atoms,
            candidates=candidates,
            hidden=hidden,
            seed=seed,
            uniform_weights=uniform_weights,
        )
        self.k, self.m = candidates, atoms
        self.uniform_weights = uniform_weights
        self.register_buffer("coefficient_mean", torch.zeros(atoms))
        self.register_buffer("coefficient_scale", torch.ones(atoms))
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.mean = nn.Linear(hidden, atoms)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        if candidates > 1:
            self.scale = nn.Linear(hidden, atoms)
            self.weight = nn.Linear(hidden, candidates)
            if anchors is None:
                engine = torch.quasirandom.SobolEngine(atoms, scramble=True, seed=seed)
                anchors = (
                    torch.erfinv((engine.draw(candidates) * 2 - 1).clamp(-0.999, 0.999)) * 2**0.5
                )
            if anchors.shape != (candidates, atoms):
                raise ValueError("anchor shape must be [K,M]")
            self.anchors = nn.Parameter(anchors.float().clone())

    def forward(self, context):
        hidden = self.encoder(context)
        mean = self.mean(hidden)
        if self.k == 1:
            return (self.coefficient_mean + self.coefficient_scale * mean)[:, None], torch.ones(
                (len(mean), 1), device=mean.device
            )
        scale = 0.02 + torch.nn.functional.softplus(self.scale(hidden))
        coefficients = mean[:, None] + scale[:, None] * self.anchors[None]
        if self.uniform_weights:
            weights = torch.full((len(mean), self.k), 1 / self.k, device=mean.device)
        else:
            weights = self.weight(hidden).softmax(-1)
        return self.coefficient_mean + self.coefficient_scale * coefficients, weights


def mixture_moments(center, basis, coefficients, weights, *, variance=True):
    """No [B,K,T,N,1] candidate tensor is built in this deployment path."""
    mean_coeff = torch.einsum("bk,bkm->bm", weights, coefficients)
    mean = center + torch.einsum("bm,bmtnc->btnc", mean_coeff, basis)
    result = {"mean": mean, "mean_coefficients": mean_coeff}
    if variance:
        delta = coefficients - mean_coeff[:, None]
        covariance = torch.einsum("bk,bkm,bkn->bmn", weights, delta, delta)
        flat = basis.flatten(2)
        diagonal = torch.einsum("bmd,bmn,bnd->bd", flat, covariance, flat)
        result.update(
            variance=diagonal.reshape_as(center).clamp_min(0), coefficient_covariance=covariance
        )
    return result


def synthesize_candidates(center, basis, coefficients):
    return center[:, None] + torch.einsum("bkm,bmtnc->bktnc", coefficients, basis)


def energy_score(candidates, weights, target, valid):
    """Weighted finite-support ES using mask-aware RMS trajectory distance."""
    samples = candidates.flatten(2)
    truth, mask = target.flatten(1), valid.flatten(1).to(candidates.dtype)
    count = mask.sum(1)
    active = count > 0

    def norm(delta):
        squared = (delta.square() * mask[:, None]).sum(-1) / count[:, None].clamp_min(1)
        # Exact zero distances must have finite zero gradients.
        return torch.where(squared > 0, squared.clamp_min(1e-12).sqrt(), 0.0)

    first = (weights * norm(samples - truth[:, None])).sum(1)
    second = first.new_zeros(first.shape)
    for k in range(samples.shape[1]):
        second = second + weights[:, k] * (weights * norm(samples - samples[:, k : k + 1])).sum(1)
    score = first - 0.5 * second
    return score[active].mean() if bool(active.any()) else candidates.sum() * 0


@torch.no_grad()
def probabilistic_metrics(candidates, weights, target, valid, *, return_counts=False):
    """CRPS, ES, central coverage/width and WIS for the empirical mixture."""
    x = candidates.flatten(2)
    y, mask = target.flatten(1), valid.flatten(1)
    if not bool(mask.any()):
        result = dict.fromkeys(
            (
                "crps",
                "energy_score",
                "wis",
                "variogram_score_sampled",
                "coverage_50",
                "coverage_80",
                "coverage_90",
                "width_50",
                "width_80",
                "width_90",
            )
        )
        return (result, dict.fromkeys(result, 0)) if return_counts else result
    first = (weights[:, :, None] * (x - y[:, None]).abs()).sum(1)
    pair = torch.zeros_like(first)
    for k in range(x.shape[1]):
        pair += weights[:, k : k + 1] * (weights[:, :, None] * (x - x[:, k : k + 1]).abs()).sum(1)
    result = {
        "crps": float((first - 0.5 * pair)[mask].mean()),
        "energy_score": float(energy_score(candidates, weights, target, valid)),
    }
    ordered, index = x.sort(dim=1)
    cumulative = weights[:, :, None].expand_as(x).gather(1, index).cumsum(1)

    def quantile(q):
        idx = (cumulative < q).sum(1).clamp_max(x.shape[1] - 1)
        return ordered.gather(1, idx[:, None]).squeeze(1)

    wis = 0.5 * (quantile(0.5) - y).abs()
    for alpha in (0.1, 0.2, 0.5):
        lo, hi = quantile(alpha / 2), quantile(1 - alpha / 2)
        interval = hi - lo + 2 / alpha * ((lo - y).clamp_min(0) + (y - hi).clamp_min(0))
        wis += alpha / 2 * interval
        name = str(round((1 - alpha) * 100))
        result["coverage_" + name] = float(((y >= lo) & (y <= hi))[mask].float().mean())
        result["width_" + name] = float((hi - lo)[mask].mean())
    result["wis"] = float((wis / 3.5)[mask].mean())
    # Fixed, deterministic trajectory coordinate pairs; identical for methods.
    i = torch.linspace(0, x.shape[-1] - 1, min(256, x.shape[-1]), device=x.device).long()
    j = (i + max(1, x.shape[-1] // 7)) % x.shape[-1]
    pair_mask = mask[:, i] & mask[:, j]
    expected = (weights[:, :, None] * (x[:, :, i] - x[:, :, j]).abs().sqrt()).sum(1)
    vs = ((y[:, i] - y[:, j]).abs().sqrt() - expected).square()
    result["variogram_score_sampled"] = (
        float(vs[pair_mask].mean()) if bool(pair_mask.any()) else None
    )
    counts = {key: int(mask.sum()) for key in result}
    counts["energy_score"] = int(mask.any(1).sum())
    counts["variogram_score_sampled"] = int(pair_mask.sum())
    return (result, counts) if return_counts else result
