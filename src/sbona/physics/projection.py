"""Masked ridge projection of residuals on a fixed atom basis.

For each sample we solve

.. math::

    a^* = \\arg\\min_a \\|W^{1/2}(e - P a)\\|^2 + \\lambda \\|a\\|^2

where ``P`` is ``[M, D]``, ``e`` is the residual template, ``W`` the target
validity mask, and columns are normalised on their valid support before the
solve.  The raw-scale coefficient is recovered by dividing by that norm, so a
tiny inactive column can never be inflated into noise.

No explicit inverse is used.  Rank-deficient systems are handled by a Cholesky
attempt followed by a least-squares fallback, and the diagnostics record the
condition number, rank, active atom count and fallback usage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from sbona.physics.operators import AtomBank

NORM_EPS = 1e-12


class ProjectionError(ValueError):
    """Raised for invalid projection tensors."""


@dataclass(frozen=True)
class ProjectionResult:
    coefficients: Tensor  # [B, M], raw-scale signed coefficients
    reconstruction: Tensor  # [B, T, N, 1]
    norms: Tensor  # [B, M], valid-support atom norms
    active: Tensor  # bool [B, M]
    diagnostics: dict[str, Any]

    def __post_init__(self) -> None:
        if self.coefficients.dim() != 2:
            raise ProjectionError("coefficients must be [B, M]")
        if self.reconstruction.dim() != 4:
            raise ProjectionError("reconstruction must be [B, T, N, 1]")
        if self.norms.shape != self.coefficients.shape:
            raise ProjectionError("norms must match coefficients")
        if self.active.shape != self.coefficients.shape:
            raise ProjectionError("active mask must match coefficients")


def _validate(basis: Tensor, residual: Tensor, valid: Tensor) -> None:
    if basis.dim() != 5:
        raise ProjectionError(f"basis must be [B, M, T, N, 1], got {tuple(basis.shape)}")
    if residual.shape != basis.shape[0:1] + basis.shape[2:]:
        raise ProjectionError(f"residual shape {tuple(residual.shape)} must be [B, T, N, 1]")
    if residual.shape != valid.shape:
        raise ProjectionError("residual and valid shapes must match")
    if residual.dtype != basis.dtype:
        raise ProjectionError("basis and residual dtypes must match")


def masked_ridge(
    basis: Tensor,
    residual: Tensor,
    valid: Tensor,
    *,
    ridge: float = 1e-6,
    normalize: bool = True,
    compute_diagnostics: bool = True,
) -> ProjectionResult:
    """Solve the masked ridge problem for every sample in the batch."""
    _validate(basis, residual, valid)
    if ridge < 0:
        raise ProjectionError("ridge must be >= 0")
    batch, count = basis.shape[0], basis.shape[1]
    nodes = basis.shape[3]
    flat_basis = basis.reshape(batch, count, -1).to(torch.float64)
    flat_residual = residual.reshape(batch, -1).to(torch.float64)
    flat_valid = valid.reshape(batch, -1).to(torch.float64)

    if normalize:
        squared_norms = (flat_basis**2 * flat_valid.unsqueeze(1)).sum(dim=2)
        # sqrt'(0) is infinite: a later where() does not prevent NaN gradients
        # through an inactive pressure/unsupported FD atom.
        norms = torch.where(
            squared_norms > NORM_EPS**2,
            squared_norms.clamp_min(NORM_EPS**2).sqrt(),
            torch.zeros_like(squared_norms),
        )
    else:
        norms = torch.ones((batch, count), dtype=torch.float64, device=basis.device)
    active = norms > NORM_EPS
    safe_norms = torch.where(active, norms, torch.ones_like(norms))
    if normalize:
        design = flat_basis / safe_norms.unsqueeze(2)
    else:
        design = flat_basis
    design = torch.where(active.unsqueeze(2), design, torch.zeros_like(design))

    weight = flat_valid.unsqueeze(1)  # [B, 1, D]
    gram = torch.einsum("bmd,bnd->bmn", design * weight, design)
    diagonal = torch.eye(count, dtype=torch.float64, device=basis.device).unsqueeze(0)
    gram = gram + float(ridge) * diagonal
    rhs = torch.einsum("bmd,bd->bm", design * weight, flat_residual)

    solutions = torch.zeros((batch, count), dtype=torch.float64, device=basis.device)
    fallback = torch.zeros((batch,), dtype=torch.bool, device=basis.device)
    ranks = torch.zeros((batch,), dtype=torch.int64, device=basis.device)
    conditions = torch.full((batch,), float("nan"), dtype=torch.float64, device=basis.device)

    for index in range(batch):
        if not bool(active[index].any()):
            continue
        matrix = gram[index]
        vector = rhs[index]
        try:
            factor = torch.linalg.cholesky(matrix)
            solution = torch.cholesky_solve(vector.unsqueeze(1), factor).squeeze(1)
        except RuntimeError:
            fallback[index] = True
            solution = torch.linalg.lstsq(matrix, vector.unsqueeze(1)).solution.squeeze(1)
        solutions[index] = solution
        if compute_diagnostics:
            # Ridge makes its system full rank even when P has duplicate
            # directions. Diagnose the UNREGULARISED active Gram instead.
            geometry = (matrix - float(ridge) * diagonal[0]).detach()
            geometry = geometry[active[index]][:, active[index]]
            ranks[index] = int(torch.linalg.matrix_rank(geometry).item())
            try:
                conditions[index] = float(torch.linalg.cond(geometry).item())
            except RuntimeError:
                conditions[index] = float("inf")

    solutions = torch.where(active, solutions, torch.zeros_like(solutions))
    coefficients_raw = solutions / safe_norms
    coefficients_raw = torch.where(active, coefficients_raw, torch.zeros_like(coefficients_raw))
    reconstruction = torch.einsum("bm,bmtn->btn", coefficients_raw.float(), basis[..., 0])
    reconstruction = reconstruction.unsqueeze(-1).to(residual.dtype)

    observed_conditions = conditions[~torch.isnan(conditions)]
    safe_conditions = observed_conditions.clamp_max(1e30)
    diagnostics = {
        "geometry": "unregularized_active_gram",
        "computed": compute_diagnostics,
        "condition_cap": 1e30,
        "ridge": float(ridge),
        "normalized": bool(normalize),
        "rank_mean": float(ranks.float().mean().item()) if batch else 0.0,
        "rank_min": int(ranks.min().item()) if batch else 0,
        "rank_max": int(ranks.max().item()) if batch else 0,
        "condition_median": (
            float(safe_conditions.median().item()) if safe_conditions.numel() else None
        ),
        "condition_max": (float(safe_conditions.max().item()) if safe_conditions.numel() else None),
        "active_mean": float(active.float().sum(dim=1).mean().item()) if batch else 0.0,
        "fallback_samples": int(fallback.sum().item()),
        "samples": int(batch),
        "atoms": int(count),
        "nodes": int(nodes),
    }
    return ProjectionResult(
        coefficients=coefficients_raw.to(residual.dtype),
        reconstruction=reconstruction,
        norms=norms.to(residual.dtype),
        active=active,
        diagnostics=diagnostics,
    )


def projection_error(
    reconstruction: Tensor,
    residual: Tensor,
    valid: Tensor,
) -> dict[str, Any]:
    """Raw-scale MAE/RMSE of ``reconstruction - residual`` on valid elements."""
    if reconstruction.shape != residual.shape or residual.shape != valid.shape:
        raise ProjectionError("reconstruction residual valid shapes must match")
    mask = valid.to(torch.float64)
    count = float(mask.sum().item())
    if count == 0:
        return {"mae": None, "rmse": None, "count": 0}
    difference = (reconstruction.to(torch.float64) - residual.to(torch.float64)) * mask
    abs_sum = float(difference.abs().sum().item())
    sq_sum = float((difference**2).sum().item())
    return {
        "mae": abs_sum / count,
        "rmse": float(np.sqrt(sq_sum / count)),
        "count": int(count),
    }


def project_atom_bank(
    bank: AtomBank,
    residual: Tensor,
    valid: Tensor,
    *,
    ridge: float = 1e-6,
) -> ProjectionResult:
    """Convenience wrapper that also checks atom/batch alignment."""
    if bank.basis.shape[0] != residual.shape[0]:
        raise ProjectionError("atom bank and residual batch sizes differ")
    return masked_ridge(bank.basis, residual, valid, ridge=ridge)


def coefficient_energy(
    coefficients: Tensor,
    norms: Tensor,
    active: Tensor,
) -> dict[str, Any]:
    """Signed coefficient summary used by dictionary reports."""
    if coefficients.shape != norms.shape or coefficients.shape != active.shape:
        raise ProjectionError("coefficient/norm/active shapes must match")
    values = coefficients.detach().float().cpu()
    mask = active.detach().cpu()
    magnitudes = values.abs()
    return {
        "mean_abs": float(magnitudes.mean().item()) if values.numel() else None,
        "max_abs": float(magnitudes.max().item()) if values.numel() else None,
        "positive_fraction": float((values > 0).float().mean().item()) if values.numel() else None,
        "negative_fraction": float((values < 0).float().mean().item()) if values.numel() else None,
        "active_fraction": float(mask.float().mean().item()) if mask.numel() else None,
    }


__all__ = [
    "NORM_EPS",
    "ProjectionError",
    "ProjectionResult",
    "masked_ridge",
    "project_atom_bank",
    "projection_error",
    "coefficient_energy",
]
