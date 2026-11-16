"""Fixed/learned dictionaries in the flow-residual scale.

A dictionary is one of:

* ``physics`` - atoms from :mod:`sbona.physics.operators` (input-dependent);
* ``pca`` / ``random`` / ``learned`` / ``cluster`` - static ``[M, T, N, 1]``
  templates shared by every sample;
* ``hybrid`` - physics atoms concatenated with static templates.

``basis_for`` always returns ``[B, M, T, N, 1]`` so projection, clustering and
coefficient prediction share a single contract.  Templates are stored with
their raw scale; per-sample normalisation happens in the projection solver, not
here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from sbona.physics.dynamics import DynamicsConfig, dynamics_basis
from sbona.physics.operators import (
    AtomBank,
    OperatorConfig,
    build_atom_bank,
)

DICTIONARY_SCHEMA = "physics_dictionary_v1"
DICTIONARY_FILE = "dictionary.npz"
DICTIONARY_METADATA = "dictionary.json"
DICTIONARY_KINDS = (
    "physics",
    "pca",
    "random",
    "learned",
    "cluster",
    "hybrid",
)


class DictionaryError(ValueError):
    """Raised for an invalid dictionary definition or artifact."""


@dataclass
class Dictionary:
    """Static templates plus an optional input-dependent physics bank."""

    kind: str
    names: tuple[str, ...]
    templates: Tensor | None = None  # [M, T, N, 1]
    physics: OperatorConfig | None = None
    phase_profile: Tensor | None = None
    seed: int = 11
    metadata: dict[str, Any] = field(default_factory=dict)
    dynamics: DynamicsConfig | None = None

    def __post_init__(self) -> None:
        if self.kind not in DICTIONARY_KINDS:
            raise DictionaryError(f"unknown dictionary kind {self.kind!r}")
        if self.physics is not None and self.dynamics is not None:
            raise DictionaryError("choose legacy operators or bounded dynamics, not both")
        if self.kind == "physics" and self.physics is None and self.dynamics is None:
            raise DictionaryError("physics dictionary requires operators or dynamics")
        if self.kind in ("pca", "random", "learned", "cluster") and self.templates is None:
            raise DictionaryError(f"{self.kind} dictionary requires templates")
        if self.kind == "hybrid" and (
            self.templates is None or (self.physics is None and self.dynamics is None)
        ):
            raise DictionaryError("hybrid dictionary needs physics atoms and templates")
        if self.templates is not None:
            if self.templates.dim() != 4 or self.templates.shape[-1] != 1:
                raise DictionaryError("templates must be [M, T, N, 1]")
        if not self.names:
            raise DictionaryError("dictionary must declare atom names")
        if len(self.names) != self.count:
            raise DictionaryError(
                f"dictionary declares {len(self.names)} names but expands to {self.count} atoms"
            )
        if self.phase_profile is not None and self.phase_profile.dim() != 2:
            raise DictionaryError("phase profile must be [steps_per_day, N]")

    @property
    def static_count(self) -> int:
        return 0 if self.templates is None else int(self.templates.shape[0])

    @property
    def physics_count(self) -> int:
        if self.dynamics is not None:
            return len(self.dynamics.atoms)
        if self.physics is None:
            return 0
        return sum(2 if family == "trend" else 1 for family in self.physics.families)

    @property
    def count(self) -> int:
        return self.static_count + self.physics_count

    def identity(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": DICTIONARY_SCHEMA,
            "kind": self.kind,
            "names": list(self.names),
            "count": self.count,
            "static_count": self.static_count,
            "physics_count": self.physics_count,
            "seed": int(self.seed),
            "metadata": self.metadata,
        }
        if self.templates is not None:
            payload["templates_hash"] = _tensor_hash(self.templates)
        if self.phase_profile is not None:
            payload["phase_profile_hash"] = _tensor_hash(self.phase_profile)
        if self.physics is not None:
            payload["physics_config"] = self.physics.to_dict()
        if self.dynamics is not None:
            payload["dynamics_config"] = self.dynamics.to_dict()
        return payload

    def basis_for(
        self,
        inp: Any,
        graph: Any,
        *,
        out_steps: int,
        steps_per_day: int = 288,
    ) -> Tensor:
        """Return ``[B, M, T, N, 1]`` for this batch."""
        batch = inp.traffic_raw.shape[0]
        nodes = inp.traffic_raw.shape[2]
        parts: list[Tensor] = []
        if self.dynamics is not None:
            parts.append(dynamics_basis(inp, graph, self.dynamics, out_steps=out_steps))
        if self.physics is not None:
            bank: AtomBank = build_atom_bank(
                inp,
                graph,
                out_steps=out_steps,
                config=self.physics,
                steps_per_day=steps_per_day,
                phase_profile=self.phase_profile,
            )
            parts.append(bank.basis)
        if self.templates is not None:
            template = self.templates.to(device=inp.traffic_raw.device, dtype=inp.traffic_raw.dtype)
            if template.shape[1] != out_steps or template.shape[2] != nodes:
                raise DictionaryError(
                    f"template shape {tuple(template.shape[1:])} is incompatible with "
                    f"T={out_steps}, N={nodes}"
                )
            parts.append(template.unsqueeze(0).expand(batch, -1, -1, -1, -1))
        if not parts:
            raise DictionaryError("dictionary produced no basis")
        return torch.cat(parts, dim=1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "names": list(self.names),
            "seed": int(self.seed),
            "metadata": dict(self.metadata),
            "physics": None if self.physics is None else self.physics.to_dict(),
            "dynamics": None if self.dynamics is None else self.dynamics.to_dict(),
            "shape": None if self.templates is None else list(self.templates.shape),
        }

    def save(self, folder: str | Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        if self.templates is not None:
            arrays["templates"] = self.templates.detach().cpu().numpy().astype(np.float32)
        if self.phase_profile is not None:
            arrays["phase_profile"] = self.phase_profile.detach().cpu().numpy().astype(np.float32)
        if arrays:
            np.savez_compressed(folder / DICTIONARY_FILE, **arrays)
        document = {
            "schema_version": DICTIONARY_SCHEMA,
            "created_at": _now(),
            "definition": self.to_dict(),
            "identity": self.identity(),
        }
        (folder / DICTIONARY_METADATA).write_text(
            json.dumps(document, indent=2, sort_keys=True), encoding="utf-8"
        )
        return folder

    @classmethod
    def load(cls, folder: str | Path) -> Dictionary:
        folder = Path(folder)
        metadata_path = folder / DICTIONARY_METADATA
        if not metadata_path.is_file():
            raise DictionaryError(f"dictionary metadata not found: {metadata_path}")
        document = json.loads(metadata_path.read_text(encoding="utf-8"))
        if document.get("schema_version") != DICTIONARY_SCHEMA:
            raise DictionaryError("unsupported dictionary schema")
        definition = document.get("definition", {})
        arrays_path = folder / DICTIONARY_FILE
        arrays: dict[str, np.ndarray] = {}
        if arrays_path.is_file():
            with np.load(arrays_path, allow_pickle=False) as archive:
                arrays = {name: np.asarray(archive[name]) for name in archive.files}
        templates = torch.from_numpy(arrays["templates"]) if "templates" in arrays else None
        phase_profile = (
            torch.from_numpy(arrays["phase_profile"]) if "phase_profile" in arrays else None
        )
        physics_payload = definition.get("physics")
        physics = None
        if physics_payload is not None:
            physics = OperatorConfig(
                families=tuple(physics_payload["families"]),
                definition=str(physics_payload["definition"]),
                strength=float(physics_payload["strength"]),
                eta_reference=float(physics_payload["eta_reference"]),
                clip_fraction=float(physics_payload["clip_fraction"]),
                trend_window=int(physics_payload["trend_window"]),
                use_reliability=bool(physics_payload["use_reliability"]),
                extra=dict(physics_payload.get("extra", {})),
            )
        dictionary = cls(
            kind=str(definition["kind"]),
            names=tuple(definition["names"]),
            templates=templates,
            physics=physics,
            phase_profile=phase_profile,
            seed=int(definition.get("seed", 11)),
            metadata=dict(definition.get("metadata", {})),
            dynamics=(
                DynamicsConfig.from_dict(definition["dynamics"])
                if definition.get("dynamics") is not None
                else None
            ),
        )
        # JSON-normalise tuples; never accept modified parameters/templates under
        # an old identity (coefficient/memory artifacts depend on this identity).
        identity = json.loads(json.dumps(dictionary.identity()))
        if identity != document.get("identity"):
            raise DictionaryError("dictionary identity mismatch")
        return dictionary


def _tensor_hash(tensor: Tensor) -> str:
    array = np.ascontiguousarray(tensor.detach().cpu().numpy().astype(np.float32))
    digest = hashlib.sha256()
    digest.update(str(list(array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def physics_dictionary(
    config: OperatorConfig | None = None,
    *,
    phase_profile: Tensor | None = None,
    names: tuple[str, ...] | None = None,
) -> Dictionary:
    config = config or OperatorConfig()
    if names is None:
        names_list: list[str] = []
        for family in config.families:
            if family == "trend":
                names_list.extend([family, f"{family}_ramp"])
            else:
                names_list.append(family)
        names = tuple(names_list)
    return Dictionary(
        kind="physics",
        names=names,
        physics=config,
        phase_profile=phase_profile,
        metadata={"source": "operators"},
    )


def template_dictionary(
    templates: Tensor,
    *,
    kind: str = "cluster",
    names: tuple[str, ...] | None = None,
    seed: int = 11,
    metadata: dict[str, Any] | None = None,
) -> Dictionary:
    if templates.dim() != 4 or templates.shape[-1] != 1:
        raise DictionaryError("templates must be [M, T, N, 1]")
    count = int(templates.shape[0])
    names = names or tuple(f"{kind}_{index:02d}" for index in range(count))
    if len(names) != count:
        raise DictionaryError("name count must match template count")
    return Dictionary(
        kind=kind,
        names=tuple(names),
        templates=templates.detach().to(torch.float32).clone(),
        seed=int(seed),
        metadata=dict(metadata or {}),
    )


def dynamics_dictionary(config: DynamicsConfig, *, seed: int = 11) -> Dictionary:
    return Dictionary(
        kind="physics",
        names=tuple(a.name for a in config.atoms),
        dynamics=config,
        seed=seed,
        metadata={"source": "bounded_dynamics"},
    )


def template_support(dictionary: Dictionary, device="cpu") -> Tensor | None:
    regions = dictionary.metadata.get("regions")
    if regions is None or dictionary.templates is None:
        return None
    weights = torch.tensor(regions["weights"], dtype=torch.float32, device=device)
    if dictionary.static_count % len(weights):
        raise DictionaryError("region masks do not match template count")
    return weights.repeat(dictionary.static_count // len(weights), 1)[:, None, :, None]


def random_dictionary(
    *,
    out_steps: int,
    num_nodes: int,
    count: int,
    seed: int = 11,
    scale: float = 1.0,
) -> Dictionary:
    """Seeded Gaussian templates; controlled random baseline."""
    if count < 1:
        raise DictionaryError("random dictionary needs at least one atom")
    generator = torch.Generator().manual_seed(int(seed))
    templates = torch.randn(
        (count, out_steps, num_nodes, 1), generator=generator, dtype=torch.float32
    )
    templates = templates / templates.flatten(1).norm(dim=1).clamp_min(1e-6).view(count, 1, 1, 1)
    return template_dictionary(
        templates,
        kind="random",
        seed=seed,
        metadata={"baseline": "random", "scale": float(scale)},
    )


def pca_dictionary(
    components: Tensor,
    *,
    template_shape: tuple[int, ...] | None = None,
    mean: Tensor | None = None,
    include_mean: bool = False,
    seed: int = 11,
    metadata: dict[str, Any] | None = None,
) -> Dictionary:
    """PCA components reshaped to ``[k, T, N, 1]`` with an optional mean atom."""
    count = int(components.shape[0])
    if components.dim() == 2:
        if template_shape is None:
            raise DictionaryError("2-D PCA components need template_shape=(T, N, 1)")
        elements = int(np.prod(template_shape))
        if elements != components.shape[1]:
            raise DictionaryError(
                f"template_shape {template_shape} does not match {components.shape[1]} features"
            )
        components = components.reshape((count, *template_shape))
    elif components.dim() == 3:
        components = components.unsqueeze(-1)
    if components.dim() != 4 or components.shape[-1] != 1:
        raise DictionaryError("PCA components must reshape to [k, T, N, 1]")
    pieces = [components.to(torch.float32)]
    names = [f"pca_{index:02d}" for index in range(int(components.shape[0]))]
    if include_mean and mean is not None:
        mean_template = mean.reshape(components.shape[1:]).to(torch.float32)
        pieces.insert(0, mean_template.unsqueeze(0))
        names.insert(0, "pca_mean")
    return template_dictionary(
        torch.cat(pieces, dim=0),
        kind="pca",
        names=tuple(names),
        seed=seed,
        metadata=dict(metadata or {}),
    )


def hybrid_dictionary(
    physics: Dictionary,
    static: Dictionary,
    *,
    seed: int = 11,
) -> Dictionary:
    if physics.kind != "physics" or static.templates is None:
        raise DictionaryError("hybrid needs a physics dictionary and static templates")
    if physics.physics is None and physics.dynamics is None:
        raise DictionaryError("hybrid physics dictionary is missing its config")
    return Dictionary(
        kind="hybrid",
        names=tuple(physics.names) + tuple(static.names),
        templates=static.templates.clone(),
        physics=physics.physics,
        dynamics=physics.dynamics,
        phase_profile=physics.phase_profile,
        seed=int(seed),
        metadata={"components": [physics.to_dict(), static.to_dict()]},
    )


def fit_dictionary_templates(
    dictionary: Dictionary,
    residual: Tensor,
    valid: Tensor,
    *,
    epochs: int = 20,
    learning_rate: float = 0.05,
    ridge: float = 1e-6,
    batch_size: int | None = None,
    seed: int = 11,
    log: list[dict[str, float]] | None = None,
) -> Dictionary:
    """Alternating fit: ridge coefficients are detached, then templates move.

    The center stays frozen; only the static templates are optimized with the
    deployed residual-scale loss.  Each step re-solves the ridge coefficients for
    the current dictionary and then takes one gradient step on the templates.
    """
    if dictionary.templates is None:
        raise DictionaryError("fit-dictionary requires static templates")
    if dictionary.physics is not None or dictionary.dynamics is not None:
        raise DictionaryError("conditional/hybrid dictionaries require fit_conditional_dictionary")
    if residual.shape[1:] != dictionary.templates.shape[1:]:
        raise DictionaryError("residual and dictionary template shapes differ")
    if residual.shape[0] != valid.shape[0]:
        raise DictionaryError("residual and mask batch sizes differ")
    from sbona.physics.projection import masked_ridge

    templates = dictionary.templates.clone().detach().requires_grad_(True)
    support = template_support(dictionary, templates.device)
    optimizer = torch.optim.Adam([templates], lr=float(learning_rate))
    generator = torch.Generator().manual_seed(int(seed))
    samples = int(residual.shape[0])
    effective_batch = int(batch_size or min(samples, 256))
    if samples < 1 or effective_batch < 1 or epochs < 1 or ridge <= 0:
        raise DictionaryError("positive samples, batch size, epochs and ridge required")
    history: list[dict[str, float]] = log if log is not None else []
    for epoch in range(int(epochs)):
        order = torch.randperm(samples, generator=generator)
        epoch_loss = 0.0
        steps = 0
        for start in range(0, samples, effective_batch):
            index = order[start : start + effective_batch]
            batch_residual = residual[index]
            batch_valid = valid[index]
            with torch.no_grad():
                solution = masked_ridge(
                    templates.unsqueeze(0).expand(index.numel(), -1, -1, -1, -1),
                    batch_residual,
                    batch_valid,
                    ridge=ridge,
                    compute_diagnostics=False,
                )
            coefficients = solution.coefficients.detach()
            prediction = torch.einsum("bm,mtn->btn", coefficients, templates[..., 0]).unsqueeze(-1)
            mask = batch_valid.to(prediction.dtype)
            count = mask.sum().clamp_min(1.0)
            loss = (((prediction - batch_residual) ** 2) * mask).sum() / count
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                if support is not None:
                    templates.mul_(support)
                templates.copy_(
                    templates / templates.flatten(1).norm(dim=1).clamp_min(1e-6).view(-1, 1, 1, 1)
                )
            epoch_loss += float(loss.detach())
            steps += 1
        history.append(
            {
                "epoch": float(epoch),
                "loss": epoch_loss / max(steps, 1),
                "steps": float(steps),
            }
        )
    with torch.no_grad():
        abs_sum, sq_sum, count = 0.0, 0.0, 0
        for start in range(0, samples, effective_batch):
            target = residual[start : start + effective_batch]
            mask = valid[start : start + effective_batch]
            final = masked_ridge(
                templates.unsqueeze(0).expand(len(target), -1, -1, -1, -1),
                target,
                mask,
                ridge=ridge,
                compute_diagnostics=False,
            )
            difference = (final.reconstruction - target)[mask].double()
            abs_sum += float(difference.abs().sum())
            sq_sum += float(difference.square().sum())
            count += int(mask.sum())
        error = {
            "mae": abs_sum / count if count else None,
            "rmse": (sq_sum / count) ** 0.5 if count else None,
        }
    trained = template_dictionary(
        templates.detach(),
        kind="learned",
        names=dictionary.names,
        seed=dictionary.seed,
        metadata={
            **dict(dictionary.metadata),
            "fit": {
                "epochs": int(epochs),
                "learning_rate": float(learning_rate),
                "ridge": float(ridge),
                "batch_size": effective_batch,
                "train_projection_mae": error["mae"],
                "train_projection_rmse": error["rmse"],
                "history": history,
            },
        },
    )
    return trained


__all__ = [
    "DICTIONARY_SCHEMA",
    "DICTIONARY_FILE",
    "DICTIONARY_METADATA",
    "DICTIONARY_KINDS",
    "DictionaryError",
    "Dictionary",
    "physics_dictionary",
    "dynamics_dictionary",
    "template_dictionary",
    "random_dictionary",
    "pca_dictionary",
    "hybrid_dictionary",
    "fit_dictionary_templates",
]
