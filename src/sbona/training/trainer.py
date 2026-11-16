"""Backbone identity and device helpers shared across the physics pipeline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np
import torch

from sbona.config import Config
from sbona.data.dataset import PreparedData
from sbona.data.manifest import sha256_array


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return device


def backbone_identity_payload(cfg: Config) -> dict[str, object]:
    """What makes two backbones interchangeable: seed, protocol and architecture.

    The adapter method is *not* part of it, so a Base run trained once can serve
    every adapter stage of the same seed (that is exactly the reuse the experiment
    plan requires).
    """
    return {
        "role": "backbone",
        "seed": int(cfg.seed),
        "protocol_id": str(cfg.protocol_id),
        "backbone": asdict(cfg.backbone),
    }


def _sha256_payload(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def backbone_identity_hash(cfg: Config) -> str:
    return _sha256_payload(backbone_identity_payload(cfg))


def make_hashes(prepared: PreparedData, cfg: Config, num_candidates: int) -> dict[str, object]:
    """Hash every split (probe schemes may only have ``train``/``val``)."""
    split_items = sorted(prepared.scheme.starts.items())
    split_payload = b"".join(
        name.encode("utf-8") + np.ascontiguousarray(np.asarray(starts, dtype=np.int64)).tobytes()
        for name, starts in split_items
    )
    scaler_payload = b"".join(
        [
            np.asarray([prepared.scaler.mu, prepared.scaler.sigma], dtype=np.float64).tobytes(),
            prepared.scaler.envelope.detach().cpu().numpy().astype(np.float32).tobytes(),
            prepared.scaler.envelope_fallback.detach().cpu().numpy().astype(np.uint8).tobytes(),
        ]
    )
    return {
        # ``config_hash`` covers schedule/batch/device too, so it cannot be used
        # to decide whether a checkpoint may be reused.  These two can.
        "config_hash": cfg.hash,
        "backbone_identity_hash": backbone_identity_hash(cfg),
        "data_hash": sha256_array(prepared.data),
        "valid_hash": sha256_array(prepared.valid.astype(np.uint8)),
        "graph_hash": prepared.graph.graph_hash,
        "split_hash": hashlib.sha256(split_payload).hexdigest(),
        "split_names": [name for name, _ in split_items],
        "scaler_hash": hashlib.sha256(scaler_payload).hexdigest(),
        "num_nodes": int(prepared.num_nodes),
        "num_candidates": int(num_candidates),
    }


# ---------------------------------------------------------------------------
# Stage A
# ---------------------------------------------------------------------------
