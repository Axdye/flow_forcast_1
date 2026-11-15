"""Stable identifiers shared by data, checkpoints, metrics and run manifests.

Every hash here is a *content* hash: it must change when the thing it names
changes and stay stable across machines.  The legacy ``make_hashes`` formatting
is reproduced exactly where the physics route has to match an existing Stage-A
checkpoint (split and scaler hashes).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from sbona.contracts import ScalerStats
from sbona.data.manifest import sha256_array


def sha256_payload(payload: object) -> str:
    """Canonical JSON hash (sorted keys, no whitespace changes by callers)."""
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_arrays(*arrays: np.ndarray) -> str:
    """Hash a sequence of arrays, preserving order and dtype/shape."""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(sha256_array(np.asarray(array)).encode("ascii"))
    return digest.hexdigest()


def split_hash(starts: Mapping[str, np.ndarray]) -> str:
    """Match :func:`sbona.training.trainer.make_hashes` byte-for-byte."""
    payload = b"".join(
        name.encode("utf-8")
        + np.ascontiguousarray(np.asarray(value, dtype=np.int64)).tobytes()
        for name, value in sorted(starts.items())
    )
    return hashlib.sha256(payload).hexdigest()


def scaler_hash(stats: ScalerStats) -> str:
    """Match the legacy flow-scaler hash used by Stage-A checkpoints."""
    payload = b"".join(
        [
            np.asarray([stats.mu, stats.sigma], dtype=np.float64).tobytes(),
            stats.envelope.detach().cpu().numpy().astype(np.float32).tobytes(),
            stats.envelope_fallback.detach().cpu().numpy().astype(np.uint8).tobytes(),
        ]
    )
    return hashlib.sha256(payload).hexdigest()


def window_key(input_steps: int, output_steps: int, policy: str) -> str:
    return f"L{int(input_steps)}_T{int(output_steps)}_{policy}"


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Streaming file hash.  Accepts any path-like object."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "sha256_payload",
    "sha256_arrays",
    "sha256_array",
    "split_hash",
    "scaler_hash",
    "window_key",
    "file_sha256",
]
