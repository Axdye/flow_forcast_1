"""Immutable train-only coefficient memory with purged causal retrieval."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sbona.data.manifest import sha256_array
from sbona.physics.coefficients import project_cache
from sbona.physics.descriptors import (
    align_descriptors,
    fit_descriptor_normalizer,
    history_descriptors,
)
from sbona.physics.identity import sha256_payload
from sbona.physics.residuals import assert_cache_matches_bundle, cache_evaluation_scope


@dataclass
class CoefficientMemory:
    keys: np.ndarray
    coefficients: np.ndarray
    origins: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    identity: dict

    def fingerprint(self):
        return sha256_payload(
            {
                "identity": self.identity,
                **{
                    name: sha256_array(getattr(self, name))
                    for name in ("keys", "coefficients", "origins", "mean", "scale")
                },
            }
        )

    def normalize(self, features):
        return ((np.asarray(features, dtype=np.float32) - self.mean) / self.scale).astype(
            np.float32
        )

    def retrieve(self, features, origins, neighbors=16):
        """Historical key differences + coefficient moments; never query labels.

        Memory window [s-L,s+T) must end before query history [t-L,t).
        Thus even train queries cannot retrieve themselves, overlapping windows
        or examples whose future would not yet be observed at query time.
        """
        if neighbors < 0:
            raise ValueError("neighbors must be nonnegative")
        query = self.normalize(features)
        origins = np.asarray(origins, dtype=np.int64)
        batch, features_dim = query.shape
        atoms = self.coefficients.shape[1]
        context = np.zeros((batch, features_dim + 2 * atoms + 3), dtype=np.float32)
        selected = np.full((batch, neighbors), -1, dtype=np.int64)
        weights = np.zeros((batch, neighbors), dtype=np.float32)
        if neighbors == 0:
            return np.concatenate([query, context], axis=1), selected, weights
        # Chunk callers; only B x memory_size distances are allocated here.
        distances = (
            np.maximum(
                (query**2).sum(1)[:, None] + (self.keys**2).sum(1)[None] - 2 * query @ self.keys.T,
                0.0,
            )
            / features_dim
        )
        legal = (
            self.origins[None] + self.identity["horizon"]
            <= origins[:, None] - self.identity["history"]
        )
        distances[~legal] = np.inf
        for b in range(batch):
            valid = np.flatnonzero(np.isfinite(distances[b]))
            if not len(valid):
                continue
            # Stable ordering breaks equal-distance ties by memory row.
            order = valid[np.argsort(distances[b, valid], kind="stable")[:neighbors]]
            d = distances[b, order]
            w = np.exp(-(d - d.min())).astype(np.float32)
            w /= w.sum()
            selected[b, : len(order)], weights[b, : len(order)] = order, w
            a = self.coefficients[order]
            mean = (w[:, None] * a).sum(0)
            variance = (w[:, None] * (a - mean) ** 2).sum(0)
            context[b] = np.concatenate(
                [
                    (w[:, None] * (self.keys[order] - query[b])).sum(0),
                    mean,
                    np.sqrt(variance),
                    np.array([d.min(), np.sum(w * d), len(order) / neighbors]),
                ]
            )
        return np.concatenate([query, context], axis=1), selected, weights

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / "memory.npz",
            **{
                name: getattr(self, name)
                for name in ("keys", "coefficients", "origins", "mean", "scale")
            },
        )
        (folder / "memory.json").write_text(
            json.dumps(
                {
                    "identity": self.identity,
                    "fingerprint": self.fingerprint(),
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        document = json.loads((folder / "memory.json").read_text())
        with np.load(folder / "memory.npz", allow_pickle=False) as arrays:
            memory = cls(**{k: arrays[k] for k in arrays.files}, identity=document["identity"])
        if memory.fingerprint() != document["fingerprint"]:
            raise ValueError("memory fingerprint mismatch")
        if memory.identity.get("split") != "train":
            raise ValueError("memory must be train-only")
        return memory


def build_memory(dictionary, bundle, cache, cfg, *, device, max_entries=None, seed=11):
    if cache.split != "train":
        raise ValueError("memory can only be built from train coefficients")
    assert_cache_matches_bundle(cache, bundle)
    projection = project_cache(dictionary, bundle, cache, cfg, device=device)
    features = align_descriptors(history_descriptors(bundle, "train"), bundle, "train", cache)
    normalizer = fit_descriptor_normalizer(features)
    rows = np.arange(cache.num_samples)
    if max_entries is not None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        if len(rows) > max_entries:
            rows = np.sort(np.random.default_rng(seed).choice(rows, max_entries, replace=False))
    return CoefficientMemory(
        keys=normalizer.transform(features)[rows],
        coefficients=projection.coefficients[rows],
        origins=cache.arrays["origins"][rows],
        mean=normalizer.mean,
        scale=normalizer.std,
        identity={
            "schema": "coefficient_memory_v1",
            "split": "train",
            "seed": seed,
            "dictionary": sha256_payload(dictionary.identity()),
            "source_cache": cache.identity,
            "bundle_fingerprint": bundle.identity["bundle_fingerprint"],
            "history": bundle.history,
            "horizon": bundle.horizon,
            "purge": "memory_origin+T <= query_origin-L",
            "max_entries": max_entries,
            **cache_evaluation_scope([cache], bundle),
        },
    )
