"""Bundle access, verification and the three-variable window dataset.

The bundle on disk is the single source of truth.  This module verifies its
identity once per process, reconstructs the *legacy* flow-only scaler and graph
(the frozen backbone was trained with those), and exposes windows whose
``origin`` is the absolute index of the first future step.

Nothing here reads a target while constructing a history, and the physical
reliability proxy never becomes the target validity mask.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from sbona.contracts import GraphContext, ModelInput, ScalerStats, TargetBatch
from sbona.data.graph import build_graph_context, load_edge_list
from sbona.data.manifest import sha256_array
from sbona.data.scaler import fill_invalid_with_mean, fit_scaler, standardize_array
from sbona.data.windows import build_window_scheme
from sbona.physics.contracts import PhysicalGraphContext, PhysicsInput, PhysicsSample
from sbona.physics.graph import load_physical_graph, node_order_hash
from sbona.physics.identity import (
    file_sha256,
    scaler_hash,
    sha256_arrays,
    sha256_payload,
    split_hash,
    window_key,
)

BUNDLE_VERSION = "pems_qov_rebuild_v1"
SPLITS = ("train", "val", "test")
_VALIDATED: dict[tuple[str, str], None] = {}


class PhysicsBundleError(RuntimeError):
    """Raised for missing or inconsistent physics bundles."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PhysicsBundleError(message)


def bundle_fingerprint(payload: object) -> str:
    """Exact fingerprint rule used by ``rebuild_pems_data.py``."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def expected_starts(
    num_steps: int,
    input_steps: int,
    output_steps: int,
    policy: str,
) -> dict[str, np.ndarray]:
    """Recompute the bundle window origins for both supported policies."""
    if policy == "target_only":
        scheme = build_window_scheme(num_steps, input_steps, output_steps)
        return {split: scheme.starts[split].copy() for split in SPLITS}
    if policy != "strict":
        raise PhysicsBundleError(f"unknown window policy {policy!r}")
    train_end = int(np.floor(0.6 * num_steps))
    val_end = int(np.floor(0.8 * num_steps))
    ranges = {"train": (0, train_end), "val": (train_end, val_end), "test": (val_end, num_steps)}
    starts: dict[str, np.ndarray] = {}
    for split, (lo, hi) in ranges.items():
        first = lo + input_steps
        last = hi - output_steps
        if last < first:
            raise PhysicsBundleError(f"empty {split} split for strict windows")
        starts[split] = np.arange(first, last + 1, dtype=np.int64)
    return starts


def _inventory(folder: Path, manifest: dict[str, Any]) -> None:
    key = (str(folder.resolve()), str(manifest["fingerprint"]))
    if key in _VALIDATED:
        return
    for name, record in manifest["files"].items():
        path = folder / name
        _require(
            path.resolve().is_relative_to(folder.resolve()),
            f"manifest inventory path escapes the bundle: {name}",
        )
        _require(path.is_file(), f"bundle file missing: {path}")
        _require(
            path.stat().st_size == int(record["size_bytes"]),
            f"size mismatch for {name}: {path.stat().st_size} != {record['size_bytes']}",
        )
        _require(
            file_sha256(path) == record["sha256"],
            f"SHA256 mismatch for {name}; the bundle was modified after build",
        )
    _VALIDATED[key] = None


class PhysicsBundle:
    """Verified read-only view of one ``<data_root>/<DATASET>`` bundle."""

    def __init__(
        self,
        folder: str | Path,
        *,
        history: int,
        horizon: int,
        steps_per_day: int = 288,
        window_policy: str = "from_bundle",
        verify_files: bool = True,
        scaler_quantile: float = 0.995,
        scaler_min_count: int = 1000,
    ) -> None:
        self.folder = Path(folder)
        manifest_path = self.folder / "manifest.json"
        _require(manifest_path.is_file(), f"manifest.json not found: {manifest_path}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.dataset = str(self.manifest.get("dataset", self.folder.name))
        _require(
            bundle_fingerprint(self.manifest["identity"]) == self.manifest["fingerprint"],
            "manifest identity/fingerprint mismatch",
        )
        if verify_files:
            _inventory(self.folder, self.manifest)

        identity = self.manifest["identity"]
        _require(
            str(identity.get("version")) == BUNDLE_VERSION,
            f"unsupported bundle version {identity.get('version')!r}; rebuild with the delivered script",
        )
        _require(
            int(identity["history"]) == int(history),
            f"bundle history is {identity['history']}, requested {history}",
        )
        _require(
            int(horizon) in [int(value) for value in identity["horizons"]],
            f"bundle has no T={horizon} window file; horizons={identity['horizons']}",
        )
        manifest_policy = str(identity["window_policy"])
        if window_policy != "from_bundle":
            _require(
                window_policy == manifest_policy,
                f"config window_policy={window_policy!r} but bundle uses {manifest_policy!r}",
            )
        self.window_policy = manifest_policy
        self.history = int(history)
        self.horizon = int(horizon)
        self.steps_per_day = int(steps_per_day)
        self.train_end = int(self.manifest["splits"]["train"][1])
        self.val_end = int(self.manifest["splits"]["val"][1])
        _require(
            int(self.manifest["splits"]["train"][0]) == 0,
            "bundle train split must start at 0",
        )

        physical = self.folder / "physics"
        self.raw: np.ndarray = np.load(physical / "traffic_raw.npy", mmap_mode="r")
        self.traffic_z: np.ndarray = np.load(physical / "traffic_z.npy", mmap_mode="r")
        self.feature_valid: np.ndarray = np.load(physical / "feature_valid.npy", mmap_mode="r")
        self.reliability: np.ndarray = np.load(physical / "physical_reliability.npy", mmap_mode="r")

        _require(self.raw.ndim == 3 and self.raw.shape[2] == 3, "traffic_raw must be [M, N, 3]")
        num_steps, num_nodes, _ = self.raw.shape
        self.num_steps = int(num_steps)
        self.num_nodes = int(num_nodes)
        _require(self.traffic_z.shape == self.raw.shape, "traffic_z shape mismatch")
        _require(self.feature_valid.shape == self.raw.shape, "feature_valid shape mismatch")
        _require(
            self.reliability.shape == (num_steps, num_nodes),
            "physical_reliability must be [M, N]",
        )
        _require(self.traffic_z.dtype == np.float32, "traffic_z must be float32")
        _require(self.feature_valid.dtype == np.bool_, "feature_valid must be bool")
        _require(self.reliability.dtype == np.bool_, "physical_reliability must be bool")

        _require(
            sha256_array(self.raw) == self.manifest["raw_array_hash"],
            "traffic_raw content hash mismatch",
        )
        _require(
            sha256_array(self.raw[: self.train_end]) == self.manifest["training_array_hash"],
            "training-prefix hash mismatch",
        )

        with np.load(self.folder / "data.npz", allow_pickle=False) as archive:
            _require({"data", "mask", "node_ids"} <= set(archive.files), "data.npz keys missing")
            self.flow = np.asarray(archive["data"], dtype=np.float32)
            self.flow_valid = np.asarray(archive["mask"], dtype=bool)
            self.node_ids = np.asarray(archive["node_ids"], dtype=np.int64)
        _require(self.flow.shape == (num_steps, num_nodes), "data.npz flow shape mismatch")
        _require(self.flow_valid.shape == self.flow.shape, "data.npz mask shape mismatch")
        _require(self.node_ids.shape == (num_nodes,), "data.npz node_ids shape mismatch")
        _require(
            np.array_equal(self.flow, self.raw[..., 0].astype(np.float32)),
            "data.npz flow differs from traffic_raw[..., 0]; bundle is inconsistent",
        )
        _require(
            np.array_equal(self.node_ids, np.arange(num_nodes, dtype=np.int64)),
            "physics route assumes benchmark column order 0..N-1",
        )
        self.flow_valid = self.flow_valid & np.isfinite(self.flow)

        # The legacy flow scaler must be reproducible from the bundle so the
        # frozen backbone sees exactly the scale it was trained with.
        self.flow_scaler: ScalerStats = fit_scaler(
            self.flow,
            self.flow_valid,
            self.train_end,
            quantile=scaler_quantile,
            envelope_min_count=scaler_min_count,
        )
        with np.load(physical / "scaler.npz", allow_pickle=False) as archive:
            qov_mean = np.asarray(archive["mean"], dtype=np.float64)
            qov_std = np.asarray(archive["std"], dtype=np.float64)
            qov_unclamped = np.asarray(archive["unclamped_std"], dtype=np.float64)
            scaler_train_end = int(archive["train_end"])
        _require(qov_mean.shape == (3,) and qov_std.shape == (3,), "qov scaler must be [3]")
        _require(scaler_train_end == self.train_end, "qov scaler train_end mismatch")
        self.qov_mean = qov_mean
        self.qov_std = qov_std
        self.qov_unclamped_std = qov_unclamped

        csv_path = self.folder / f"{self.dataset}.csv"
        _require(csv_path.is_file(), f"edge CSV not found: {csv_path}")
        edges = load_edge_list(csv_path)
        self.legacy_graph: GraphContext = build_graph_context(
            num_nodes=num_nodes,
            edges=edges,
            node_ids=self.node_ids,
            topology="published_binary_undirected",
            node_order_hash_value=node_order_hash(self.node_ids),
        )
        self.graph: PhysicalGraphContext = load_physical_graph(physical)
        # The delivered builder hashes the node order with ``array_hash``
        # (dtype + shape + bytes), which is exactly ``sha256_array`` here.  The
        # legacy Stage-A hash uses a different rule, so keep both explicit.
        _require(
            sha256_array(self.graph.node_ids.numpy()) == self.manifest["node_order_hash"],
            "physical graph node-order hash does not match the manifest",
        )
        _require(
            np.array_equal(self.graph.node_ids.numpy(), self.node_ids),
            "physical graph node order differs from data columns",
        )
        _require(
            np.array_equal(edges.T, self.graph.edge_index.numpy()),
            "physical edge_index does not preserve CSV row order/orientation",
        )

        windows_path = physical / f"windows_L{self.history}_T{self.horizon}.npz"
        _require(windows_path.is_file(), f"window file not found: {windows_path}")
        with np.load(windows_path, allow_pickle=False) as archive:
            self.starts = {
                split: np.asarray(archive[split], dtype=np.int64) for split in SPLITS
            }
        expected = expected_starts(num_steps, self.history, self.horizon, self.window_policy)
        for split in SPLITS:
            _require(
                np.array_equal(self.starts[split], expected[split]),
                f"{split} window origins do not match the declared policy",
            )
        counts = self.manifest.get("window_counts", {}).get(str(self.horizon), {})
        for split in SPLITS:
            if split in counts:
                _require(
                    int(counts[split]) == int(self.starts[split].size),
                    f"manifest window count mismatch for {split}",
                )

        self.identity: dict[str, str] = {
            "bundle_fingerprint": str(self.manifest["fingerprint"]),
            "raw_array_hash": str(self.manifest["raw_array_hash"]),
            "training_array_hash": str(self.manifest["training_array_hash"]),
            "node_order_hash": str(self.manifest["node_order_hash"]),
            "split_hash": split_hash(self.starts),
            "window_key": window_key(self.history, self.horizon, self.window_policy),
            "flow_scaler_hash": scaler_hash(self.flow_scaler),
            "qov_scaler_hash": sha256_payload(
                {
                    "mean": qov_mean.tolist(),
                    "std": qov_std.tolist(),
                    "unclamped_std": qov_unclamped.tolist(),
                    "train_end": scaler_train_end,
                }
            ),
            "graph_variant_hash": self.graph.graph_variant_hash,
            "fd_hash": self.graph.fd_hash,
        }
        self._base_history: np.ndarray | None = None

    # -- lazy derived arrays -------------------------------------------------

    @property
    def base_history_z(self) -> np.ndarray:
        """Legacy flow-only standardized history ``[M, N]`` float32.

        Invalid raw observations are filled with the training global mean, so
        their standardized value is exactly zero, matching the legacy loader.
        """
        if self._base_history is None:
            filled = fill_invalid_with_mean(
                self.flow, self.flow_valid, self.flow_scaler.mu
            )
            self._base_history = standardize_array(filled, self.flow_scaler)
        return self._base_history

    def summary(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "folder": str(self.folder),
            "shape": [self.num_steps, self.num_nodes, 3],
            "input_steps": self.history,
            "output_steps": self.horizon,
            "window_policy": self.window_policy,
            "splits": {
                "train": [0, self.train_end],
                "val": [self.train_end, self.val_end],
                "test": [self.val_end, self.num_steps],
            },
            "windows": {split: int(self.starts[split].size) for split in SPLITS},
            "identity": dict(self.identity),
            "legacy_graph_hash": self.legacy_graph.graph_hash,
            "identity_version": self.manifest["identity"]["version"],
            "calendar": self.manifest.get("calendar", {}),
        }

    def __repr__(self) -> str:
        return (
            f"PhysicsBundle(dataset={self.dataset!r}, shape={self.num_steps}x{self.num_nodes}, "
            f"L={self.history}, T={self.horizon}, policy={self.window_policy!r})"
        )


def load_bundle(
    data_root: str | Path,
    dataset: str,
    *,
    history: int,
    horizon: int,
    steps_per_day: int = 288,
    window_policy: str = "from_bundle",
    verify_files: bool = True,
    scaler_quantile: float = 0.995,
    scaler_min_count: int = 1000,
) -> PhysicsBundle:
    folder = Path(data_root) / dataset
    _require(folder.is_dir(), f"dataset bundle not found: {folder}")
    return PhysicsBundle(
        folder,
        history=history,
        horizon=horizon,
        steps_per_day=steps_per_day,
        window_policy=window_policy,
        verify_files=verify_files,
        scaler_quantile=scaler_quantile,
        scaler_min_count=scaler_min_count,
    )


class PhysicsWindowDataset(Dataset):
    """One split of a verified bundle; every item is already batch size one."""

    def __init__(
        self,
        bundle: PhysicsBundle,
        split: str,
        allow_empty: bool = False,
    ) -> None:
        if split not in SPLITS:
            raise PhysicsBundleError(f"unknown split {split!r}")
        self.bundle = bundle
        self.split = split
        self.starts = np.asarray(bundle.starts[split], dtype=np.int64)
        if self.starts.size == 0 and not allow_empty:
            raise PhysicsBundleError(f"split {split!r} has no windows")
        self.L = bundle.history
        self.T = bundle.horizon
        self.flow_z = bundle.base_history_z
        self.flow_valid = bundle.flow_valid
        self.flow = bundle.flow

    def __len__(self) -> int:
        return int(self.starts.shape[0])

    def __getitem__(self, index: int) -> PhysicsSample:
        origin = int(self.starts[index])
        history_start = origin - self.L
        target_end = origin + self.T
        if history_start < 0 or target_end > self.bundle.num_steps:
            raise PhysicsBundleError(f"window origin {origin} leaves the time axis")

        traffic_raw = np.array(
            self.bundle.raw[history_start:origin], dtype=np.float32, copy=True
        )
        traffic_z = np.array(self.bundle.traffic_z[history_start:origin], copy=True)
        feature_valid = np.array(
            self.bundle.feature_valid[history_start:origin], copy=True
        )
        reliability = np.array(
            self.bundle.reliability[history_start:origin], copy=True
        )
        if traffic_raw.shape[0] != self.L:
            raise PhysicsBundleError(
                f"history slice length {traffic_raw.shape[0]} != {self.L}"
            )

        phase = (np.arange(history_start, origin, dtype=np.int64) % self.bundle.steps_per_day)
        history = self.flow_z[history_start:origin]
        observed = self.flow_valid[history_start:origin]
        tod = (phase / float(self.bundle.steps_per_day)).astype(np.float32)
        dow = np.zeros(self.L, dtype=np.int64)

        target_raw = np.array(self.flow[origin:target_end], dtype=np.float32, copy=True)
        target_valid = np.array(self.flow_valid[origin:target_end], copy=True)
        if target_raw.shape[0] != self.T:
            raise PhysicsBundleError(f"target slice length {target_raw.shape[0]} != {self.T}")
        # Replace before any arithmetic; the validity mask keeps these out.
        target_raw[~target_valid] = 0.0
        target_raw[~np.isfinite(target_raw)] = 0.0

        physics_input = PhysicsInput(
            base_input=ModelInput(
                history=torch.from_numpy(history[..., None])[None],
                observed=torch.from_numpy(observed[..., None])[None],
                time_of_day=torch.from_numpy(tod.copy())[None],
                day_of_week=torch.from_numpy(dow)[None],
            ),
            traffic_raw=torch.from_numpy(traffic_raw)[None],
            traffic_z=torch.from_numpy(traffic_z)[None],
            feature_valid=torch.from_numpy(feature_valid)[None],
            physical_reliability=torch.from_numpy(reliability)[None],
            relative_phase=torch.from_numpy(phase)[None],
            origins=torch.tensor([origin], dtype=torch.int64),
        )
        target = TargetBatch(
            values_raw=torch.from_numpy(target_raw[..., None])[None],
            valid=torch.from_numpy(target_valid[..., None])[None],
            sample_ids=torch.tensor([origin], dtype=torch.int64),
        )
        return PhysicsSample(physics_input=physics_input, target=target)

    def metadata(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "num_windows": len(self),
            "sample_ids": self.starts.tolist(),
            "input_steps": self.L,
            "output_steps": self.T,
            "calendar_available": False,
            "weekday_available": False,
        }


def collate_physics_samples(samples: list[PhysicsSample]) -> PhysicsSample:
    """Concatenate batch-of-one items along the batch axis."""
    if not samples:
        raise PhysicsBundleError("cannot collate an empty batch")
    base = [sample.physics_input.base_input for sample in samples]
    batch = PhysicsInput(
        base_input=ModelInput(
            history=torch.cat([item.history for item in base], dim=0),
            observed=torch.cat([item.observed for item in base], dim=0),
            time_of_day=torch.cat([item.time_of_day for item in base], dim=0),
            day_of_week=torch.cat([item.day_of_week for item in base], dim=0),
        ),
        traffic_raw=torch.cat([s.physics_input.traffic_raw for s in samples], dim=0),
        traffic_z=torch.cat([s.physics_input.traffic_z for s in samples], dim=0),
        feature_valid=torch.cat([s.physics_input.feature_valid for s in samples], dim=0),
        physical_reliability=torch.cat(
            [s.physics_input.physical_reliability for s in samples], dim=0
        ),
        relative_phase=torch.cat([s.physics_input.relative_phase for s in samples], dim=0),
        origins=torch.cat([s.physics_input.origins for s in samples], dim=0),
    )
    target = TargetBatch(
        values_raw=torch.cat([s.target.values_raw for s in samples], dim=0),
        valid=torch.cat([s.target.valid for s in samples], dim=0),
        sample_ids=torch.cat([s.target.sample_ids for s in samples], dim=0),
    )
    return PhysicsSample(physics_input=batch, target=target)


def make_physics_loader(
    bundle: PhysicsBundle,
    split: str,
    batch_size: int,
    *,
    shuffle: bool = False,
    seed: int = 11,
    num_workers: int = 0,
) -> DataLoader:
    dataset = PhysicsWindowDataset(bundle, split)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_physics_samples,
        generator=generator,
        drop_last=False,
        persistent_workers=False,
    )


def move_physics_sample(sample: PhysicsSample, device: torch.device) -> PhysicsSample:
    """Move a collated sample to ``device`` without changing any contract."""
    physical = sample.physics_input
    base = physical.base_input
    return PhysicsSample(
        physics_input=PhysicsInput(
            base_input=ModelInput(
                history=base.history.to(device),
                observed=base.observed.to(device),
                time_of_day=base.time_of_day.to(device),
                day_of_week=base.day_of_week.to(device),
            ),
            traffic_raw=physical.traffic_raw.to(device),
            traffic_z=physical.traffic_z.to(device),
            feature_valid=physical.feature_valid.to(device),
            physical_reliability=physical.physical_reliability.to(device),
            relative_phase=physical.relative_phase.to(device),
            origins=physical.origins.to(device),
        ),
        target=TargetBatch(
            values_raw=sample.target.values_raw.to(device),
            valid=sample.target.valid.to(device),
            sample_ids=sample.target.sample_ids.to(device),
        ),
    )


def bundle_identity_without_loader(bundle: PhysicsBundle) -> dict[str, str]:
    """Compact identity used by metrics documents (no arrays, no paths)."""
    return dict(bundle.identity)


__all__ = [
    "BUNDLE_VERSION",
    "SPLITS",
    "PhysicsBundleError",
    "PhysicsBundle",
    "PhysicsWindowDataset",
    "bundle_fingerprint",
    "expected_starts",
    "load_bundle",
    "collate_physics_samples",
    "make_physics_loader",
    "move_physics_sample",
    "bundle_identity_without_loader",
    "sha256_arrays",
]
