#!/usr/bin/env python3
"""Build PEMS04/08 from pinned three-variable benchmark sources, without old data.

Requires Python >=3.11 and NumPy. No checkpoint or torch import is required.
Run --help for download/build/verify options. Outputs are immutable per dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np

from pems_physics import (
    CHANNELS, SOURCE_COMMIT, array_hash, build_graphs, file_hash,
    fit_fundamental_diagrams, lag_checks, read_edges, split_bounds, validate_channels,
)

VERSION = "pems_qov_rebuild_v1"
SCRIPT_DIR = Path(__file__).resolve().parent


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                    sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def verify_source(path, item):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != item["size_bytes"] or file_hash(path) != item["sha256"]:
        raise ValueError(f"Source size/SHA256 mismatch; refusing replacement: {path}")


def fetch_sources(raw_root, spec, fetch=False, timeout=60):
    folder = Path(raw_root) / (spec["dataset"] + "_ASTGCN")
    for item in spec["files"]:
        if Path(item["name"]).name != item["name"]:
            raise ValueError("Source lock must contain simple filenames")
        dest = folder / item["name"]
        if dest.exists():
            verify_source(dest, item)
            continue
        if not fetch:
            raise FileNotFoundError(f"Missing {dest}; supply --fetch or a populated --raw-root")
        expected = f"https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/{SOURCE_COMMIT}/"
        if not item["url"].startswith(expected):
            raise ValueError("Download URL must use the pinned author repository")
        folder.mkdir(parents=True, exist_ok=True)
        last_error = None
        for attempt in range(3):
            handle, tmp_name = tempfile.mkstemp(prefix=item["name"] + ".", suffix=".part", dir=folder)
            tmp = Path(tmp_name)
            try:
                with os.fdopen(handle, "wb") as output:
                    request = urllib.request.Request(item["url"], headers={"User-Agent": VERSION})
                    with urllib.request.urlopen(request, timeout=timeout) as response:
                        while chunk := response.read(1 << 20):
                            output.write(chunk)
                verify_source(tmp, item)
                # A concurrent writer must not be silently overwritten.
                if dest.exists():
                    verify_source(dest, item)
                else:
                    os.link(tmp, dest)
                break
            except (OSError, urllib.error.URLError, ValueError) as exc:
                last_error = exc
                if attempt == 2:
                    raise RuntimeError(f"Could not fetch {item['url']}: {exc}") from exc
                time.sleep(attempt + 1)
            finally:
                tmp.unlink(missing_ok=True)
        else:
            raise RuntimeError(last_error)
    return folder


def make_windows(total, history, horizon, policy="target_only"):
    if history < 1 or horizon < 1 or policy not in ("target_only", "strict"):
        raise ValueError("Invalid history/horizon/window policy")
    a, b = split_bounds(total)
    windows = {}
    for name, (lo, hi) in {"train": (0, a), "val": (a, b), "test": (b, total)}.items():
        first = max(history, lo) if policy == "target_only" else lo + history
        origins = np.arange(first, hi - horizon + 1, dtype=np.int64)
        if origins.size == 0:
            raise ValueError(f"Empty {name} split for L={history}, T={horizon}")
        windows[name] = origins
    return windows


def fit_train_statistics(raw, train_end, steps_per_day=288):
    """All fitted arrays come solely from the training prefix."""
    train = np.asarray(raw[:train_end], dtype=np.float64)
    if not np.isfinite(train).all():
        raise ValueError("Nonfinite training observations require an explicit missing-data policy")
    mean = train.mean(axis=(0, 1))
    std_raw = train.std(axis=(0, 1))
    scale = np.where(std_raw > 1e-8, std_raw, 1.)
    phase = np.arange(train_end) % steps_per_day
    periodic = np.empty((steps_per_day, raw.shape[1], 3), dtype=np.float32)
    counts = np.empty(steps_per_day, dtype=np.int64)
    for t in range(steps_per_day):
        selected = train[phase == t]
        if len(selected) == 0:
            raise ValueError("Training prefix must cover all relative day phases")
        periodic[t] = selected.mean(axis=0)
        counts[t] = len(selected)
    params, bins, curves = fit_fundamental_diagrams(train)
    groups = {}
    for n in range(raw.shape[1]):
        groups.setdefault(array_hash(train[:, n]), []).append(n)
    duplicates = [group for group in groups.values() if len(group) > 1]
    duplicate_nodes = {n for group in duplicates for n in group}
    for param in params:
        if param["node"] in duplicate_nodes:
            param["flags"] = ";".join(filter(None, [param["flags"], "duplicate_training_trajectory"]))
            param["status"] = "flagged"
    capacity = np.array([p["capacity_flow_per_5min"] if p["capacity_flow_per_5min"] is not None
                         else np.nan for p in params])
    occupancy_grid = np.full((raw.shape[1], 24), np.nan)
    flow_grid = np.full_like(occupancy_grid, np.nan)
    for n, curve in enumerate(curves):
        occupancy_grid[n, :len(curve)] = curve[:, 0]
        flow_grid[n, :len(curve)] = curve[:, 1]
    return {
        "mean": mean, "std": scale, "unclamped_std": std_raw,
        "periodic_mean": periodic, "phase_count": counts,
        "occupancy_grid": occupancy_grid, "flow_grid": flow_grid,
        "capacity_flow_per_5min": capacity,
        "supported_two_branches": np.array([p["status"] == "supported_two_branches" for p in params]),
        "train_flow_q995": np.quantile(train[..., 0], .995, axis=0),
        "params": params, "bins": bins, "training_duplicate_groups": duplicates,
        "training_array_hash": array_hash(raw[:train_end]),
    }


def legacy_config(dataset, seed, history, horizon):
    """JSON is valid YAML for the committed sbona.config.load_config reader."""
    return {
        "schema_version": 1, "protocol_id": VERSION + "_target_only_no_verified_calendar",
        "method_id": "fresh_flow_staeformer", "seed": seed,
        "data": {
            "dataset": dataset, "input_steps": history, "output_steps": horizon,
            "split_ratios": [.6, .2, .2], "steps_per_day": 288,
            "scaler": "global_standard_train_only", "missing_policy": "source_mask_else_nonfinite",
            "zeros_are_valid": True, "mape_min_abs_target": 1.,
            "data_file": f"{dataset}/data.npz", "graph_file": f"{dataset}/{dataset}.csv",
            "timestamps_file": None, "timestamps_available": False,
            "time_of_day": True, "day_of_week": False, "flow_channel": 0,
        },
        "graph": {"topology": "published_binary_undirected",
                  "diffusion": "row_normalized_with_self_loops", "representation": "sparse_coo"},
        "backbone": {"name": "staeformer", "mode": "frozen", "input_dim": 3,
                     "use_mixed_proj": True, "dow_embedding_dim": 0},
        "training": {"precision": "fp32", "initial_batch_size": 32, "eval_batch_size": 64},
        "evaluation": {"primary_metric": "raw_mae_all",
                       "horizons": sorted(set([min(3, horizon), min(6, horizon), horizon])),
                       "clip_predictions": False},
    }


def identity(spec, history, horizons, policy, direction_bootstraps):
    return {
        "version": VERSION, "source": spec, "history": history, "horizons": horizons,
        "window_policy": policy, "split_ratios": [.6, .2, .2],
        "calendar": "relative_phase_only_no_verified_weekdays",
        "direction_bootstraps": direction_bootstraps,
        "script_sha256": file_hash(__file__),
        "physics_helpers_sha256": file_hash(SCRIPT_DIR / "pems_physics.py"),
        "numpy_version": np.__version__,
    }


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def build_bundle(raw_folder, out_root, spec, history=12, horizons=(12, 24, 48),
                 policy="target_only", direction_bootstraps=0):
    dataset = spec["dataset"]
    raw_folder, out_root = Path(raw_folder), Path(out_root)
    horizons = sorted(set(int(h) for h in horizons))
    if not horizons or min(horizons) < 1 or direction_bootstraps < 0:
        raise ValueError("Horizon and bootstrap settings must be valid")
    for item in spec["files"]:
        verify_source(raw_folder / item["name"], item)
    signature_payload = identity(spec, history, horizons, policy, direction_bootstraps)
    signature = fingerprint(signature_payload)
    final = out_root / dataset
    if final.exists():
        manifest = json.loads((final / "manifest.json").read_text())
        if manifest["fingerprint"] != signature:
            raise ValueError(f"Existing bundle uses different settings/code: {final}; use a new --out-root")
        verify_bundle(final)
        return final
    with np.load(raw_folder / (dataset + ".npz"), allow_pickle=False) as archive:
        if archive.files != ["data"]:
            raise ValueError("Expected author benchmark NPZ with only 'data'")
        raw = archive["data"]
    if list(raw.shape) != spec["shape"]:
        raise ValueError(f"Shape mismatch: {raw.shape} != {spec['shape']}")
    channel_stats = validate_channels(raw)
    edges, costs = read_edges(raw_folder / (dataset + ".csv"), raw.shape[1])
    graph = build_graphs(edges, costs, raw.shape[1])
    train_end, val_end = split_bounds(len(raw))
    stats = fit_train_statistics(raw, train_end)
    schemes = {h: make_windows(len(raw), history, h, policy) for h in horizons}
    out_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dataset}.building-", dir=out_root))
    try:
        physical = staging / "physics"
        physical.mkdir()
        flow = raw[..., 0].astype(np.float32)
        np.savez_compressed(staging / "data.npz", data=flow, mask=np.isfinite(flow), node_ids=graph["node_ids"])
        shutil.copyfile(raw_folder / (dataset + ".csv"), staging / (dataset + ".csv"))
        np.save(physical / "traffic_raw.npy", raw, allow_pickle=False)
        normalized = ((raw.astype(np.float64) - stats["mean"]) / stats["std"]).astype(np.float32)
        np.save(physical / "traffic_z.npy", normalized, allow_pickle=False)
        np.save(physical / "feature_valid.npy", np.isfinite(raw), allow_pickle=False)
        # This reliability proxy NEVER becomes the target validity mask.
        reliability = ~((raw[..., 0] == 0) & (raw[..., 1] == 0))
        np.save(physical / "physical_reliability.npy", reliability, allow_pickle=False)
        np.savez_compressed(physical / "graphs.npz", **graph)
        np.savez_compressed(physical / "scaler.npz", mean=stats["mean"], std=stats["std"],
                            unclamped_std=stats["unclamped_std"], train_end=train_end)
        np.savez_compressed(physical / "periodic.npz", mean=stats["periodic_mean"],
                            count=stats["phase_count"], absolute_time_verified=False)
        np.savez_compressed(physical / "fundamental_diagrams.npz", **{
            key: stats[key] for key in ("occupancy_grid", "flow_grid", "capacity_flow_per_5min",
                                      "supported_two_branches", "train_flow_q995")})
        write_json(physical / "fundamental_diagrams.json", {
            "fit_range": [0, train_end], "params": stats["params"], "bins": stats["bins"],
            "training_duplicate_groups": stats["training_duplicate_groups"],
        })
        for h, windows in schemes.items():
            np.savez_compressed(physical / f"windows_L{history}_T{h}.npz", **windows)
        if direction_bootstraps:
            rows, summary, surfaces, daily = lag_checks(raw[:train_end].astype(np.float64),
                                                       np.unique(edges, axis=0), bootstraps=direction_bootstraps)
            write_json(physical / "direction.json", {"summary": summary, "edges": rows})
            np.savez_compressed(physical / "direction_surfaces.npz", **surfaces, daily=daily)
        config_dir = staging / "configs"
        config_dir.mkdir()
        if policy == "target_only":
            for seed in (11, 22, 33):
                for h in horizons:
                    write_json(config_dir / f"staeformer_L{history}_T{h}_s{seed}.json",
                               legacy_config(dataset, seed, history, h))
        manifest = {
            "fingerprint": signature, "identity": signature_payload, "dataset": dataset,
            "shape": list(raw.shape), "dtype": str(raw.dtype), "channels": list(CHANNELS),
            "raw_array_hash": array_hash(raw), "training_array_hash": stats["training_array_hash"],
            "node_order_hash": array_hash(graph["node_ids"]),
            "splits": {"train": [0, train_end], "val": [train_end, val_end], "test": [val_end, len(raw)]},
            "window_counts": {str(h): {k: int(len(v)) for k, v in w.items()} for h, w in schemes.items()},
            "channel_stats_full_data_audit_only": channel_stats,
            "source_scope": "Author-released 5-minute benchmark; NOT untouched Caltrans station records",
            "fit_scope": "training prefix only", "checkpoint_policy": "train all models from scratch",
            "calendar": {"absolute_timestamps": False, "weekday_available": False,
                         "relative_phase": "index % 288; phase zero is NOT certified midnight"},
            "physical_limits": {"flow_unit": "vehicles/5min, station total per upstream convention",
                                "speed_unit": "mph inherited upstream convention; no embedded unit certificate",
                                "occupancy": "fraction, NOT density", "cost_unit": "unknown",
                                "graph_direction": "CSV candidate direction, not certified road orientation",
                                "capacity": "train q(o) upper-frontier proxy; use quality mask"},
        }
        manifest["files"] = {str(path.relative_to(staging)): {"sha256": file_hash(path),
                             "size_bytes": path.stat().st_size}
                             for path in sorted(staging.rglob("*")) if path.is_file()}
        write_json(staging / "manifest.json", manifest)
        verify_bundle(staging)
        staging.rename(final)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return final


def verify_bundle(folder, leakage_check=False):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    if fingerprint(manifest["identity"]) != manifest["fingerprint"]:
        raise ValueError("Manifest identity mismatch")
    for name, item in manifest["files"].items():
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Invalid output inventory path")
        verify_source(path, item)
    physical = folder / "physics"
    raw = np.load(physical / "traffic_raw.npy", mmap_mode="r", allow_pickle=False)
    if array_hash(raw) != manifest["raw_array_hash"]:
        raise ValueError("Raw array mismatch")
    train_end = manifest["splits"]["train"][1]
    if array_hash(raw[:train_end]) != manifest["training_array_hash"]:
        raise ValueError("Training identity mismatch")
    with np.load(folder / "data.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["data"], raw[..., 0].astype(np.float32))
    with np.load(physical / "graphs.npz", allow_pickle=False) as graph:
        np.testing.assert_array_equal(graph["A_up"], graph["A_down"].T)
        np.testing.assert_array_equal(graph["A_ctx"], np.maximum(graph["A_down"], graph["A_up"]))
        edges, costs = read_edges(folder / (manifest["dataset"] + ".csv"), raw.shape[1])
        np.testing.assert_array_equal(graph["edge_index"].T, edges)
        np.testing.assert_array_equal(graph["edge_cost"], costs)
    settings = manifest["identity"]
    for h in settings["horizons"]:
        expected = make_windows(len(raw), settings["history"], h, settings["window_policy"])
        with np.load(physical / f"windows_L{settings['history']}_T{h}.npz", allow_pickle=False) as windows:
            for split, origins in expected.items():
                np.testing.assert_array_equal(windows[split], origins)
    result = {"dataset": manifest["dataset"], "integrity": "passed", "holdout_perturbation": "not_requested"}
    if leakage_check:
        altered = raw.astype(np.float64)
        altered[train_end:] = np.nan
        fitted = fit_train_statistics(altered, train_end)
        with np.load(physical / "scaler.npz", allow_pickle=False) as scaler:
            np.testing.assert_array_equal(scaler["mean"], fitted["mean"])
            np.testing.assert_array_equal(scaler["std"], fitted["std"])
        with np.load(physical / "periodic.npz", allow_pickle=False) as periodic:
            np.testing.assert_array_equal(periodic["mean"], fitted["periodic_mean"])
        with np.load(physical / "fundamental_diagrams.npz", allow_pickle=False) as fd:
            for key in fd.files:
                np.testing.assert_array_equal(fd[key], fitted[key])
        fd_json = json.loads((physical / "fundamental_diagrams.json").read_text())
        assert fd_json["params"] == fitted["params"]
        if settings["direction_bootstraps"]:
            rows, summary, _, _ = lag_checks(altered[:train_end], np.unique(edges, axis=0),
                                             bootstraps=settings["direction_bootstraps"])
            assert json.loads((physical / "direction.json").read_text()) == {"summary": summary, "edges": rows}
        result["holdout_perturbation"] = "passed"
    return result


class PhysicsWindows:
    """NumPy window reader. History and future targets are returned separately."""
    def __init__(self, folder, split="train", history=12, horizon=12):
        self.folder = Path(folder)
        verify_bundle(self.folder)
        physical = self.folder / "physics"
        self.raw = np.load(physical / "traffic_raw.npy", mmap_mode="r", allow_pickle=False)
        self.z = np.load(physical / "traffic_z.npy", mmap_mode="r", allow_pickle=False)
        self.valid = np.load(physical / "feature_valid.npy", mmap_mode="r", allow_pickle=False)
        self.reliable = np.load(physical / "physical_reliability.npy", mmap_mode="r", allow_pickle=False)
        with np.load(physical / f"windows_L{history}_T{horizon}.npz", allow_pickle=False) as windows:
            self.origins = windows[split].copy()
        self.history, self.horizon = history, horizon

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        s = int(self.origins[index])
        hist = slice(s - self.history, s)
        target = slice(s, s + self.horizon)
        inp = {"traffic_raw": np.array(self.raw[hist]), "traffic_z": np.array(self.z[hist]),
               "feature_valid": np.array(self.valid[hist]), "physical_reliability": np.array(self.reliable[hist]),
               "relative_phase": (np.arange(s-self.history, s) % 288).astype(np.int64), "origin": s}
        labels = {"flow_raw": np.array(self.raw[target, :, :1]),
                  "flow_z": np.array(self.z[target, :, :1]),
                  "valid": np.array(self.valid[target, :, :1])}
        return inp, labels


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=("PEMS04", "PEMS08"), default=["PEMS08", "PEMS04"])
    p.add_argument("--sources", type=Path, default=SCRIPT_DIR / "pems_sources.lock.json")
    p.add_argument("--out-root", type=Path, required=True, help="New data root; existing incompatible bundles are refused")
    p.add_argument("--raw-root", type=Path, help="Existing verified raw files or download destination; default OUT/raw")
    p.add_argument("--fetch", action="store_true", help="Download absent pinned raw sources")
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument("--history", type=int, default=12)
    p.add_argument("--horizons", type=int, nargs="+", default=[12, 24, 48])
    p.add_argument("--window-policy", choices=("target_only", "strict"), default="target_only")
    p.add_argument("--direction-bootstraps", type=int, default=0, help="Optional costly exploratory lag diagnostic")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--leakage-check", action="store_true")
    args = p.parse_args(argv)
    if args.timeout <= 0:
        p.error("timeout must be positive")
    specs = json.loads(args.sources.read_text())
    for dataset in args.datasets:
        if not args.verify_only:
            spec = specs[dataset]
            raw_folder = fetch_sources(args.raw_root or args.out_root / "raw", spec, args.fetch, args.timeout)
            path = build_bundle(raw_folder, args.out_root, spec, args.history, args.horizons,
                                args.window_policy, args.direction_bootstraps)
        else:
            path = args.out_root / dataset
        print(json.dumps(verify_bundle(path, args.leakage_check), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
