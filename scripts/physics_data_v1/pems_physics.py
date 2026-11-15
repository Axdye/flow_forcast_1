"""NumPy-only PeMS physical-data audit, graph, lag and fundamental-diagram tools.

No fit function accepts the held-out suffix. All learned quantities take an
already sliced training array. CSV adjacency is source-row/destination-column;
the separately named P_* matrices aggregate column-vector node signals.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

CHANNELS = ("flow", "occupancy", "speed")
INTERVAL_MINUTES = 5
SOURCE_COMMIT = "9c2e19b98c4cedf1f35214d8789685b6381b3aad"


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def array_hash(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def split_bounds(total, ratios=(0.6, 0.2, 0.2)):
    if len(ratios) != 3 or not np.isclose(sum(ratios), 1) or min(ratios) <= 0:
        raise ValueError("Need three positive split ratios summing to one")
    train_end = int(np.floor(ratios[0] * total))
    val_end = int(np.floor((ratios[0] + ratios[1]) * total))
    if not 0 < train_end < val_end < total:
        raise ValueError("Degenerate chronological split")
    return train_end, val_end


def validate_channels(data):
    """Source documentation determines semantics; range checks reject calendar data."""
    if data.ndim != 3 or data.shape[2] != 3 or data.shape[0] < 288:
        raise ValueError("Expected raw [time, nodes, 3] with at least one day")
    q, o, v = np.moveaxis(data, 2, 0)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite raw values: inspect before preparing")
    if (q < 0).any() or (o < 0).any() or (o > 1).any() or (v < 0).any():
        raise ValueError("Channel range incompatible with q>=0, occupancy in [0,1], speed>=0")
    if np.quantile(v, .5) <= 10 or np.quantile(o, .5) >= .5:
        raise ValueError("Suspect channel order, speed units or calendar-encoded file")
    # Real physical channels vary across nodes; calendar features are broadcast.
    if max(np.ptp(o, axis=1)) < 1e-8 or max(np.ptp(v, axis=1)) < 1e-8:
        raise ValueError("Node-invariant physical channel: likely calendar encoding")
    stats = {}
    for c, name in enumerate(CHANNELS):
        x = data[..., c]
        stats[name] = {
            "min": float(x.min()), "p01": float(np.quantile(x, .01)),
            "median": float(np.median(x)), "p99": float(np.quantile(x, .99)),
            "max": float(x.max()), "zero_fraction": float((x == 0).mean()),
            "nonfinite_count": int((~np.isfinite(x)).sum()),
        }
    return stats


def align_flow(data, reference):
    """Require exact full-trajectory alignment; never silently reorder nodes."""
    a = np.asarray(data[..., 0])
    b = np.asarray(reference[..., 0] if reference.ndim == 3 else reference)
    if a.shape != b.shape:
        raise ValueError(f"Flow/reference shape mismatch: {a.shape} != {b.shape}")
    if not np.array_equal(a, b):
        raise ValueError("Flow/node/time order differs from benchmark; explicit mapping required")
    # Hash in a common dtype; raw and benchmark storage dtypes may differ.
    hashes = [array_hash(a[:, n].astype(np.float64)) for n in range(a.shape[1])]
    groups = {}
    for n, digest in enumerate(hashes):
        groups.setdefault(digest, []).append(n)
    duplicates = [g for g in groups.values() if len(g) > 1]
    return {
        "status": ("exact_positional_flow_match_with_duplicate_trajectories" if duplicates
                   else "exact_full_flow_match_unique_node_trajectories"),
        "comparison": "all timestamps and all node columns, without permutation",
        "max_abs_difference": 0.0, "matching_elements": int(a.size),
        "unique_node_trajectories": len(set(hashes)),
        "duplicate_flow_groups": duplicates,
        "permutation_within_duplicate_groups_identifiable_from_flow": not bool(duplicates),
        "flow_hash_float64": array_hash(a.astype(np.float64)),
        "physical_station_ids_available": False,
        "scope": "Benchmark column IDs only; no verified Caltrans station-ID mapping",
    }


def read_edges(path, nodes):
    """Preserve row order, duplicates, orientation and original numeric costs."""
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["from", "to", "cost"]:
            raise ValueError(f"Unexpected CSV header: {reader.fieldnames}")
        for line, r in enumerate(reader, 2):
            try:
                u, v, cost = int(r["from"]), int(r["to"]), float(r["cost"])
            except (ValueError, TypeError) as e:
                raise ValueError(f"Malformed edge at line {line}") from e
            if not (0 <= u < nodes and 0 <= v < nodes and np.isfinite(cost) and cost > 0):
                raise ValueError(f"Invalid endpoint/cost at line {line}")
            rows.append((u, v, cost))
    if not rows:
        raise ValueError("Empty edge CSV")
    return (np.array([(u, v) for u, v, _ in rows], dtype=np.int64),
            np.array([c for _, _, c in rows], dtype=np.float64))


def row_normalize(a):
    degree = a.sum(axis=1, keepdims=True)
    return np.divide(a, degree, out=np.zeros_like(a, dtype=np.float64), where=degree > 0)


def build_graphs(edges, costs, nodes):
    """A_down[u,v]=1 for CSV u->v; P_down[v,u] aggregates upstream inputs."""
    edges = np.asarray(edges)
    costs = np.asarray(costs)
    if edges.ndim != 2 or edges.shape[1] != 2 or costs.shape != (len(edges),):
        raise ValueError("Bad edge/cost shapes")
    if not np.issubdtype(edges.dtype, np.integer):
        raise ValueError("Node indices must be integers")
    if edges.size and (edges.min() < 0 or edges.max() >= nodes):
        raise ValueError("Node index out of range")
    if not np.isfinite(costs).all() or (costs <= 0).any():
        raise ValueError("Costs must be finite and positive")
    a = np.zeros((nodes, nodes), dtype=np.uint8)
    distance = np.full((nodes, nodes), np.inf)
    multiplicity = np.zeros((nodes, nodes), dtype=np.int64)
    for (u, v), c in zip(edges, costs, strict=True):
        a[u, v] = 1
        distance[u, v] = min(distance[u, v], c)
        multiplicity[u, v] += 1
    ctx = np.maximum(a, a.T)
    return {
        "node_ids": np.arange(nodes, dtype=np.int64),
        "edge_index": edges.T.copy(), "edge_cost": costs.copy(),
        "A_down": a, "A_up": a.T.copy(), "A_ctx": ctx,
        "cost_min": distance, "edge_multiplicity": multiplicity,
        "P_down": row_normalize(a.T), "P_up": row_normalize(a),
        "P_ctx": row_normalize(ctx + np.eye(nodes)),
    }


def pair_correlation(x, y, minimum=50):
    valid = np.isfinite(x) & np.isfinite(y)
    count = valid.sum(axis=0)
    xx = np.where(valid, x, 0.)
    yy = np.where(valid, y, 0.)
    denom = np.maximum(count, 1)
    sx, sy = xx.sum(axis=0), yy.sum(axis=0)
    vx = (xx * xx).sum(axis=0) - sx * sx / denom
    vy = (yy * yy).sum(axis=0) - sy * sy / denom
    covariance = (xx * yy).sum(axis=0) - sx * sy / denom
    scale = np.sqrt(np.maximum(vx * vy, 0))
    return np.divide(covariance, scale, out=np.full_like(scale, np.nan),
                     where=(count >= minimum) & (scale > 1e-10))


def lag_surface(x, edges, max_lag=12):
    """corr(x_from[t], x_to[t+lag]); negative lag reverses leadership."""
    if len(x) <= max_lag + 50:
        raise ValueError("Insufficient training observations for requested lags")
    u, v = edges.T
    scores = []
    for lag in range(-max_lag, max_lag + 1):
        left = x if lag == 0 else (x[:-lag] if lag > 0 else x[-lag:])
        right = x if lag == 0 else (x[lag:] if lag > 0 else x[:lag])
        scores.append(pair_correlation(left[:, u], right[:, v]))
    return np.array(scores).T


def lag_checks(train, edges, max_lag=12, bootstraps=1000, seed=11):
    """Exploratory flow-direction check with daily block bootstrap on increments.

    Positive/negative maximum selection is repeated inside each bootstrap.
    A day contributes only if it is complete. Daily differencing and alignment
    never cross midnight. No automatic graph reversal or edge pruning occurs.
    """
    if max_lag < 1 or max_lag >= 100:
        raise ValueError("Invalid lag window")
    q = train[..., 0].astype(np.float64)
    speed = train[..., 2].astype(np.float64)
    # Auxiliary speed check masks zero-flow/zero-occupancy records only here.
    speed[(q == 0) & (train[..., 1] == 0)] = np.nan
    representations = {
        "flow_raw": q,
        "flow_diff": np.diff(q, axis=0),
        "speed_diff": np.diff(speed, axis=0),
    }
    # Remove time-of-day averages fitted exclusively within this training prefix.
    tod = np.arange(len(q)) % 288
    means = np.array([q[tod == t].mean(axis=0) for t in range(288)])
    representations["flow_deseasonalized"] = q - means[tod]
    surfaces = {name: lag_surface(x, edges, max_lag)
                for name, x in representations.items()}
    days = len(q) // 288
    if days < 8:
        raise ValueError("At least eight complete training days required for block bootstrap")
    daily = np.array([lag_surface(np.diff(q[d*288:(d+1)*288], axis=0), edges, max_lag)
                      for d in range(days)])
    finite = np.isfinite(daily)
    daily_sum = np.where(finite, daily, 0.)
    mean = np.divide(daily_sum.sum(axis=0), finite.sum(axis=0),
                     out=np.full_like(daily_sum[0], np.nan), where=finite.sum(axis=0) > 0)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(days, np.full(days, 1 / days), size=bootstraps)
    numer = weights @ daily_sum.reshape(days, -1)
    denom = weights @ finite.reshape(days, -1).astype(float)
    samples = np.divide(numer, denom, out=np.full_like(numer, np.nan), where=denom > 0)
    samples = samples.reshape(bootstraps, len(edges), 2 * max_lag + 1)
    # Undefined correlations are invalid evidence, not zero correlations.
    def peak(a):
        return np.max(np.where(np.isfinite(a), a, -np.inf), axis=-1)
    forward, reverse = mean[:, max_lag+1:], mean[:, :max_lag]
    fp = peak(samples[:, :, max_lag+1:])
    rp = peak(samples[:, :, :max_lag])
    diff_samples = np.subtract(fp, rp, out=np.full_like(fp, np.nan),
                               where=np.isfinite(fp) & np.isfinite(rp))
    complete_evidence = (np.isfinite(daily).all(axis=(0, 2)))
    rows = []
    for e, (u, v) in enumerate(edges):
        valid = bool(complete_evidence[e])
        f, r = float(peak(forward[e])), float(peak(reverse[e]))
        delta = f - r if valid else None
        lo, hi = np.quantile(diff_samples[:, e], [.025, .975]) if valid else (None, None)
        if not valid:
            verdict = "insufficient_variation"
        elif f >= .10 and delta >= .02 and lo > 0:
            verdict = "supports_csv"
        elif r >= .10 and delta <= -.02 and hi < 0:
            verdict = "supports_reverse"
        else:
            verdict = "ambiguous"
        row = {"from": int(u), "to": int(v), "verdict": verdict,
               "forward_r_daily": f if valid else None,
               "reverse_r_daily": r if valid else None,
               "delta_r_daily": delta, "delta_ci_low": float(lo) if valid else None,
               "delta_ci_high": float(hi) if valid else None,
               "best_positive_lag_steps": int(1 + np.nanargmax(forward[e])) if valid else None,
               "best_negative_lag_steps": int(np.nanargmax(reverse[e]) - max_lag) if valid else None,
               "zero_lag_r_daily": float(mean[e, max_lag]) if valid else None}
        for name, surface in surfaces.items():
            s = surface[e]
            ok = np.isfinite(s).all()
            row[name + "_forward_r"] = float(s[max_lag+1:].max()) if ok else None
            row[name + "_reverse_r"] = float(s[:max_lag].max()) if ok else None
            row[name + "_best_signed_lag"] = int(np.argmax(s) - max_lag) if ok else None
        rows.append(row)
    counts = {v: sum(r["verdict"] == v for r in rows)
              for v in ("supports_csv", "supports_reverse", "ambiguous", "insufficient_variation")}
    total = len(rows)
    summary = {"unique_directed_edges": total, "counts": counts,
               "supports_csv_fraction_all": counts["supports_csv"] / total,
               "supports_reverse_fraction_all": counts["supports_reverse"] / total,
               "direction_status": "unverified_physical_orientation",
               "max_lag_steps": max_lag, "max_lag_minutes": max_lag * 5,
               "bootstrap_complete_days": days, "bootstrap_replicates": bootstraps,
               "seed": seed, "primary": "daily flow increments, equal day weight",
               "decision": "r>=0.10, absolute directional margin>=0.02, bootstrap 95% CI excludes zero",
               "inference_limit": "Exploratory per-edge CIs; no multiple-testing or causal claim",
               "graph_policy": "Preserve CSV orientation; do not reverse/prune based on this diagnostic"}
    return rows, summary, surfaces, mean


def isotonic(y, weights):
    """Weighted nondecreasing PAVA; no optional machine-learning dependency."""
    vals, ws, starts, ends = [], [], [], []
    for i, (v, w) in enumerate(zip(y, weights, strict=True)):
        vals.append(float(v)); ws.append(float(w)); starts.append(i); ends.append(i + 1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = ws[-2] + ws[-1]
            v = (vals[-2]*ws[-2] + vals[-1]*ws[-1]) / w
            end = ends[-1]
            vals[-2:] = [v]; ws[-2:] = [w]
            starts.pop(); ends[-2:] = [end]
    out = np.empty(len(y))
    for value, start, end in zip(vals, starts, ends, strict=True):
        out[start:end] = value
    return out


def unimodal_envelope(y, weights):
    """Best weighted LS curve with nonnegative increasing/decreasing branches.

    Enumerate the split; independently project each side. Their concatenation
    is unimodal (the larger adjoining value determines the peak). Unlike two
    curves averaged at an unconstrained common peak, this preserves shape.
    """
    best, best_loss = None, np.inf
    for split in range(1, len(y) + 1):
        left = isotonic(y[:split], weights[:split])
        right = isotonic(y[split:][::-1], weights[split:][::-1])[::-1]
        candidate = np.maximum(np.concatenate([left, right]), 0)
        loss = np.sum(weights * (y - candidate)**2)
        if loss < best_loss:
            best, best_loss = candidate, loss
    return best


def fit_fundamental_diagrams(train, bins=24, frontier_quantile=.90, min_bin_count=30):
    """Fit q=Q(o) frontiers on *training observations only*.

    Occupancy is a detector-time fraction, not density. Capacity is the peak
    of a unimodal fit to bin-conditional q90, not a verified road capacity.
    No extrapolation of an unobserved congested branch and no q/v density.
    """
    if not 0 < frontier_quantile < 1 or bins < 4 or min_bin_count < 1:
        raise ValueError("Invalid fundamental-diagram options")
    nodes = train.shape[1]
    params, bin_rows, curves = [], [], []
    for n in range(nodes):
        q, o, speed = train[:, n].T
        valid = (np.isfinite(q) & np.isfinite(o) & np.isfinite(speed)
                 & (q >= 0) & (o >= 0) & (o <= 1) & (speed > 0))
        # q=o=0 may be either genuine no traffic or benchmark filling. Keep in
        # raw data but conservatively exclude from physical parameter fits.
        suspect_zero = (q == 0) & (o == 0)
        valid &= ~suspect_zero
        qv, ov = q[valid], o[valid]
        x, y, w, medians = [], [], [], []
        if len(qv) >= 200 and np.ptp(ov) > 1e-8:
            # Quantile bins balance support; all cutpoints are train-fitted.
            cuts = np.unique(np.quantile(ov, np.linspace(0, 1, bins + 1)))
            membership = np.minimum(np.searchsorted(cuts, ov, side="right") - 1, len(cuts)-2)
            for b in range(len(cuts)-1):
                mask = membership == b
                if mask.sum() < min_bin_count:
                    continue
                x.append(float(np.median(ov[mask])))
                y.append(float(np.quantile(qv[mask], frontier_quantile)))
                medians.append(float(np.median(qv[mask])))
                w.append(int(mask.sum()))
        x, y, w = np.array(x), np.array(y), np.array(w)
        flags = []
        enough = len(x) >= 6
        if enough:
            fitted = unimodal_envelope(y, w)
            cap = float(fitted.max())
            peak_bins = np.flatnonzero(np.isclose(fitted, cap))
            peak = int(peak_bins[0])
            # Require supported branches AND a meaningful decline from capacity.
            descending = (len(x) - 1 - int(peak_bins[-1]) >= 2 and fitted[-1] < .90 * cap)
            rising = peak >= 2 and fitted[0] < .90 * cap
            if not descending:
                flags.append("congested_branch_unidentified")
            if not rising:
                flags.append("free_branch_unidentified")
            if not descending or not rising:
                flags.append("capacity_is_observed_range_proxy")
            curve = np.column_stack([x, fitted])
            for i in range(len(x)):
                bin_rows.append({"node": n, "bin": i, "occupancy": float(x[i]),
                                 "count": int(w[i]), "flow_median": medians[i],
                                 "flow_frontier": float(y[i]), "flow_fitted": float(fitted[i])})
            if np.average((y - fitted)**2, weights=w)**.5 > .15 * max(cap, 1):
                flags.append("poor_unimodal_fit")
            critical = float(x[peak])
            rmse = float(np.average((y-fitted)**2, weights=w)**.5)
        else:
            cap, critical, rmse = None, None, None
            curve = np.empty((0, 2))
            flags.append("insufficient_fd_support")
        if suspect_zero.mean() > .02:
            flags.append("joint_zero_over_2pct")
        if np.ptp(speed[np.isfinite(speed)]) < 1:
            flags.append("near_constant_speed")
        params.append({"node": n, "valid_training_samples": int(valid.sum()),
                       "excluded_joint_zero": int(suspect_zero.sum()), "occupied_bins": len(x),
                       "capacity_flow_per_5min": cap,
                       "capacity_flow_per_hour": cap * 12 if cap is not None else None,
                       "critical_occupancy_fraction": critical,
                       "frontier_fit_rmse": rmse,
                       "train_flow_q995": float(np.quantile(qv, .995)) if len(qv) else None,
                       "status": "supported_two_branches" if not flags else "flagged",
                       "flags": ";".join(flags)})
        curves.append(curve)
    return params, bin_rows, curves


def fit_training_artifacts(data, train_end, edges, max_lag=12, bootstraps=1000):
    """Single train-only entry point. Suffix is never forwarded to estimators."""
    if not 0 < train_end < len(data):
        raise ValueError("train_end must leave a chronological holdout")
    train = np.array(data[:train_end], dtype=np.float64, copy=True)
    fd_params, fd_bins, fd_curves = fit_fundamental_diagrams(train)
    unique_edges = np.unique(edges, axis=0)
    rows, summary, surfaces, daily_surface = lag_checks(
        train, unique_edges, max_lag=max_lag, bootstraps=bootstraps)
    return {"fd_params": fd_params, "fd_bins": fd_bins, "fd_curves": fd_curves,
            "lag_rows": rows, "lag_summary": summary, "lag_surfaces": surfaces,
            "daily_lag_surface": daily_surface, "training_data_hash": array_hash(train),
            "training_range": [0, train_end]}


def load_physics_bundle(folder):
    """Explicit multivariate loader for subsequent dictionary experiments.

    This intentionally does not use the legacy flow-only loader, which drops
    occupancy/speed. Consumers must read audit.json for orientation/unit limits.
    """
    import json
    folder = Path(folder)
    audit = json.loads((folder / "audit.json").read_text())
    with np.load(folder / "data.npz", allow_pickle=False) as f:
        data = f["data"]
        ids = f["node_ids"]
    if array_hash(data) != audit["processed_array_hash"]:
        raise ValueError("Processed data hash mismatch")
    if not np.array_equal(ids, np.arange(data.shape[1])):
        raise ValueError("Unexpected node order")
    with np.load(folder / "graphs.npz", allow_pickle=False) as f:
        graphs = {k: f[k] for k in f.files}
    if file_hash(folder / "graphs.npz") != audit["graphs_sha256"]:
        raise ValueError("Graph hash mismatch")
    if file_hash(folder / "fundamental_diagrams.npz") != audit["fd_sha256"]:
        raise ValueError("Fundamental-diagram hash mismatch")
    with np.load(folder / "fundamental_diagrams.npz", allow_pickle=False) as f:
        fd = {k: f[k] for k in f.files}
    return data, graphs, fd, audit
