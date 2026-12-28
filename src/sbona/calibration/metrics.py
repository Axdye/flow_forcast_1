"""Mask-aware marginal scores with bounded temporary quantile arrays."""

import numpy as np

# 49 points, explicitly including all endpoints and the median.
LOW = (
    np.array(
        [
            1,
            2.5,
            5,
            8,
            10,
            12,
            14,
            16,
            18,
            20,
            22,
            25,
            26,
            28,
            30,
            32,
            34,
            36,
            38,
            40,
            42,
            44,
            46,
            48,
        ]
    )
    / 100
)
LEVELS = np.r_[LOW, 0.5, 1 - LOW[::-1]]
MASS = np.diff(np.r_[0, (LEVELS[:-1] + LEVELS[1:]) / 2, 1])
COVERAGES = (50, 80, 90, 95)


def points(data, x):
    if x.shape != data.mean.shape:
        raise ValueError("point forecast shape mismatch")
    error = x[data.valid].astype(float) - data.target[data.valid]
    if not np.isfinite(error).all():
        raise ValueError("nonfinite point prediction")
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error**2)))}


def mixture_quantiles(values, weights):
    if (
        values.shape != weights.shape
        or not np.isfinite(values).all()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.allclose(weights.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("invalid mixture")
    order = values.argsort(axis=1)
    values = np.take_along_axis(values, order, axis=1)
    cdf = np.take_along_axis(weights, order, axis=1).cumsum(1)
    cdf /= cdf[:, -1:]
    # Invert the discrete CDF without a [batch,levels,K] tensor.
    idx = np.zeros((len(values), len(LEVELS)), np.int32)
    for p in cdf[:, :-1].T:
        idx += p[:, None] < LEVELS
    return np.take_along_axis(values, idx, axis=1)


def score(data, predict, levels=LEVELS, chunk=4096):
    """predict(i,h,n) returns raw-flow quantiles for the selected entries only."""
    if chunk < 1:
        raise ValueError("chunk must be positive")
    levels = np.asarray(levels)
    if (
        levels.ndim != 1
        or not np.isfinite(levels).all()
        or not ((np.diff(levels) > 0).all() and (levels > 0).all() and (levels < 1).all())
    ):
        raise ValueError("bad quantile levels")
    wanted = [0.5, *[(100 - c) / 200 for c in COVERAGES], *[(100 + c) / 200 for c in COVERAGES]]
    grid = {}
    for target in wanted:
        index = int(np.argmin(abs(levels - target))) if len(levels) else -1
        if index >= 0 and abs(levels[index] - target) < 1e-7:
            grid[target] = index
    pairs = {}
    for c in COVERAGES:
        if (100 - c) / 200 in grid and (100 + c) / 200 in grid:
            pairs[c] = (grid[(100 - c) / 200], grid[(100 + c) / 200])
    if not pairs:
        raise ValueError("missing supported interval endpoints")
    full = len(levels) == len(LEVELS) and np.allclose(levels, LEVELS, rtol=0, atol=1e-7)
    wis = {50, 80, 90} <= pairs.keys() and 0.5 in grid
    nodes = data.mean.shape[2]
    count = np.zeros(nodes, np.int64)
    hits = {c: np.zeros(nodes, np.int64) for c in pairs}
    sums = {}

    def add(name, values):
        sums[name] = sums.get(name, 0.0) + values.sum(dtype=float)

    flat = np.flatnonzero(data.valid)
    for start in range(0, len(flat), chunk):
        i, h, n = np.unravel_index(flat[start : start + chunk], data.valid.shape)
        y = data.target[i, h, n].astype(float)
        q = np.asarray(predict(i, h, n), dtype=float)
        if (
            q.shape != (len(y), len(levels))
            or not np.isfinite(q).all()
            or (np.diff(q, axis=1) < 0).any()
        ):
            raise ValueError("invalid or crossing quantiles")
        count += np.bincount(n, minlength=nodes)
        if full:
            diff = y[:, None] - q
            add("crps", 2 * MASS * np.maximum(diff * LEVELS, diff * (LEVELS - 1)))
        if wis:
            total = 0.5 * abs(q[:, grid[0.5]] - y)
        for c, (left, right) in pairs.items():
            alpha = (100 - c) / 100
            lo, hi = q[:, left], q[:, right]
            inside = (lo <= y) & (y <= hi)
            hits[c] += np.bincount(n[inside], minlength=nodes)
            width = hi - lo
            interval = width + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
            add(f"mpiw{c}", width)
            add(f"winkler{c}", interval)
            if wis and c != 95:
                total += alpha / 2 * interval
        if wis:
            add("wis", total / 3.5)
    metrics = {k: float(v / len(flat)) for k, v in sums.items()}
    by_node = {"count": count.tolist()}
    for c, hits_c in hits.items():
        metrics[f"picp{c}"] = float(hits_c.sum() / len(flat))
        rates = hits_c[count > 0] / count[count > 0]
        metrics[f"node_std{c}"] = float(rates.std())
        metrics[f"node_gap{c}"] = float(abs(rates - c / 100).mean())
        metrics[f"worst10_picp{c}"] = float(np.sort(rates)[: (len(rates) + 9) // 10].mean())
        by_node[f"picp{c}"] = [
            float(a / b) if b else None for a, b in zip(hits_c, count, strict=True)
        ]
    return {"metrics": metrics, "nodes": by_node}
