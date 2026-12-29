"""Empirical grouped residual calibration. R² is a diagnostic, not a coverage test."""

from dataclasses import dataclass, replace

import numpy as np

from .metrics import LEVELS, score

GROUPS = ("global", "horizon", "node", "node_hour", "node_horizon", "node_horizon_hour")
JOINT = "node_horizon"


def ids(data, group, i, h, n):
    """Cell keys use forecast target time, at five minutes per step."""
    t = data.mean.shape[1]
    if group == "global":
        return np.zeros_like(n)
    if group == "horizon":
        return h
    if group == "node":
        return n
    if group == JOINT:
        return n * t + h
    hour = ((data.origins[i] + h) % 288) // 12
    if group == "node_hour":
        return n * 24 + hour
    if group == "node_horizon_hour":
        return (n * t + h) * 24 + hour
    raise ValueError(group)


def cells(data, group):
    _, t, n = data.mean.shape
    size = {
        "global": 1,
        "horizon": t,
        "node": n,
        "node_hour": n * 24,
        JOINT: n * t,
        "node_horizon_hour": n * t * 24,
    }[group]
    idx = ids(data, group, *np.nonzero(data.valid))
    return idx, np.bincount(idx, minlength=size)


def explained(train, evaluation, group):
    a, counts = cells(train, group)
    b, _ = cells(evaluation, group)
    fit, future = train.residual().astype(float), evaluation.residual().astype(float)

    def r2(x, y):
        center = x.mean()
        means = np.divide(
            np.bincount(a, weights=x, minlength=len(counts)),
            counts,
            out=np.full(len(counts), center),
            where=counts > 0,
        )
        denom = np.square(y - center).sum()
        return float(1 - np.square(y - means[b]).sum() / denom) if denom else 0.0

    return {"mean_r2": r2(fit, future), "scale_r2": r2(abs(fit), abs(future))}


def grouped_quantiles(x, idx, counts, levels):
    """One grouped sort with linear interpolation, including empty cells."""
    ordered = x[np.lexsort((x, idx))]
    out = np.full((len(counts), len(levels)), np.nan, np.float32)
    used = counts > 0
    starts = (counts.cumsum() - counts)[used, None]
    pos = (counts[used, None] - 1) * np.asarray(levels)
    lo = pos.astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    out[used] = ordered[starts + lo] * (1 - (pos - lo)) + ordered[starts + hi] * (pos - lo)
    return out


@dataclass
class Table:
    group: str
    values: np.ndarray
    counts: np.ndarray
    median_scale: np.ndarray
    fallback: np.ndarray
    reasons: dict

    def predict(self, data):
        def lookup(i, h, n):
            key = ids(data, self.group, i, h, n)
            q = self.values[key]
            missing = ~np.isfinite(q[:, 0])
            if missing.any():
                q[missing] = self.fallback[h[missing]]
            return data.mean[i, h, n, None] + data.sigma[i, h, n, None] * q

        return lookup

    def guarded(self):
        if self.group in ("global", "horizon"):
            return self
        checks = {
            "few": self.counts < 50,
            "tiny_scale": self.median_scale < 0.05,
            "extreme": np.max(np.abs(self.values), axis=1) > 50,
        }
        rejected = np.logical_or.reduce(list(checks.values()))
        values = self.values.copy()
        values[rejected] = np.nan
        return replace(
            self,
            values=values,
            reasons={key: int(m.sum()) for key, m in checks.items()}
            | {"total": int(rejected.sum())},
        )


def fit(data, group, fallback=None):
    idx, counts = cells(data, group)
    residual = data.residual()
    q = grouped_quantiles(residual, idx, counts, LEVELS)
    if fallback is None:
        if group != "horizon":
            raise ValueError("fit the horizon fallback first")
        q[counts == 0] = np.quantile(residual, LEVELS)
        fallback = q
    med = grouped_quantiles(data.sigma[data.valid], idx, counts, [0.5])[:, 0]
    return Table(group, q, counts, med, fallback, {"total": int((counts == 0).sum())})


def select(train, audit, calibration, min_count):
    if min_count < 1:
        raise ValueError("min_count must be positive")
    stats = {}
    horizon = fit(train, "horizon")
    for g in GROUPS:
        candidate = horizon if g == "horizon" else fit(train, g, horizon.values)
        _, counts = cells(calibration, g)
        stats[g] = {
            **explained(train, audit, g),
            "min_count": int(counts.min()),
            "audit_wis": score(audit, candidate.predict(audit))["metrics"]["wis"],
            "audit_wis_guarded": score(audit, candidate.guarded().predict(audit))["metrics"]["wis"],
        }
    eligible = [
        g for g in GROUPS if stats[g]["min_count"] >= min_count and stats[g]["scale_r2"] > 0
    ]
    best = max(eligible, key=lambda g: stats[g]["scale_r2"], default="horizon")
    direct = min(GROUPS, key=lambda g: stats[g]["audit_wis"])
    guarded_direct = min(GROUPS, key=lambda g: stats[g]["audit_wis_guarded"])
    return {
        "audit": best,
        "validation_wis": direct,
        "validation_wis_guarded": guarded_direct,
    }, stats


def compare(train, audit, calibration, evaluation, min_count):
    choices, stats = select(train, audit, calibration, min_count)
    results = {}
    horizon = fit(calibration, "horizon")
    for group in GROUPS:
        table = horizon if group == "horizon" else fit(calibration, group, horizon.values)
        results[group] = score(evaluation, table.predict(evaluation)) | {"fallback": table.reasons}
        if group in (
            JOINT,
            choices["audit"],
            choices["validation_wis"],
            choices["validation_wis_guarded"],
        ):
            guarded = table.guarded()
            key = group + "_guarded"
            if np.array_equal(guarded.values, table.values, equal_nan=True):
                results[key] = results[group] | {"fallback": guarded.reasons}
            else:
                results[key] = score(evaluation, guarded.predict(evaluation)) | {
                    "fallback": guarded.reasons
                }
    results["audit"] = results[choices["audit"] + "_guarded"]
    results["audit_no_guard"] = results[choices["audit"]]
    results["validation_wis"] = results[choices["validation_wis"]]
    results["validation_wis_post_guard"] = results[choices["validation_wis"] + "_guarded"]
    results["validation_wis_guarded"] = results[choices["validation_wis_guarded"] + "_guarded"]
    results["validation_wis_guarded_no_guard"] = results[choices["validation_wis_guarded"]]
    # Same point forecast and same cells, isolate the effect of learned scale.
    raw = replace(calibration, sigma=np.ones_like(calibration.sigma))
    raw_eval = replace(evaluation, sigma=np.ones_like(evaluation.sigma))
    raw_table = fit(raw, JOINT, fit(raw, "horizon").values)
    results["raw_node_horizon"] = score(raw_eval, raw_table.predict(raw_eval))
    return choices, stats, results
