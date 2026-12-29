"""Attribute extreme intervals and independently recompute selected cells in Python."""

import csv
import json
import math

import numpy as np

from .grouped import fit
from .metrics import LEVELS, MASS


def write_csv(path, rows):
    rows = list(rows)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def python_quantiles(values, levels):
    """Independent linear interpolation, using Python sorted and scalar arithmetic."""
    ordered = sorted(map(float, values))
    if not ordered:
        raise ValueError("empty reference sample")
    out = []
    for level in levels:
        pos = float(level) * (len(ordered) - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        out.append(ordered[lo] * (1 - (pos - lo)) + ordered[hi] * (pos - lo))
    return out


def reference_scores(calibration, evaluation):
    """calibration yields (y,mu,sigma), evaluation uses the same order. No NumPy scores."""
    residuals = [(float(y) - float(mu)) / float(s) for y, mu, s in calibration]
    q = python_quantiles(residuals, LEVELS)
    indices = {round(float(level), 8): i for i, level in enumerate(LEVELS)}
    width, wis, crps, hits = [], [], [], []
    for y, mu, s in evaluation:
        y, mu, s = float(y), float(mu), float(s)
        forecast = [mu + s * z for z in q]
        value = 0.5 * abs(forecast[indices[0.5]] - y)
        for alpha in (0.5, 0.2, 0.1):
            lo, hi = forecast[indices[alpha / 2]], forecast[indices[round(1 - alpha / 2, 8)]]
            interval = hi - lo + 2 / alpha * (max(lo - y, 0.0) + max(y - hi, 0.0))
            value += alpha / 2 * interval
            if alpha == 0.1:
                width.append(hi - lo)
                hits.append(int(lo <= y <= hi))
        wis.append(value / 3.5)
        crps.append(
            2
            * math.fsum(
                float(w) * max(float(tau) * (y - z), (float(tau) - 1) * (y - z))
                for tau, w, z in zip(LEVELS, MASS, forecast, strict=True)
            )
        )
    return dict(
        quantiles=q,
        count=len(width),
        width_sum=math.fsum(width),
        wis_sum=math.fsum(wis),
        crps_sum=math.fsum(crps),
        hits90=sum(hits),
    )


def _triples(data, h, n):
    keep = data.valid[:, h, n]
    return zip(data.target[keep, h, n], data.mean[keep, h, n], data.sigma[keep, h, n], strict=True)


def _scale_summary(data, h, n, prefix):
    keep = data.valid[:, h, n]
    sigma = data.sigma[keep, h, n]
    if not len(sigma):
        return {prefix + "_count": 0}
    levels = [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]
    return {
        prefix + "_count": int(len(sigma)),
        **{
            prefix + "_sigma_" + name: v
            for name, v in zip(
                ("min", "p01", "p10", "p50", "p90", "p99", "max"),
                python_quantiles(sigma, levels),
                strict=True,
            )
        },
    }


def inspect(calibration, evaluation, output, *, top=12, reference_all=False, chunk=4096):
    """Returns cell contributions. All global sums are weighted by valid forecast entries."""
    if top < 1:
        raise ValueError("top must be positive")
    horizon = fit(calibration, "horizon")
    table = fit(calibration, "node_horizon", horizon.values)
    t, nodes = calibration.mean.shape[1:]
    size = t * nodes
    counts = np.zeros(size, np.int64)
    sums = {k: np.zeros(size, float) for k in ("width", "wis", "crps", "hits90")}
    flat = np.flatnonzero(evaluation.valid)
    grid = {round(float(v), 8): i for i, v in enumerate(LEVELS)}
    predict = table.predict(evaluation)
    for start in range(0, len(flat), chunk):
        i, h, n = np.unravel_index(flat[start : start + chunk], evaluation.mean.shape)
        key = n * t + h
        q = predict(i, h, n).astype(float)
        y = evaluation.target[i, h, n].astype(float)
        w = 0.5 * abs(q[:, grid[0.5]] - y)
        for alpha in (0.5, 0.2, 0.1):
            lo, hi = q[:, grid[alpha / 2]], q[:, grid[round(1 - alpha / 2, 8)]]
            interval = hi - lo + 2 / alpha * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
            w += alpha / 2 * interval
            if alpha == 0.1:
                width = hi - lo
                hit = (lo <= y) & (y <= hi)
        difference = y[:, None] - q
        values = {
            "width": width,
            "wis": w / 3.5,
            "hits90": hit,
            "crps": (2 * MASS * np.maximum(LEVELS * difference, (LEVELS - 1) * difference)).sum(1),
        }
        counts += np.bincount(key, minlength=size)
        for name, value in values.items():
            sums[name] += np.bincount(key, weights=value, minlength=size)
    total = {name: float(value.sum()) for name, value in sums.items()}
    few = table.counts < 50
    tiny = table.median_scale < 0.05
    extreme = np.nanmax(abs(table.values), axis=1) > 50
    rejected = few | tiny | extreme
    ranks = {k: np.argsort(sums[k])[::-1] for k in ("width", "wis")}
    selected = set(ranks["width"][:top]) | set(ranks["wis"][:top])
    rows = []
    for key in range(size):
        n, h = divmod(key, t)
        count = int(counts[key])
        rows.append(
            {
                "node_index": n,
                "horizon_index": h,
                "horizon_step": h + 1,
                "count": count,
                "calibration_count": int(table.counts[key]),
                **{k + "_sum": float(v[key]) for k, v in sums.items()},
                "mpiw90": float(sums["width"][key] / count) if count else None,
                "wis": float(sums["wis"][key] / count) if count else None,
                "width_contribution": float(sums["width"][key] / len(flat)),
                "wis_contribution": float(sums["wis"][key] / len(flat)),
                "width_share": float(sums["width"][key] / total["width"])
                if total["width"]
                else 0.0,
                "wis_share": float(sums["wis"][key] / total["wis"]) if total["wis"] else 0.0,
                "few": bool(few[key]),
                "tiny_scale": bool(tiny[key]),
                "extreme": bool(extreme[key]),
                "fallback": bool(rejected[key]),
            }
        )
    write_csv(output / "cell_contributions.csv", rows)
    details = []
    for key in sorted(selected):
        n, h = divmod(key, t)
        q = table.values[key]
        details.append(
            {
                **rows[key],
                **_scale_summary(calibration, h, n, "cal"),
                **_scale_summary(evaluation, h, n, "eval"),
                "q025": float(q[grid[0.025]]),
                "q05": float(q[grid[0.05]]),
                "q95": float(q[grid[0.95]]),
                "q975": float(q[grid[0.975]]),
                "max_abs_quantile": float(np.nanmax(abs(q))),
            }
        )
    write_csv(output / "top_cells.csv", sorted(details, key=lambda r: r["wis_sum"], reverse=True))
    reference = []
    for key in range(size) if reference_all else sorted(selected):
        n, h = divmod(key, t)
        if not counts[key] or not table.counts[key]:
            continue
        ref = reference_scores(_triples(calibration, h, n), _triples(evaluation, h, n))
        # Production tables use float32. Reference quantiles and all score reductions are float64 Python.
        checks = {
            k: math.isclose(ref[k + "_sum"], sums[k][key], rel_tol=1e-5, abs_tol=1e-4)
            for k in ("width", "wis", "crps")
        }
        reference.append(
            {
                "node_index": n,
                "horizon_step": h + 1,
                "count": ref["count"],
                "reference_width_sum": ref["width_sum"],
                "reference_wis_sum": ref["wis_sum"],
                "reference_crps_sum": ref["crps_sum"],
                "max_quantile_abs_difference": max(
                    abs(a - float(b))
                    for a, b in zip(ref["quantiles"], table.values[key], strict=True)
                ),
                **{k + "_matches": v for k, v in checks.items()},
            }
        )
    write_csv(output / "independent_reference.csv", reference)
    result = {
        "valid_count": int(len(flat)),
        "mpiw90": total["width"] / len(flat),
        "wis": total["wis"] / len(flat),
        "crps": total["crps"] / len(flat),
        "picp90": total["hits90"] / len(flat),
        "guard_counts": {
            "few": int(few.sum()),
            "tiny_scale": int(tiny.sum()),
            "extreme": int(extreme.sum()),
            "union": int(rejected.sum()),
            "cells": size,
        },
        "reference_scope": "all_nonempty_cells" if reference_all else "top_width_and_wis_cells",
        "reference_cells": len(reference),
        "reference_matches": all(
            r[k + "_matches"] for r in reference for k in ("width", "wis", "crps")
        ),
        "reference_tolerance": {"relative": 1e-5, "absolute_score_sum": 1e-4},
        "interpretation": "Scale drift requires checking cal/eval sigma distributions. Large intervals alone do not establish causality.",
    }
    (output / "forensics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["reference_matches"]:
        raise ValueError(
            f"independent reference mismatch; inspect {output / 'independent_reference.csv'}"
        )
    return result
