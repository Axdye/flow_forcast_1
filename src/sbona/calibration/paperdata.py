"""Export plot inputs and exact CSV comparisons from cached predictions."""

import csv
from decimal import Decimal, localcontext

import numpy as np

from .forensics import write_csv
from .grouped import GROUPS, fit
from .metrics import score


def tables(calibration, chosen):
    horizon = fit(calibration, "horizon")
    names = {
        "horizon": "horizon",
        "node": "node",
        "audit": chosen["audit"],
        "validation_wis_guarded": chosen["validation_wis_guarded"],
    }
    result = {}
    for name, group in names.items():
        table = horizon if group == "horizon" else fit(calibration, group, horizon.values)
        result[name] = table.guarded() if name in ("audit", "validation_wis_guarded") else table
    return result


def export_curves(data, lookup_tables, report, output, segment, chunk=4096):
    node_rows = []
    daily_rows = []
    t = data.mean.shape[1]
    max_day = int((data.origins[-1] + t - 1) // 288) + 1
    flat = np.flatnonzero(data.valid)
    for method, table in lookup_tables.items():
        source = report["methods"][method]
        for n, (count, rate) in enumerate(
            zip(source["nodes"]["count"], source["nodes"]["picp90"], strict=True)
        ):
            node_rows.append(
                {
                    "segment": segment,
                    "method": method,
                    "node_index": n,
                    "count": count,
                    "picp90": rate,
                }
            )
        count = np.zeros(max_day, np.int64)
        hits = np.zeros(max_day, np.int64)
        width = np.zeros(max_day, float)
        for start in range(0, len(flat), chunk):
            i, h, n = np.unravel_index(flat[start : start + chunk], data.mean.shape)
            q = table.predict(data)(i, h, n)
            # The common grid is declared in report.json.
            levels = np.asarray(report["levels"])
            lo, hi = q[:, np.argmin(abs(levels - 0.05))], q[:, np.argmin(abs(levels - 0.95))]
            y = data.target[i, h, n]
            day = (data.origins[i] + h) // 288
            inside = (lo <= y) & (y <= hi)
            count += np.bincount(day, minlength=max_day)
            hits += np.bincount(day[inside], minlength=max_day)
            width += np.bincount(day, weights=hi - lo, minlength=max_day)
        for day in np.flatnonzero(count):
            daily_rows.append(
                {
                    "segment": segment,
                    "method": method,
                    "relative_day": int(day),
                    "count": int(count[day]),
                    "picp90": float(hits[day] / count[day]),
                    "mpiw90": float(width[day] / count[day]),
                }
            )
    write_csv(output / "node_picp90.csv", node_rows)
    write_csv(output / "daily_picp90_width.csv", daily_rows)


def sensitivity(calibration, evaluation, diagnostics, thresholds, output):
    horizon = fit(calibration, "horizon")
    cached = {}
    rows = []
    for minimum in thresholds:
        if minimum < 1:
            raise ValueError("positive thresholds required")
        eligible = [
            g
            for g in GROUPS
            if diagnostics[g]["min_count"] >= minimum and diagnostics[g]["scale_r2"] > 0
        ]
        group = max(eligible, key=lambda g: diagnostics[g]["scale_r2"], default="horizon")
        if group not in cached:
            table = horizon if group == "horizon" else fit(calibration, group, horizon.values)
            cached[group] = score(evaluation, table.guarded().predict(evaluation))["metrics"]
        rows.append(
            {
                "min_count": minimum,
                "selected": group,
                "scale_r2": diagnostics[group]["scale_r2"],
                "actual_min_count": diagnostics[group]["min_count"],
                **cached[group],
            }
        )
    write_csv(output / "min_count_sensitivity.csv", rows)


def exact_comparisons(paths, output):
    """Retain original numeric strings and use Decimal for derived relative changes."""
    inputs = []
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                inputs.append({"input_csv": str(path), **row})
    write_csv(output / "full_precision_source.csv", inputs)
    fields = (
        "input_csv",
        "dataset",
        "backbone",
        "dictionary",
        "horizon",
        "seed",
        "model_sha256",
        "split",
    )
    grouped = {}
    for row in inputs:
        key = tuple(row.get(k, "") for k in fields)
        if row["method"] in grouped.setdefault(key, {}):
            raise ValueError(f"duplicate method and configuration in source CSV: {key}")
        grouped[key][row["method"]] = row
    changes = []
    for key, methods in grouped.items():
        if "audit" not in methods:
            continue
        for base in ("global", "horizon", "node", "raw_node_horizon", "spci_qrf_adapted"):
            if base not in methods:
                continue
            for metric in ("crps", "wis", "mpiw90", "winkler90", "node_gap90"):
                a, b = methods["audit"].get(metric), methods[base].get(metric)
                if a in ("", None) or b in ("", None):
                    continue
                with localcontext() as ctx:
                    ctx.prec = 40
                    x, y = Decimal(a), Decimal(b)
                    if not x.is_finite() or not y.is_finite():
                        raise ValueError("nonfinite source value")
                    relative = str((y - x) / y * 100) if y else ""
                changes.append(
                    {
                        **dict(zip(fields, key, strict=True)),
                        "baseline": base,
                        "metric": metric,
                        "audit_original": a,
                        "baseline_original": b,
                        "reduction_percent": relative,
                    }
                )
    write_csv(output / "relative_improvements_full_precision.csv", changes)
    return len(inputs), len(changes)
