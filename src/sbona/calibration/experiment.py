"""Single-seed offline experiments. Only --test reads predictions_test.npz."""

import csv
import json
from pathlib import Path

import numpy as np

from .data import load_cache, split_rows, squeeze
from .deployment import save_table
from .grouped import compare, fit
from .metrics import LEVELS, mixture_quantiles, points, score


def inputs(run, test):
    folder = run / "forecast"
    doc = json.loads((folder / "forecast.json").read_text())
    if doc["seed"] != 11 or doc["neighbors"] != 0:
        raise ValueError("expected seed=11 and neighbors=0; do not relabel retrieval runs")
    if doc["config"]["bundle"]["steps_per_day"] != 288:
        raise ValueError("expected five-minute PEMS forecasts")
    kind = json.loads((folder / "dictionary/dictionary.json").read_text())["definition"]["kind"]
    val, limited = load_cache(folder, "val", doc)
    holdout = None
    if test:
        holdout, limited_test = load_cache(folder, "test", doc)
        limited = (
            (limited or limited_test) if limited is not None and limited_test is not None else None
        )
    folds = split_rows(val, holdout)
    info = {
        "dataset": doc["config"]["bundle"]["dataset"],
        "backbone": doc["base_config"]["backbone"]["name"],
        "horizon": doc["config"]["bundle"]["horizon"],
        "seed": doc["seed"],
        "neighbors": doc["neighbors"],
        "dictionary": kind,
        "candidates": doc["distribution"]["candidates"],
        "model_sha256": doc["model_sha256"],
        "bundle_fingerprint": doc["bundle_identity"]["bundle_fingerprint"],
        "protocol_version": "chronological_20_20_40_20_v1",
        "split": "test" if test else "validation_holdout",
        "full_run": bool(doc["scientific"] and limited is not None and not limited),
    }
    if val.mean.shape[1] != info["horizon"]:
        raise ValueError("cache horizon mismatch")
    return info, folds


def score_external(path, data, info):
    with np.load(path, allow_pickle=False) as f:
        if json.loads(f["source"].item()) != info or not np.array_equal(f["origins"], data.origins):
            raise ValueError(f"external cache misaligned: {path}")
        q, levels = f["quantiles"], f["levels"]
        if q.shape != (*data.mean.shape, len(levels)):
            raise ValueError("external quantiles shape mismatch")
        result = score(data, lambda i, h, n: q[i, h, n], levels)
        if "mean" in f:
            result["point"] = points(data, f["mean"])
        result["protocol"] = json.loads(f["protocol"].item())
        return f["method"].item(), result


def run_calibration(run: Path, output: Path, *, test=False, min_count=1000, external=()):
    if output.exists():
        raise ValueError(f"output exists: {output}")
    info, folds = inputs(run, test)
    evaluation = folds[-1]
    choices, diagnostics, results = compare(*folds, min_count)
    point = {"mean": points(evaluation, evaluation.mean)}
    path = run / "forecast" / ("predictions_test.npz" if test else "predictions_val.npz")
    rows = slice(-len(evaluation.origins), None)
    with np.load(path, allow_pickle=False) as cache:
        for name in ("base", "center"):
            if name in cache:
                point[name] = points(evaluation, squeeze(cache[name])[rows])
        if "support" in cache:
            support = cache["support"][rows]
            if support.ndim == 5:
                support = support[..., 0]
            weights = cache["weights"][rows]
            if (
                support.shape
                != (len(evaluation.origins), info["candidates"], *evaluation.mean.shape[1:])
                or weights.shape != support.shape[:2]
            ):
                raise ValueError("inconsistent mixture cache")
            results["uncalibrated"] = score(
                evaluation, lambda i, h, n: mixture_quantiles(support[i, :, h, n], weights[i])
            )
    for path in external:
        method, result = score_external(path, evaluation, info)
        if method in results:
            raise ValueError(f"duplicate method: {method}")
        results[method] = result
    report = {
        "source": info,
        "levels": LEVELS.tolist(),
        "min_count": min_count,
        "windows": {
            name: [int(x.origins[0]), int(x.origins[-1]), len(x.origins)]
            for name, x in zip(("fit", "audit", "calibration", "evaluation"), folds, strict=True)
        },
        "selected": choices,
        "audit": diagnostics,
        "point": point,
        "methods": results,
    }
    if "uncalibrated" not in results:
        report["uncalibrated_unavailable"] = "no mixture support; use evaluate --save-support"
    encoded = json.dumps(report, allow_nan=False, indent=2)
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(encoded + "\n")
    horizon = fit(folds[2], "horizon")
    selected = (
        horizon
        if choices["audit"] == "horizon"
        else fit(folds[2], choices["audit"], horizon.values)
    )
    save_table(output / "audit_table.npz", selected.guarded(), info)
    write_summary(output / "scores.csv", [report])
    return report


def write_summary(path, reports):
    rows = []
    for report in reports:
        for name, result in report["methods"].items():
            rows.append(
                {
                    **report["source"],
                    "method": name,
                    "partition": report["selected"].get(name, ""),
                    **result["metrics"],
                    **{
                        f"{stage}_{metric}": value
                        for stage, metrics in report["point"].items()
                        for metric, value in metrics.items()
                    },
                    **{
                        f"external_{metric}": value
                        for metric, value in result.get("point", {}).items()
                    },
                }
            )
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
