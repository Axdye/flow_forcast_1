"""Aggregate frozen physics runs across seeds without mixing protocols."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def summarize(root, split="val", include_smoke=False):
    groups = defaultdict(list)
    for path in sorted(Path(root).rglob("forecast.json")):
        doc = json.loads(path.read_text())
        metrics_path = path.parent / f"metrics_{split}.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        if not include_smoke and not (doc.get("scientific") and metrics.get("scientific")):
            continue
        cfg = doc["config"]
        dictionary = json.loads((path.parent / "dictionary/dictionary.json").read_text())[
            "definition"
        ]
        experiment = path.parent.parent / "experiment.json"
        recipe = json.loads(experiment.read_text()) if experiment.exists() else {}
        # These are execution locations/repetition labels, not method choices.
        for name in ("output", "data_root", "seed", "device", "evaluate_test", "skip_diagnostics"):
            recipe.pop(name, None)
        settings = {
            "dataset": cfg["bundle"]["dataset"],
            "backbone": doc["base_config"]["backbone"]["name"],
            "L": cfg["bundle"]["history"],
            "T": cfg["bundle"]["horizon"],
            "M": doc["distribution"]["atoms"],
            "K": doc["distribution"]["candidates"],
            "R": doc["neighbors"],
            "dictionary": dictionary["kind"],
            "anchors": doc["anchors"],
            "point_weight": doc["point_weight"],
            "energy_weight": doc["energy_weight"],
            "uniform_weights": doc["distribution"]["uniform_weights"],
            "protocol": cfg["protocol_id"],
            "bundle_fingerprint": doc["bundle_identity"]["bundle_fingerprint"],
            "center": cfg["center"],
            "training": cfg["training"],
            "recipe": recipe,
            "hidden": doc["distribution"]["hidden"],
            "split": split,
        }
        values = {
            "mean_mae": metrics["methods"]["mean"]["raw_mae_all"],
            "center_mae": metrics["methods"]["center"]["raw_mae_all"],
            **metrics["probabilistic"],
        }
        groups[json.dumps(settings, sort_keys=True)].append((doc["seed"], values, str(path.parent)))
    rows = []
    for key, runs in groups.items():
        settings = json.loads(key)
        seeds = [r[0] for r in runs]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"duplicate seed for the same protocol: {seeds}")
        row = {k: v for k, v in settings.items() if k not in ("center", "training", "recipe")}
        row.update(
            seeds=json.dumps(sorted(seeds)),
            n_seeds=len(seeds),
            protocol_details=json.dumps(settings, sort_keys=True),
            runs=json.dumps([r[2] for r in runs]),
        )
        for metric in sorted(set.intersection(*(set(r[1]) for r in runs))):
            values = [r[1][metric] for r in runs if r[1][metric] is not None]
            row[metric + "_mean"] = mean(values) if values else None
            row[metric + "_std"] = stdev(values) if len(values) > 1 else None
        rows.append(row)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--include-smoke", action="store_true", help="debug only; never use in a paper")
    args = p.parse_args(argv)
    rows = summarize(args.root, args.split, args.include_smoke)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({k for row in rows for k in row}))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} configurations: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
