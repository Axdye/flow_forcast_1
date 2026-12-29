"""CPU follow-up from existing native caches. No neural model is trained here."""

import argparse
import json
from pathlib import Path

from sbona.calibration.experiment import inputs, run_calibration, write_summary
from sbona.calibration.forensics import inspect
from sbona.calibration.paperdata import exact_comparisons, export_curves, sensitivity, tables


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    choose = p.add_mutually_exclusive_group(required=True)
    choose.add_argument("--run", type=Path, nargs="+")
    choose.add_argument("--matrix-root", type=Path)
    choose.add_argument("--csv-only", action="store_true")
    p.add_argument("--source-csv", type=Path, nargs="+", default=[])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--segments", nargs="+", choices=["dev", "test"], default=["dev", "test"])
    p.add_argument("--thresholds", type=int, nargs="+", default=[50, 200, 500, 1000, 2000, 5000])
    p.add_argument("--min-count", type=int, default=1000)
    p.add_argument("--top", type=int, default=12)
    p.add_argument(
        "--reference-all",
        action="store_true",
        help="independent scalar scores in every nonempty cell",
    )
    p.add_argument("--forensics", choices=["physics", "all", "none"], default="physics")
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("choose a fresh output directory")
    if args.csv_only and not args.source_csv:
        p.error("--csv-only requires --source-csv")
    if min([args.min_count, args.top, *args.thresholds]) < 1:
        p.error("positive counts required")
    runs = args.run
    if args.matrix_root:
        runs = sorted({x.parent.parent for x in args.matrix_root.rglob("forecast/forecast.json")})
    if not args.csv_only and (not runs or len({r.name for r in runs}) != len(runs)):
        p.error("need existing runs with distinct names")
    args.output.mkdir(parents=True)
    reports = []
    for run in runs or []:
        for segment in dict.fromkeys(args.segments):
            folder = args.output / run.name / segment
            report = run_calibration(run, folder, test=segment == "test", min_count=args.min_count)
            info, folds = inputs(run, segment == "test")
            calibration, evaluation = folds[2:]
            export_curves(
                evaluation, tables(calibration, report["selected"]), report, folder, segment
            )
            sensitivity(calibration, evaluation, report["audit"], args.thresholds, folder)
            if args.forensics == "all" or (
                args.forensics == "physics" and info["dictionary"] == "physics"
            ):
                inspect(
                    calibration, evaluation, folder, top=args.top, reference_all=args.reference_all
                )
            reports.append(report)
            print(
                json.dumps(
                    {
                        "run": run.name,
                        "segment": segment,
                        "selected": report["selected"],
                        "source_full_run": info["full_run"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    csv_paths = args.source_csv
    if reports:
        write_summary(args.output / "summary.csv", reports)
        if not csv_paths:
            csv_paths = [args.output / "summary.csv"]
    if csv_paths:
        exact_comparisons(csv_paths, args.output)
    (args.output / "protocol.json").write_text(
        json.dumps(
            {
                "seed": 11,
                "bootstrap": False,
                "thresholds": args.thresholds,
                "time_axis": "relative target day = floor((origin+horizon_index)/288), not calendar dates",
                "daily_unit": "forecast entries including overlapping forecast windows; validity-weighted",
                "selection": "fit/audit only; thresholds predetermined, no test selection",
                "source_csvs": [str(p) for p in csv_paths],
                "plots": "node, daily and sensitivity CSV files are sufficient for plot_calibration_data.py",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
