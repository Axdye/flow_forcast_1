"""Run calibration on existing run directories or a fresh R=0 experiment matrix."""

import argparse
from itertools import product
from pathlib import Path

from sbona.calibration.experiment import inputs, run_calibration, write_summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--run", type=Path, nargs="+", help="one or more directories containing forecast/"
    )
    mode.add_argument("--matrix", type=Path, help="root for runs (reuse or train missing)")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--test", action="store_true", help="evaluate on test after freezing design")
    p.add_argument("--external", type=Path, nargs="+", default=[])
    p.add_argument("--min-count", type=int, default=1000)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--datasets", nargs="+", choices=["PEMS08", "PEMS04"], default=["PEMS08", "PEMS04"]
    )
    p.add_argument("--backbones", nargs="+", default=["staeformer", "stid", "graph_wavenet"])
    p.add_argument("--horizons", type=int, nargs="+", choices=[12, 24, 48], default=[12])
    p.add_argument("--dictionaries", nargs="+", default=["learned"], choices=["learned", "physics"])
    p.add_argument("--smoke-batches", type=int)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("choose a fresh output path")
    if args.external and (not args.run or len(args.run) != 1):
        p.error("--external requires exactly one --run")
    if args.smoke_batches is not None and args.smoke_batches < 1:
        p.error("smoke-batches must be positive")
    if args.min_count < 1:
        p.error("min-count must be positive")
    if args.run:
        runs = args.run
    else:
        from run_experiment import main as train

        runs = []
        for dataset, backbone, horizon, kind in product(
            args.datasets, args.backbones, args.horizons, args.dictionaries
        ):
            run = args.matrix / f"{dataset}_{backbone}_T{horizon}_{kind}_K8_R0_s11"
            if not run.exists():
                if not args.data_root:
                    p.error(f"missing {run}, pass --data-root to train")
                train(
                    [
                        "--data-root",
                        str(args.data_root),
                        "--output",
                        str(run),
                        "--dataset",
                        dataset,
                        "--backbone",
                        backbone,
                        "--horizon",
                        str(horizon),
                        "--dictionary",
                        kind,
                        "--seed",
                        "11",
                        "--candidates",
                        "8",
                        "--neighbors",
                        "0",
                        "--device",
                        args.device,
                        "--save-support",
                        "--skip-diagnostics",
                        *(["--evaluate-test"] if args.test else []),
                        *(
                            ["--smoke-batches", str(args.smoke_batches), "--clusters", "2"]
                            if args.smoke_batches
                            else []
                        ),
                    ]
                )
            info, _ = inputs(run, False)
            expected = (dataset, backbone, horizon, kind, 8)
            if (
                tuple(
                    info[k] for k in ("dataset", "backbone", "horizon", "dictionary", "candidates")
                )
                != expected
            ):
                raise ValueError(f"matrix configuration mismatch: {run}")
            if not args.smoke_batches and not info["full_run"]:
                raise ValueError(f"limited or unverified run: {run}")
            runs.append(run)
    if len({run.name for run in runs}) != len(runs):
        p.error("run names must be unique")
    reports = []
    for run in runs:
        if args.test and not (run / "forecast/predictions_test.npz").exists():
            from sbona.physics.cli import main as cli

            cli(
                [
                    "evaluate",
                    "--config",
                    str(run / "config.yaml"),
                    "--run",
                    str(run / "forecast"),
                    "--split",
                    "test",
                    "--save-support",
                    "--device",
                    args.device,
                    *(["--batch-limit", str(args.smoke_batches)] if args.smoke_batches else []),
                ]
            )
        report = run_calibration(
            run,
            args.output / run.name,
            test=args.test,
            min_count=args.min_count,
            external=args.external,
        )
        print(run, report["source"], report["selected"])
        reports.append(report)
    write_summary(args.output / "summary.csv", reports)


if __name__ == "__main__":
    main()
