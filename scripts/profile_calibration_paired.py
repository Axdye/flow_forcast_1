"""Time paired deployment and CPU QRF/table postprocessing on the same cached forecasts."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from sbona.calibration.baselines import ResidualQRF, causal_history
from sbona.calibration.deployment import TorchCalibrator, load_table
from sbona.calibration.experiment import inputs
from sbona.calibration.forensics import write_csv
from sbona.calibration.timing import interleave
from sbona.physics.data import load_bundle, make_physics_loader, move_physics_sample
from sbona.physics.forecast import load_forecaster
from sbona.training.trainer import resolve_device


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--test", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-root", type=Path)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--qrf", action="store_true")
    p.add_argument("--qrf-only", action="store_true")
    p.add_argument("--trees", type=int, default=32)
    p.add_argument(
        "--qrf-checkpoint",
        type=Path,
        help="trusted checkpoint from this script; otherwise fit CPU forests once",
    )
    args = p.parse_args(argv)
    if args.output.exists() or args.batch_size < 1 or args.trees < 1:
        p.error("fresh output and positive batch/trees required")
    if args.qrf_only:
        args.qrf = True
    info, folds = inputs(args.run, args.test)
    table = load_table(args.table, info)
    args.output.mkdir(parents=True)
    options = dict(rounds=args.rounds, iterations=args.iterations, warmup=args.warmup)
    report = {
        "source": info,
        "batch_size": args.batch_size,
        "bootstrap": False,
        "protocol": "alternating AB/BA order within every round, raw per-call timings retained",
        "cpu_threads": torch.get_num_threads(),
    }
    if not args.qrf_only:
        if not args.data_root:
            p.error("--data-root required for full model timing")
        device = resolve_device(args.device)
        bundle = load_bundle(args.data_root, info["dataset"], history=12, horizon=info["horizon"])
        model, _ = load_forecaster(args.run / "forecast", bundle, device)
        calibrate = TorchCalibrator(table, bundle.horizon, bundle.num_nodes).to(device).eval()
        sample = next(iter(make_physics_loader(bundle, "val", args.batch_size)))
        inp = move_physics_sample(sample, device).physics_input
        graph, physical, scaler = (
            bundle.legacy_graph.to(device),
            bundle.graph.to(device),
            bundle.flow_scaler.to(device),
        )

        def forward():
            return model(inp, graph, physical, scaler)

        def complete():
            result = forward()
            return calibrate(result["mean"], result["variance"], inp.origins)

        with torch.inference_mode():
            report["pipeline"], records = interleave(
                {"base_pipeline": forward, "calibrated_pipeline": complete},
                device=device,
                **options,
            )
        write_csv(args.output / "pipeline_raw_timings.csv", records)
        report["pipeline"]["table_bytes"] = sum(
            b.numel() * b.element_size() for b in calibrate.buffers()
        )
    if args.qrf:
        if args.qrf_checkpoint:
            # This option accepts only a trusted, locally generated pickle.
            with args.qrf_checkpoint.open("rb") as f:
                checkpoint = pickle.load(f)
            if checkpoint["source"] != info or checkpoint["trees"] != args.trees:
                raise ValueError("QRF checkpoint/source mismatch")
            qrf = checkpoint["model"]
        else:
            qrf = ResidualQRF(folds, args.trees)
            with (args.output / "qrf_model.pkl").open("xb") as f:
                pickle.dump(
                    {"source": info, "trees": args.trees, "model": qrf},
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
        history, _ = causal_history(folds)
        evaluation = folds[-1]
        batch = min(args.batch_size, len(evaluation.origins))
        offset = min(12, len(evaluation.origins) - batch)
        data = evaluation[offset : offset + batch]
        context = (
            history[-len(evaluation.origins) + offset :][:batch]
            if offset
            else history[-len(evaluation.origins) :][:batch]
        )
        i, h, n = np.indices(data.mean.shape)

        def lookup():
            return table.predict(data)(i.ravel(), h.ravel(), n.ravel()).reshape(
                *data.mean.shape, -1
            )

        def forest():
            return qrf.predict(context, data.mean)

        if not np.isfinite(forest()).all() or not np.isfinite(lookup()).all():
            raise ValueError("nonfinite timed output")
        report["cpu_postprocessing"], records = interleave(
            {"qrf_postprocess": forest, "table_postprocess": lookup}, device="cpu", **options
        )
        report["cpu_postprocessing"].update(
            actual_batch=batch,
            includes="QRF CDF/quantiles plus shared mean vs table lookup, scale and shared mean; context construction and shared neural forward excluded",
            trees_per_node=args.trees,
            nodes=data.mean.shape[-1],
            outputs=49,
            note="Both methods run on CPU on the same host. Do not compare this ratio with GPU lookup timings.",
        )
        write_csv(args.output / "cpu_postprocess_raw_timings.csv", records)
    (args.output / "timings.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
