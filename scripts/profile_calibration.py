"""Measure native R=0 forward and forward plus saved audit table on identical inputs."""

import argparse
import json
from pathlib import Path

import torch

from sbona.calibration.deployment import TorchCalibrator, load_table
from sbona.calibration.experiment import inputs
from sbona.evaluation.profiler import measure_latency
from sbona.physics.data import load_bundle, make_physics_loader, move_physics_sample
from sbona.physics.forecast import load_forecaster
from sbona.training.trainer import resolve_device


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--table", required=True, type=Path)
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--test", action="store_true", help="table comes from a --test report")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=50)
    args = p.parse_args(argv)
    if args.output.exists() or args.batch_size < 1:
        p.error("choose fresh output and positive batch size")
    info, _ = inputs(args.run, args.test)
    device = resolve_device(args.device)
    doc = json.loads((args.run / "forecast/forecast.json").read_text())
    bundle = load_bundle(args.data_root, info["dataset"], history=12, horizon=info["horizon"])
    model, _ = load_forecaster(args.run / "forecast", bundle, device)
    # Config validation is performed by load_forecaster against the bundle.
    if bundle.identity != doc["bundle_identity"]:
        raise ValueError("bundle mismatch")
    table = load_table(args.table, info)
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
        result = forward()
        means, variance = result["mean"], result["variance"]
        report = {
            "source": info,
            "batch_size": len(inp.origins),
            "precision": "fp32",
            "table_bytes": sum(b.numel() * b.element_size() for b in calibrate.buffers()),
            "base_pipeline": measure_latency(forward, args.warmup, args.iterations, device),
            "calibrated_pipeline": measure_latency(complete, args.warmup, args.iterations, device),
            "lookup_only": measure_latency(
                lambda: calibrate(means, variance, inp.origins),
                args.warmup,
                args.iterations,
                device,
            ),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
