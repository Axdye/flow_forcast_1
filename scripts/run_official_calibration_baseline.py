"""Train pinned SCALE/DeepSTUQ author components using bundled offline sources."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from sbona.calibration.experiment import inputs
from sbona.calibration.metrics import LEVELS
from sbona.calibration.official import deepstuq_author, scale_author
from sbona.physics.data import load_bundle
from sbona.training.trainer import resolve_device


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=["scale", "deepstuq"], required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--test", action="store_true")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--awa-epochs", type=int, default=20)
    p.add_argument("--smoke-batches", type=int)
    args = p.parse_args(argv)
    if args.output.exists() or args.batch < 1 or args.draws < 2:
        p.error("fresh output, positive batch and at least two MC draws required")
    if args.smoke_batches is not None and args.smoke_batches < 1:
        p.error("positive smoke limit required")
    if args.epochs is None:
        args.epochs = 250 if args.method == "scale" else 100
    if args.epochs < 1:
        p.error("positive epochs required")
    source = args.source or Path(__file__).resolve().parents[1] / ".baseline_sources" / args.method
    if not source.is_dir():
        p.error("run scripts/install_calibration_offline.py first")
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    info, folds = inputs(args.run, args.test)
    doc = json.loads((args.run / "forecast/forecast.json").read_text())
    bundle = load_bundle(args.data_root, info["dataset"], history=12, horizon=info["horizon"])
    if doc["bundle_identity"] != bundle.identity:
        raise ValueError("bundle mismatch")
    sys.path.insert(0, str(source.resolve()))
    args.output.mkdir(parents=True)
    device = resolve_device(args.device)
    if args.method == "scale":
        q, mu, protocol = scale_author(
            source, bundle, folds, device, args.output, args.epochs, args.batch, args.smoke_batches
        )
        name = "scale_author_trainer_pems"
    else:
        q, mu, protocol = deepstuq_author(
            source,
            bundle,
            folds,
            device,
            args.output,
            args.epochs,
            args.batch,
            args.draws,
            args.awa_epochs,
            args.smoke_batches,
        )
        name = "deepstuq_author_awa_pems"
    if (
        q.shape != (*folds[-1].mean.shape, len(LEVELS))
        or not np.isfinite(q).all()
        or (np.diff(q, axis=-1) < 0).any()
    ):
        raise ValueError("invalid baseline quantiles")
    marker = source / ".source.json"
    protocol.update(
        seed=11,
        bootstrap=False,
        epochs=args.epochs,
        batch=args.batch,
        smoke_batches=args.smoke_batches,
        source_info=json.loads(marker.read_text()) if marker.exists() else {"path": str(source)},
        source_full_run=info["full_run"],
    )
    extra = {} if mu is None else {"mean": mu}
    with (args.output / "baseline.npz").open("xb") as f:
        np.savez(
            f,
            source=json.dumps(info),
            origins=folds[-1].origins,
            method=name,
            levels=LEVELS,
            quantiles=q,
            protocol=json.dumps(protocol),
            **extra,
        )
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
