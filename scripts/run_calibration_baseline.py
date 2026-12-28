"""Run one separately labelled PEMS baseline adaptation and cache its predictions."""

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from sbona.calibration.baselines import deepstuq, graph_quantiles, spci_qrf
from sbona.calibration.experiment import inputs
from sbona.calibration.metrics import LEVELS
from sbona.physics.data import load_bundle
from sbona.training.trainer import resolve_device


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=["scale", "corel", "deepstuq", "spci_qrf"], required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--source", type=Path, help="trusted upstream checkout, imported in this process"
    )
    p.add_argument("--data-root", type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--trees", type=int, default=32)
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--smoke-train-batches", type=int, help="DeepSTUQ smoke runs only")
    args = p.parse_args(argv)
    if args.output.exists() or args.output.suffix != ".npz":
        p.error("choose a fresh output .npz")
    if min(args.epochs, args.batch, args.trees) < 1 or args.draws < 2:
        p.error("expected positive epochs, batch, trees and at least two draws")
    info, folds = inputs(args.run, args.test)
    if args.smoke_train_batches is not None and (
        args.method != "deepstuq" or args.smoke_train_batches < 1 or info["full_run"]
    ):
        p.error("smoke limit only valid for a limited DeepSTUQ run")
    random.seed(11)
    torch.manual_seed(11)
    np.random.seed(11)
    protocol = {
        k: v for k, v in vars(args).items() if k not in {"output", "data_root", "run", "source"}
    }
    protocol["seed"] = 11
    protocol["bootstrap"] = False
    protocol["adaptation"] = {
        "scale": "official SGWT network, fixed epochs, sorted marginal quantiles",
        "corel": "official CoRel encoder and decoder, offline quantile training",
        "deepstuq": "official AGCRN_UQ, averaged latter-half weights, MC dropout and temperature",
        "spci_qrf": "frozen equal-tailed conditional QRF adaptation, per-node multi-output forests",
    }[args.method]
    protocol["residual_context"] = "12 observed one-step raw residuals, missing lags zero-filled"
    protocol["calendar"] = "relative time of day and relative cyclic day, not dated weekday"
    protocol["quantiles_sorted"] = args.method in ("scale", "corel")
    extra = {}
    if args.method == "spci_qrf":
        q = spci_qrf(folds, args.trees)
    else:
        if not args.source or not args.source.is_dir() or not args.data_root:
            p.error("provide --source and --data-root")
        device = resolve_device(args.device)
        doc = json.loads((args.run / "forecast/forecast.json").read_text())
        bundle = load_bundle(args.data_root, info["dataset"], history=12, horizon=info["horizon"])
        if bundle.identity != doc["bundle_identity"]:
            raise ValueError("baseline bundle mismatch")
        source = args.source.resolve()
        digest = hashlib.sha256()
        for file in sorted(source.rglob("*.py")):
            if ".git" not in file.parts and "__pycache__" not in file.parts:
                digest.update(str(file.relative_to(source)).encode())
                digest.update(file.read_bytes())
        protocol["source_python_sha256"] = digest.hexdigest()
        revision = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True
        )
        protocol["source_revision"] = revision.stdout.strip() if revision.returncode == 0 else None
        protocol["source_repository"] = {
            "scale": "https://github.com/IRMVLab/SCALE",
            "corel": "https://github.com/andreacini/corel",
            "deepstuq": "https://github.com/WeizhuQIAN/DeepSTUQ_Pytorch",
        }[args.method]
        protocol["source_import_fix"] = (
            "bypass missing, unused low_freq_spatial import"
            if args.method == "scale"
            and not (source / "conformal_model/scale/arch/backbones/low_freq_spatial.py").exists()
            else None
        )
        sys.path.insert(0, str(source))
        if args.method == "deepstuq":
            extra["mean"], q, protocol["log_temperature"] = deepstuq(
                bundle, folds, device, args.epochs, args.batch, args.draws, args.smoke_train_batches
            )
        else:
            q = graph_quantiles(
                args.method, args.source, bundle, folds, device, args.epochs, args.batch
            )
    if q.shape != (*folds[-1].mean.shape, len(LEVELS)) or not np.isfinite(q).all():
        raise ValueError("invalid predictions")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez(
            f,
            source=json.dumps(info),
            origins=folds[-1].origins,
            method=args.method + "_adapted",
            levels=LEVELS,
            quantiles=q,
            protocol=json.dumps(protocol),
            **extra,
        )


if __name__ == "__main__":
    main()
