"""One fresh, reproducible experiment from a verified q/o/v bundle.

Data download is deliberately separate: use physics_data_v1/rebuild_pems_data.py.
Use a distinct --output per experiment; an existing output is never overwritten.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sbona.backbones import SUPPORTED
from sbona.config import BackboneConfig, Config
from sbona.physics.cli import main as cli
from sbona.physics.config import PhysicsConfig
from sbona.physics.dictionary import Dictionary, hybrid_dictionary, random_dictionary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--dataset", choices=("PEMS08", "PEMS04"), default="PEMS08")
    p.add_argument("--backbone", choices=SUPPORTED, default="staeformer")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--horizon", type=int, choices=(12, 24, 48), default=12)
    p.add_argument(
        "--dictionary",
        choices=("physics", "random", "pca", "cluster", "learned", "hybrid"),
        default="physics",
    )
    p.add_argument("--initialization", choices=("manual", "residual", "physics"), default="physics")
    p.add_argument("--atoms", type=int, default=16)
    p.add_argument("--clusters", type=int, default=16)
    p.add_argument("--regions", type=int, default=1)
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--neighbors", type=int, default=16)
    p.add_argument("--anchors", choices=("cluster", "random", "sobol"), default="cluster")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--dictionary-epochs", type=int, default=20)
    p.add_argument("--energy-weight", type=float, default=1.0)
    p.add_argument("--point-weight", type=float, default=1.0)
    p.add_argument("--uniform-weights", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--smoke-batches", type=int)
    p.add_argument(
        "--save-support",
        action="store_true",
        help="include raw mixture support in val/test prediction caches",
    )
    p.add_argument("--skip-diagnostics", action="store_true")
    p.add_argument(
        "--evaluate-test",
        action="store_true",
        help="evaluate test once after freezing; never used for selection",
    )
    args = p.parse_args(argv)
    root, data = Path(args.output).resolve(), Path(args.data_root).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"output already contains files: {root}; choose a fresh run directory")
    if args.epochs < 1 or args.dictionary_epochs < 0 or args.atoms < 1:
        raise ValueError("invalid epoch count or dictionary size")
    if args.dictionary == "hybrid" and args.atoms < 2:
        raise ValueError("hybrid needs at least 2 atoms")
    if args.regions < 1 or args.atoms % args.regions:
        raise ValueError("atoms must be divisible by regions")
    if args.dictionary == "hybrid" and (args.atoms // 2) % args.regions:
        raise ValueError("the physics half of a hybrid must be divisible by regions")
    source = data / args.dataset / "configs" / f"staeformer_L12_T{args.horizon}_s11.json"
    base = json.loads(source.read_text())
    base["seed"] = args.seed
    base["backbone"] = BackboneConfig.from_dict(
        {
            "name": args.backbone,
            "mode": "frozen",
            "input_dim": 3,
            "dow_embedding_dim": 0,
        }
    ).__dict__
    base = Config.from_dict(base)
    root.mkdir(parents=True, exist_ok=True)
    (root / "experiment.json").write_text(json.dumps(vars(args), indent=2))
    (root / "base_config.json").write_text(json.dumps(base.to_dict(), indent=2))
    epochs = 1 if args.smoke_batches is not None else args.epochs
    cfg = PhysicsConfig.from_dict(
        {
            "seed": args.seed,
            "bundle": {"dataset": args.dataset, "history": 12, "horizon": args.horizon},
            "base": {"config_file": str(root / "base_config.json")},
            "training": {"max_epochs": epochs},
            "evaluation": {"horizons": sorted(set([3, 6, args.horizon]))},
            "paths": {"data_root": str(data), "output_root": str(root)},
        }
    )
    config = root / "config.yaml"
    config.write_text(cfg.to_yaml())
    common = ["--config", str(config), "--device", args.device]

    def run(command, *values):
        command_line = [command, *common, *map(str, values)]
        print("\n$ sbona " + " ".join(command_line), flush=True)
        cli(command_line)

    smoke = [] if args.smoke_batches is None else ["--smoke-batches", args.smoke_batches]
    limit = [] if args.smoke_batches is None else ["--batch-limit", args.smoke_batches]
    run("train-base", "--run-id", "default", *smoke)
    base_checkpoint = root / "base/default/checkpoint_best.pt"
    common += ["--base-checkpoint", str(base_checkpoint)]
    run("train-center", "--run-id", "default", *smoke)
    center_checkpoint = root / "center/default/checkpoint_best.pt"
    run(
        "export-residuals",
        "--center-checkpoint",
        center_checkpoint,
        "--residual-id",
        "default",
        *limit,
    )
    residual = root / "residuals" / args.dataset / "default"
    train, val = residual / "train", residual / "val"
    if not args.skip_diagnostics:
        cli(
            [
                "analyze-residuals",
                "--train-dir",
                str(train),
                "--val-dir",
                str(val),
                "--output",
                str(root / "pca_analysis"),
            ]
        )
    kind = (
        "random"
        if args.dictionary == "learned"
        else "physics"
        if args.dictionary == "hybrid"
        else args.dictionary
    )
    init_args = []
    if kind == "physics":
        init_args = [
            "--initialization",
            args.initialization,
            "--init-epochs",
            1 if args.smoke_batches else max(1, args.dictionary_epochs),
        ]
    count = args.atoms // 2 if args.dictionary == "hybrid" else args.atoms
    run(
        "init-dictionary",
        "--train-dir",
        train,
        "--val-dir",
        val,
        "--kind",
        kind,
        "--atoms",
        count,
        "--regions",
        args.regions,
        "--clusters",
        count // args.regions if kind == "cluster" else args.clusters,
        "--seed",
        args.seed,
        "--output",
        root / "dictionary_initial",
        *init_args,
    )
    dictionary = root / "dictionary_initial"
    if args.dictionary == "hybrid":
        physics = Dictionary.load(dictionary)
        manifest = json.loads((data / args.dataset / "manifest.json").read_text())
        complement = random_dictionary(
            out_steps=args.horizon,
            num_nodes=manifest["shape"][1],
            count=args.atoms - count,
            seed=args.seed,
        )
        combined = hybrid_dictionary(physics, complement, seed=args.seed)
        combined.metadata.update(source_cache=physics.metadata["source_cache"])
        dictionary = root / "dictionary_hybrid"
        combined.save(dictionary)
    if args.dictionary in ("physics", "learned", "hybrid") and args.dictionary_epochs:
        fitted = root / "dictionary"
        run(
            "fit-dictionary",
            "--dictionary",
            dictionary,
            "--train-dir",
            train,
            "--val-dir",
            val,
            "--epochs",
            1 if args.smoke_batches else args.dictionary_epochs,
            "--output",
            fitted,
        )
        dictionary = fitted
    run(
        "project-residuals",
        "--dictionary",
        dictionary,
        "--residuals",
        val,
        "--output",
        root / "projection",
    )
    run(
        "train-coefficients",
        "--dictionary",
        dictionary,
        "--train-dir",
        train,
        "--val-dir",
        val,
        "--predictor",
        "linear",
        "--output",
        root / "coefficient_probe",
    )
    run(
        "build-memory",
        "--dictionary",
        dictionary,
        "--train-dir",
        train,
        "--output",
        root / "memory",
    )
    run(
        "train-forecast",
        "--dictionary",
        dictionary,
        "--memory",
        root / "memory",
        "--center-checkpoint",
        center_checkpoint,
        "--train-dir",
        train,
        "--val-dir",
        val,
        "--candidates",
        args.candidates,
        "--neighbors",
        args.neighbors,
        "--anchors",
        args.anchors,
        "--energy-weight",
        args.energy_weight,
        "--point-weight",
        args.point_weight,
        "--output",
        root / "forecast",
        *(["--uniform-weights"] if args.uniform_weights else []),
    )
    save = "--save-support" if args.save_support else "--save-predictions"
    run("evaluate", "--run", root / "forecast", "--split", "val", save, *limit)
    if args.evaluate_test:
        run("evaluate", "--run", root / "forecast", "--split", "test", save, *limit)
    run(
        "profile",
        "--run",
        root / "forecast",
        "--warmup",
        2 if args.smoke_batches else 10,
        "--iterations",
        3 if args.smoke_batches else 50,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
