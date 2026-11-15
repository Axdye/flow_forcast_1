"""Command line entry point for the physics route.

``python -m sbona.physics.cli validate-input`` verifies a bundle and one real
batch.  ``train-center`` trains the public center on top of a Stage-A
checkpoint.  Neither command touches the legacy A/B/C/D stages or discovers
runs under the legacy output root.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from sbona.evaluation.artifacts import RunArtifacts, write_json
from sbona.physics.config import (
    PhysicsConfig,
    PhysicsConfigError,
    load_physics_config,
    resolve_physics_roots,
)
from sbona.physics.data import load_bundle, make_physics_loader, move_physics_sample
from sbona.physics.training import (
    CenterTrainer,
    PhysicsTrainError,
    build_center_model,
    center_run_dir,
    create_run_manifest,
    finish_center_run,
    resolve_base_checkpoint,
    resolve_base_config,
)
from sbona.training.checkpoint import load_checkpoint
from sbona.training.trainer import resolve_device


def _add_common(parser: argparse.ArgumentParser, *, config_required: bool = True) -> None:
    parser.add_argument("--config", required=config_required, help="physics YAML config")
    parser.add_argument("--data-root", help="bundle root (defaults to config/env)")
    parser.add_argument("--output-root", help="run root (defaults to config/env)")
    parser.add_argument("--base-checkpoint", help="Stage-A checkpoint_best.pt")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0, mps, ...")
    parser.add_argument(
        "--no-verify-files",
        action="store_true",
        help="skip the one-time bundle inventory hash (smoke/debug only)",
    )


def _add_training(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--run-id", default=None, help="explicit run directory name")
    parser.add_argument("--resume", default=None, help="resume from a physics checkpoint")
    parser.add_argument(
        "--smoke-batches",
        type=int,
        default=None,
        help=(
            "cap train/val at the first N batches per split for a fast CPU wiring "
            "check; results are marked limited_smoke and never enter the "
            "experiment table"
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sbona.physics.cli",
        description="three-variable physics route (center first batch)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser(
        "validate-input",
        help="verify a bundle and run the frozen backbone + center once",
    )
    _add_common(validate)
    validate.add_argument("--split", default="val", choices=("train", "val", "test"))
    validate.add_argument("--batch-size", type=int, default=2)
    validate.add_argument(
        "--bundle-only",
        action="store_true",
        help="verify data/windows/graphs without requiring a base checkpoint",
    )
    validate.add_argument(
        "--center-checkpoint",
        default=None,
        help="optional trained center checkpoint; default checks the zero-delta init",
    )
    validate.set_defaults(func=cmd_validate_input)

    train = sub.add_parser("train-center", help="train the public high-dimensional center")
    _add_common(train)
    _add_training(train)
    train.add_argument(
        "--force",
        action="store_true",
        help="allow writing into an existing empty/new run directory",
    )
    train.set_defaults(func=cmd_train_center)
    return parser


def _load(args: argparse.Namespace) -> tuple[PhysicsConfig, Path, Path]:
    cfg = load_physics_config(args.config)
    data_root, output_root = resolve_physics_roots(
        cfg, data_root=args.data_root, output_root=args.output_root
    )
    return cfg, data_root, output_root


def _load_bundle_for(args: argparse.Namespace, cfg: PhysicsConfig, data_root: Path):
    quantile = 0.995
    min_count = 1000
    if not args.bundle_only:
        base_cfg = resolve_base_config(cfg, data_root)[1]
        quantile = base_cfg.data.envelope_quantile
        min_count = base_cfg.data.envelope_min_count
    return load_bundle(
        data_root,
        cfg.bundle.dataset,
        history=cfg.bundle.history,
        horizon=cfg.bundle.horizon,
        steps_per_day=cfg.bundle.steps_per_day,
        window_policy=cfg.bundle.window_policy,
        verify_files=not args.no_verify_files,
        scaler_quantile=quantile,
        scaler_min_count=min_count,
    )


def cmd_validate_input(args: argparse.Namespace) -> int:
    cfg, data_root, output_root = _load(args)
    bundle = _load_bundle_for(args, cfg, data_root)
    summary = bundle.summary()
    loader = make_physics_loader(
        bundle, args.split, args.batch_size, shuffle=False, seed=cfg.seed
    )
    sample = next(iter(loader))
    result: dict[str, Any] = {
        "bundle": summary,
        "batch": {
            "split": args.split,
            "origins": sample.physics_input.origins.tolist(),
            "base_input_history": list(sample.physics_input.base_input.history.shape),
            "traffic_raw": list(sample.physics_input.traffic_raw.shape),
            "target": list(sample.target.values_raw.shape),
            "valid_target_elements": int(sample.target.valid.sum().item()),
            "day_of_week_unique": sorted(
                set(sample.physics_input.base_input.day_of_week.flatten().tolist())
            ),
        },
    }
    if args.bundle_only:
        result["base"] = "skipped (--bundle-only)"
        result["center"] = "skipped (--bundle-only)"
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    base_cfg = resolve_base_config(cfg, data_root)[1]
    base_checkpoint = resolve_base_checkpoint(cfg, output_root, args.base_checkpoint)
    device = resolve_device(args.device)
    center, payload = build_center_model(
        cfg=cfg,
        base_cfg=base_cfg,
        bundle=bundle,
        base_checkpoint=base_checkpoint,
        device=device,
    )
    if args.center_checkpoint is not None:
        center_payload = load_checkpoint(args.center_checkpoint, map_location=device)
        center.load_state_dict(center_payload["state_dict"], strict=True)
        center.backbone.set_mode("frozen")
        result["center_checkpoint"] = str(args.center_checkpoint)
    center.eval()
    moved = move_physics_sample(sample, device)
    stats = bundle.flow_scaler.to(device)
    with torch.no_grad():
        output = center(
            moved.physics_input, bundle.legacy_graph.to(device), bundle.graph.to(device), stats
        )
    base_abs = (output.base_pred_raw - moved.target.values_raw).abs()
    center_abs = (output.center_pred_raw - moved.target.values_raw).abs()
    mask = moved.target.valid.float()
    count = int(mask.sum().item())
    result["base"] = {
        "raw_mae_one_batch": float((base_abs * mask).sum() / max(count, 1)),
        "checkpoint_stage": payload.get("stage"),
    }
    result["center"] = {
        "raw_mae_one_batch": float((center_abs * mask).sum() / max(count, 1)),
        "max_abs_delta_z": float(output.delta_z.abs().max().item()),
        "kind": center.kind,
    }
    result["parameters"] = center.trainable_parameter_report()
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_train_center(args: argparse.Namespace) -> int:
    cfg, data_root, output_root = _load(args)
    base_cfg = resolve_base_config(cfg, data_root)[1]
    bundle = load_bundle(
        data_root,
        cfg.bundle.dataset,
        history=cfg.bundle.history,
        horizon=cfg.bundle.horizon,
        steps_per_day=cfg.bundle.steps_per_day,
        window_policy=cfg.bundle.window_policy,
        verify_files=not args.no_verify_files,
        scaler_quantile=base_cfg.data.envelope_quantile,
        scaler_min_count=base_cfg.data.envelope_min_count,
    )
    base_checkpoint = resolve_base_checkpoint(cfg, output_root, args.base_checkpoint)
    device = resolve_device(args.device)
    resume = Path(args.resume) if args.resume else None
    if resume is not None:
        run_dir = resume.parent
        if args.run_id and center_run_dir(output_root, cfg, args.run_id) != run_dir:
            raise PhysicsConfigError(
                "--run-id and --resume point at different run directories"
            )
    else:
        run_dir = center_run_dir(output_root, cfg, args.run_id)
    if run_dir.exists() and any(run_dir.iterdir()) and resume is None and not args.force:
        raise PhysicsConfigError(
            f"run directory already contains files: {run_dir}; pass --run-id for a new run, "
            "--resume to continue, or --force to overwrite checkpoints"
        )
    run = RunArtifacts(run_dir)
    trainer = CenterTrainer(cfg, base_cfg, bundle, base_checkpoint, run, device)
    manifest = create_run_manifest(
        cfg=cfg,
        base_cfg=base_cfg,
        base_config_path=resolve_base_config(cfg, data_root)[0],
        base_checkpoint=base_checkpoint,
        bundle=bundle,
        run=run,
        hashes=trainer.hashes,
        smoke_batches=args.smoke_batches,
    )
    try:
        result = trainer.fit(
            resume=resume,
            max_epochs=args.max_epochs,
            patience_override=args.patience,
            smoke_batches=args.smoke_batches,
        )
        if result.best_checkpoint is None:
            raise PhysicsTrainError(
                "no validation improvement produced a checkpoint; refusing to publish a run"
            )
        document = finish_center_run(
            cfg=cfg,
            bundle=bundle,
            run=run,
            output_root=output_root,
            manifest=manifest,
            trainer=trainer,
            best_checkpoint=result.best_checkpoint,
            base_checkpoint=base_checkpoint,
            best_metric=result.best_metric,
            epochs_run=result.epochs_run,
            smoke_batches=args.smoke_batches,
        )
    except BaseException as exc:  # noqa: BLE001 - write a failure artifact, then re-raise
        write_json(
            run.path("failure.json"),
            {
                "stage": "PHYS_CENTER",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
        )
        raise
    print(f"run: {run.run_dir}")
    print(f"best checkpoint: {result.best_checkpoint}")
    print(
        "val raw MAE: "
        f"base={document['methods']['base'].get('raw_mae_all')} "
        f"center={document['methods']['center'].get('raw_mae_all')}"
    )
    print(f"metrics: {run.path('metrics.json')}")
    if args.smoke_batches is not None:
        print(
            f"WARNING: smoke run (first {args.smoke_batches} batch(es) per split); "
            "metrics are wiring checks, not scientific results"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "batch_size", 1) < 1:
        parser.error("--batch-size must be >= 1")
    smoke = getattr(args, "smoke_batches", None)
    if smoke is not None and smoke < 1:
        parser.error("--smoke-batches must be >= 1")
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
