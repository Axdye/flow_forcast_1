"""Unified physics dictionary, causal retrieval and mixture forecasting CLI.

Includes fresh Base/center training, train-only dictionary and memory fitting,
coefficient distribution training, frozen evaluation and history-only prediction.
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
from sbona.physics.coefficients import (
    PREDICTOR_KINDS,
    save_predictor,
    train_coefficients,
    write_coefficients,
)
from sbona.physics.config import (
    PhysicsConfig,
    PhysicsConfigError,
    load_physics_config,
    resolve_physics_roots,
)
from sbona.physics.data import load_bundle, make_physics_loader, move_physics_sample
from sbona.physics.descriptors import (
    align_descriptors,
    future_descriptors,
    history_descriptors,
)
from sbona.physics.dictionary import (
    Dictionary,
    dynamics_dictionary,
    fit_dictionary_templates,
)
from sbona.physics.dictionary_training import (
    assert_dictionary_matches_cache,
    cluster_dynamics_dictionary,
    fit_conditional_dictionary,
)
from sbona.physics.dynamics import manual_dynamics
from sbona.physics.initialization import (
    ClusteringConfig,
    cluster_dictionary,
    cluster_residuals,
)
from sbona.physics.residuals import (
    analyze_residuals,
    assert_cache_matches_bundle,
    cache_evaluation_scope,
    export_residual_cache,
    load_residual_cache,
    residual_dir,
    write_residual_analysis,
)
from sbona.physics.training import (
    CENTER_MODEL_KIND,
    CENTER_STAGE,
    CenterTrainer,
    PhysicsTrainError,
    build_center_model,
    center_hashes,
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
        prog="sbona",
        description="Physics dictionary → Retrieve–Adapt → coefficient mixture → analytic moments",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    base = sub.add_parser("train-base", help="train a fresh backbone on verified bundle windows")
    _add_common(base)
    _add_training(base)
    base.set_defaults(func=cmd_train_base)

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

    export = sub.add_parser(
        "export-residuals",
        help="export frozen-center train/val residual caches (C4)",
    )
    _add_common(export)
    export.add_argument(
        "--center-checkpoint",
        required=True,
        help="PHYS_CENTER checkpoint_best.pt to freeze for the export",
    )
    export.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        choices=("train", "val"),
        help="splits to export; test residuals stay unexported",
    )
    export.add_argument("--residual-id", default=None, help="residual cache name")
    export.add_argument(
        "--batch-limit",
        type=int,
        default=None,
        help="cap the number of batches per split (wiring smoke only)",
    )
    export.add_argument("--batch-size", type=int, default=None)
    export.set_defaults(func=cmd_export_residuals)

    analyze = sub.add_parser(
        "analyze-residuals",
        help="fit PCA on train residuals and report validation reconstruction (C4)",
    )
    analyze.add_argument("--train-dir", required=True, help="train residual cache folder")
    analyze.add_argument("--val-dir", required=True, help="val residual cache folder")
    analyze.add_argument("--output", default=None, help="analysis output folder")
    analyze.add_argument(
        "--dimensions",
        default="4,8,16,32,64",
        help="comma-separated PCA dimensions",
    )
    analyze.add_argument("--max-fit-samples", type=int, default=4000)
    analyze.add_argument("--seed", type=int, default=11)
    analyze.set_defaults(func=cmd_analyze_residuals)

    init = sub.add_parser(
        "init-dictionary",
        help="build manual/PCA/random or residual-cluster dictionary initialisation (C5)",
    )
    _add_common(init)
    init.add_argument("--train-dir", required=True, help="train residual cache folder")
    init.add_argument("--val-dir", default=None, help="optional val cache for a report")
    init.add_argument("--output", required=True, help="output dictionary folder")
    init.add_argument(
        "--kind",
        default="physics",
        choices=("physics", "random", "cluster", "pca"),
        help="dictionary initialisation family",
    )
    init.add_argument("--clusters", type=int, default=16)
    init.add_argument(
        "--initialization",
        default="manual",
        choices=("manual", "residual", "physics"),
        help="bounded dynamics: manual scales or train-cluster parameter fitting",
    )
    init.add_argument("--init-epochs", type=int, default=20)
    init.add_argument("--max-cluster-samples", type=int, default=128)
    init.add_argument("--cluster-features", choices=("trajectory", "summary"), default="trajectory")
    init.add_argument("--shape-normalize", action="store_true")
    init.add_argument(
        "--mode",
        default="residual",
        choices=("residual", "physics"),
        help="cluster on residual shape alone or with train future q/o/v",
    )
    init.add_argument("--seed", type=int, default=11)
    init.add_argument(
        "--atoms", type=int, default=16, help="M: dictionary columns, independent of clusters C"
    )
    init.add_argument(
        "--regions",
        type=int,
        default=1,
        help="topology groups; total M must be divisible by regions",
    )
    init.add_argument("--ridge", type=float, default=1e-4)
    init.add_argument("--batch-limit", type=int, default=None)
    init.set_defaults(func=cmd_init_dictionary)

    project = sub.add_parser(
        "project-residuals",
        help="fixed-dictionary oracle projection report (C5)",
    )
    _add_common(project)
    project.add_argument("--dictionary", required=True, help="dictionary folder")
    project.add_argument("--residuals", required=True, help="residual cache folder")
    project.add_argument("--output", required=True, help="report output folder")
    project.add_argument("--ridge", type=float, default=1e-4)
    project.add_argument("--batch-limit", type=int, default=None)
    project.set_defaults(func=cmd_project_residuals)

    fitdict = sub.add_parser(
        "fit-dictionary",
        help="fit bounded dynamics and/or static dictionary templates on train residuals",
    )
    _add_common(fitdict)
    fitdict.add_argument("--dictionary", required=True, help="initial dictionary folder")
    fitdict.add_argument("--train-dir", required=True)
    fitdict.add_argument("--val-dir", default=None)
    fitdict.add_argument("--output", required=True, help="trained dictionary folder")
    fitdict.add_argument("--epochs", type=int, default=20)
    fitdict.add_argument("--learning-rate", type=float, default=0.05)
    fitdict.add_argument("--batch-size", type=int, default=256)
    fitdict.add_argument("--ridge", type=float, default=1e-4)
    fitdict.add_argument("--seed", type=int, default=11)
    fitdict.set_defaults(func=cmd_fit_dictionary)

    coeff = sub.add_parser(
        "train-coefficients",
        help="history-only coefficient prediction and center/oracle/predicted report (C5)",
    )
    _add_common(coeff)
    coeff.add_argument("--dictionary", required=True, help="dictionary folder")
    coeff.add_argument("--train-dir", required=True)
    coeff.add_argument("--val-dir", required=True)
    coeff.add_argument("--output", required=True, help="output run folder")
    coeff.add_argument("--predictor", default="linear", choices=PREDICTOR_KINDS)
    coeff.add_argument("--ridge", type=float, default=1e-4)
    coeff.add_argument("--batch-limit", type=int, default=None)
    coeff.add_argument("--batch-size", type=int, default=None)
    coeff.add_argument("--mlp-hidden", type=int, default=64)
    coeff.add_argument("--mlp-epochs", type=int, default=30)
    coeff.add_argument("--mlp-patience", type=int, default=6)
    coeff.add_argument("--mlp-lr", type=float, default=1e-3)
    coeff.add_argument("--mlp-dropout", type=float, default=0.0)
    coeff.add_argument("--auxiliary-weight", type=float, default=0.1)
    coeff.set_defaults(func=cmd_train_coefficients)

    memory = sub.add_parser(
        "build-memory", help="freeze train history keys and optimal coefficients"
    )
    _add_common(memory)
    memory.add_argument("--dictionary", required=True)
    memory.add_argument("--train-dir", required=True)
    memory.add_argument("--output", required=True)
    memory.add_argument("--max-entries", type=int, default=None)
    memory.set_defaults(func=cmd_build_memory)

    forecast = sub.add_parser(
        "train-forecast",
        help="train Retrieve–Adapt and coefficient mixture; export deployment bundle",
    )
    _add_common(forecast)
    forecast.add_argument("--center-checkpoint", required=True)
    for name in ("dictionary", "memory", "train-dir", "val-dir", "output"):
        forecast.add_argument("--" + name, required=True)
    forecast.add_argument(
        "--candidates", type=int, default=8, help="K; use 1 for the matched point baseline"
    )
    forecast.add_argument("--neighbors", type=int, default=16, help="R; use 0 to disable retrieval")
    forecast.add_argument("--hidden", type=int, default=128)
    forecast.add_argument("--max-epochs", type=int, default=None)
    forecast.add_argument("--patience", type=int, default=None)
    forecast.add_argument("--resume", default=None)
    forecast.add_argument("--point-weight", type=float, default=1.0)
    forecast.add_argument("--energy-weight", type=float, default=1.0)
    forecast.add_argument("--anchors", choices=("cluster", "sobol", "random"), default="cluster")
    forecast.add_argument("--uniform-weights", action="store_true")
    forecast.set_defaults(func=cmd_train_forecast)

    evaluate = sub.add_parser("evaluate", help="evaluate a frozen deployment bundle on val/test")
    _add_common(evaluate)
    evaluate.add_argument("--run", required=True)
    evaluate.add_argument("--split", choices=("val", "test"), default="val")
    evaluate.add_argument("--batch-limit", type=int, default=None)
    evaluate.add_argument("--save-predictions", action="store_true")
    evaluate.add_argument(
        "--save-support",
        action="store_true",
        help="also cache the raw mixture for common-grid calibration scores",
    )
    evaluate.set_defaults(func=cmd_evaluate_forecast)

    predict = sub.add_parser(
        "predict", help="forecast from history NPZ containing only traffic_raw and origins"
    )
    _add_common(predict)
    predict.add_argument("--run", required=True)
    predict.add_argument("--history", required=True)
    predict.add_argument("--output", required=True)
    predict.set_defaults(func=cmd_predict)

    profile = sub.add_parser(
        "profile", help="compare complete explicit-mixture and analytic-mean deployment"
    )
    _add_common(profile)
    profile.add_argument("--run", required=True)
    profile.add_argument("--batch-size", type=int, default=1)
    profile.add_argument("--warmup", type=int, default=10)
    profile.add_argument("--iterations", type=int, default=50)
    profile.set_defaults(func=cmd_profile_forecast)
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
    loader = make_physics_loader(bundle, args.split, args.batch_size, shuffle=False, seed=cfg.seed)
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
            raise PhysicsConfigError("--run-id and --resume point at different run directories")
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


# -- C4/C5: residual cache, dictionary and coefficients ---------------------


def _bundle_for_c4(args: argparse.Namespace, cfg: PhysicsConfig, data_root: Path):
    base_cfg = resolve_base_config(cfg, data_root)[1]
    return load_bundle(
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


def _center_context(
    args: argparse.Namespace,
    cfg: PhysicsConfig,
    bundle,
    data_root: Path,
    output_root: Path,
):
    """Load and verify the frozen center checkpoint without training state."""
    from types import SimpleNamespace

    from sbona.training.checkpoint import load_state_dict_strict

    base_cfg = resolve_base_config(cfg, data_root)[1]
    base_checkpoint = resolve_base_checkpoint(cfg, output_root, args.base_checkpoint)
    path = Path(args.center_checkpoint)
    if path.is_dir():
        path = path / "checkpoint_best.pt"
    if not path.is_file():
        raise PhysicsTrainError(f"center checkpoint not found: {path}")
    payload = load_checkpoint(path, map_location="cpu")
    if payload.get("stage") != CENTER_STAGE:
        raise PhysicsTrainError(
            f"center checkpoint {path} has stage {payload.get('stage')!r}; "
            f"expected {CENTER_STAGE!r}"
        )
    if payload.get("model_kind") != CENTER_MODEL_KIND:
        raise PhysicsTrainError("center checkpoint model_kind mismatch")
    model, _ = build_center_model(
        cfg=cfg,
        base_cfg=base_cfg,
        bundle=bundle,
        base_checkpoint=base_checkpoint,
        device=resolve_device(args.device),
    )
    load_state_dict_strict(model, payload["state_dict"], "physics center")
    model.eval()
    model.backbone.set_mode("frozen")
    hashes = center_hashes(
        cfg=cfg, bundle=bundle, base_cfg=base_cfg, base_checkpoint=base_checkpoint
    )
    stored = payload.get("hashes", {})
    for key in (
        "config_hash",
        "center_config_hash",
        "bundle_fingerprint",
        "flow_scaler_hash",
        "node_order_hash",
        "split_hash",
        "window_key",
        "base_checkpoint_hash",
    ):
        if stored.get(key) != hashes.get(key):
            raise PhysicsTrainError(
                f"center checkpoint mismatch for {key}: checkpoint={stored.get(key)!r}, "
                f"current={hashes.get(key)!r}"
            )
    device = resolve_device(args.device)
    return SimpleNamespace(
        model=model,
        graph=bundle.legacy_graph.to(device),
        physical_graph=bundle.graph.to(device),
        stats=bundle.flow_scaler.to(device),
        device=device,
        hashes=hashes,
    )


def _with_batch_size(
    cfg: PhysicsConfig, batch_size: int | None, eval_batch_size: int | None = None
) -> PhysicsConfig:
    if batch_size is None and eval_batch_size is None:
        return cfg
    payload = cfg.to_dict()
    if batch_size is not None:
        payload["training"]["batch_size"] = int(batch_size)
    if eval_batch_size is not None:
        payload["training"]["eval_batch_size"] = int(eval_batch_size)
    return PhysicsConfig.from_dict(payload)


def cmd_export_residuals(args: argparse.Namespace) -> int:
    cfg, data_root, output_root = _load(args)
    cfg = _with_batch_size(cfg, args.batch_size, args.batch_size)
    bundle = _bundle_for_c4(args, cfg, data_root)
    device = resolve_device(args.device)
    ctx = _center_context(args, cfg, bundle, data_root, output_root)
    residual_id = args.residual_id or (
        f"{bundle.dataset}_L{bundle.history}_T{bundle.horizon}_{cfg.center.kind}_s{cfg.seed}"
    )
    root = residual_dir(output_root, bundle.dataset, residual_id)
    center_checkpoint = Path(args.center_checkpoint)
    if center_checkpoint.is_dir():
        center_checkpoint = center_checkpoint / "checkpoint_best.pt"
    summaries = []
    for split in args.splits:
        cache = export_residual_cache(
            ctx,
            cfg=cfg,
            bundle=bundle,
            center_checkpoint=center_checkpoint,
            split=split,
            output_dir=root / split,
            batch_limit=args.batch_limit,
            batch_size=args.batch_size,
        )
        summaries.append(cache.summary())
    document = {
        "schema_version": "physics_residual_export_v1",
        "residual_id": residual_id,
        "root": str(root),
        "center_checkpoint": str(center_checkpoint),
        "center_device": str(device),
        "batch_limit": args.batch_limit,
        "splits": summaries,
    }
    write_json(root / "export.json", document)
    print(json.dumps(document, indent=2, ensure_ascii=False))
    if args.batch_limit is not None:
        print(
            "WARNING: bounded residual export; caches cover only the first "
            f"{args.batch_limit} batch(es) and are not a full split"
        )
    return 0


def cmd_analyze_residuals(args: argparse.Namespace) -> int:
    if args.max_fit_samples < 1:
        raise PhysicsConfigError("--max-fit-samples must be >= 1")
    dimensions = tuple(int(value) for value in str(args.dimensions).split(",") if value.strip())
    if not dimensions or any(value < 1 for value in dimensions):
        raise PhysicsConfigError("--dimensions must be a comma-separated positive list")
    train = load_residual_cache(args.train_dir)
    val = load_residual_cache(args.val_dir)
    for key in ("center_checkpoint_hash", "dataset", "bundle_fingerprint"):
        if train.identity.get(key) != val.identity.get(key):
            raise PhysicsConfigError(f"train/val residual caches differ on {key}; re-export both")
    document = analyze_residuals(
        train,
        val,
        dimensions=dimensions,
        max_fit_samples=args.max_fit_samples,
        seed=args.seed,
    )
    output = Path(args.output) if args.output else Path(args.val_dir).parent / "analysis"
    table = write_residual_analysis(output, document)
    print(f"analysis: {output}")
    print(f"table: {table}")
    best = min(
        (row for row in document["rows"] if row["val_reconstruction_mae"] is not None),
        key=lambda row: row["val_reconstruction_mae"],
        default=None,
    )
    if best is not None:
        print(
            "best val reconstruction MAE: "
            f"{best['val_reconstruction_mae']:.6f} at M={best['dimension']} "
            f"(with_mean={best['with_mean']})"
        )
    return 0


def cmd_train_base(args):
    from sbona.physics.base import train_base

    cfg, data_root, output_root = _load(args)
    bundle = _bundle_for_c4(args, cfg, data_root)
    base_cfg = resolve_base_config(cfg, data_root)[1]
    path = train_base(
        cfg,
        base_cfg,
        bundle,
        output_root / "base" / (args.run_id or "default"),
        resolve_device(args.device),
        epochs=args.max_epochs,
        patience=args.patience,
        smoke_batches=args.smoke_batches,
        resume=args.resume,
    )
    print(f"base checkpoint: {path}")
    return 0


def cmd_init_dictionary(args: argparse.Namespace) -> int:
    cfg, data_root, output_root = _load(args)
    bundle = _bundle_for_c4(args, cfg, data_root)
    train = load_residual_cache(args.train_dir)
    if train.split != "train":
        raise PhysicsConfigError("init-dictionary requires a train residual cache")
    assert_cache_matches_bundle(train, bundle)
    output = Path(args.output)
    if args.regions < 1 or args.atoms % args.regions != 0:
        raise PhysicsConfigError("total atoms must be divisible by positive regions")
    atom_count = int(args.atoms) // int(args.regions)
    if args.kind == "cluster" and int(args.clusters) != atom_count:
        raise PhysicsConfigError("static cluster baseline requires clusters = atoms / regions")
    if args.kind != "physics" and args.initialization != "manual":
        raise PhysicsConfigError("--initialization applies only to --kind physics")
    if args.kind == "physics":
        if args.initialization == "manual":
            dictionary = dynamics_dictionary(manual_dynamics(atom_count), seed=int(args.seed))
        else:
            future = None
            if args.initialization == "physics":
                future = align_descriptors(
                    future_descriptors(bundle, "train"), bundle, "train", train
                )
            init = cluster_residuals(
                train,
                config=ClusteringConfig(
                    clusters=int(args.clusters),
                    mode=args.initialization,
                    seed=int(args.seed),
                    representation=args.cluster_features,
                    shape_normalize=args.shape_normalize,
                ),
                future=future,
            )
            dictionary = cluster_dynamics_dictionary(
                init,
                bundle,
                train,
                atoms=atom_count,
                epochs=int(args.init_epochs),
                max_samples_per_cluster=int(args.max_cluster_samples),
                ridge=float(args.ridge),
                seed=int(args.seed),
                device=resolve_device(args.device),
            )
            write_json(
                output / "initialization.json", dictionary.metadata["operator_initialization"]
            )
    elif args.kind == "cluster":
        history = align_descriptors(history_descriptors(bundle, "train"), bundle, "train", train)
        future = (
            align_descriptors(future_descriptors(bundle, "train"), bundle, "train", train)
            if args.mode == "physics"
            else None
        )
        init = cluster_residuals(
            train,
            config=ClusteringConfig(
                clusters=int(args.clusters),
                mode=args.mode,
                seed=int(args.seed),
                stability_seeds=(int(args.seed), int(args.seed) + 1, int(args.seed) + 2),
                representation=args.cluster_features,
                shape_normalize=args.shape_normalize,
            ),
            history=history,
            future=future,
        )
        dictionary = cluster_dictionary(init, seed=int(args.seed))
        write_json(output / "initialization.json", init.to_dict())
    elif args.kind == "random":
        from sbona.physics.dictionary import random_dictionary

        dictionary = random_dictionary(
            out_steps=bundle.horizon,
            num_nodes=bundle.num_nodes,
            count=atom_count,
            seed=int(args.seed),
        )
    elif args.kind == "pca":
        from sbona.physics.dictionary import pca_dictionary
        from sbona.physics.residuals import fit_pca_basis

        pca = fit_pca_basis(train, dimension=atom_count, seed=int(args.seed))
        dictionary = pca_dictionary(
            torch.from_numpy(pca.components),
            template_shape=pca.shape,
            seed=int(args.seed),
        )
    if args.regions > 1:
        from sbona.physics.regions import graph_regions, regionalize_dictionary

        dictionary = regionalize_dictionary(dictionary, graph_regions(bundle.graph, args.regions))
    dictionary.metadata.update(
        {
            "source_cache": dict(train.identity),
            **cache_evaluation_scope([train], bundle),
        }
    )
    dictionary.save(output)
    summary = {
        "kind": dictionary.kind,
        "count": dictionary.count,
        "names": list(dictionary.names),
        "identity": dictionary.identity(),
        "output": str(output),
        **cache_evaluation_scope([train], bundle, args.batch_limit),
    }
    if args.val_dir:
        from sbona.physics.coefficients import evaluate_split

        val = load_residual_cache(args.val_dir)
        metrics = evaluate_split(
            dictionary,
            bundle,
            val,
            cfg,
            device=resolve_device(args.device),
            ridge=float(args.ridge),
            batch_limit=args.batch_limit,
        )
        summary["val"] = {"center": metrics["center"], "oracle": metrics["oracle"]}
        summary.update(cache_evaluation_scope([train, val], bundle, args.batch_limit))
        write_json(output / "initialization_report.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_project_residuals(args: argparse.Namespace) -> int:
    from sbona.physics.coefficients import evaluate_split, project_cache

    cfg, data_root, output_root = _load(args)
    bundle = _bundle_for_c4(args, cfg, data_root)
    dictionary = Dictionary.load(args.dictionary)
    cache = load_residual_cache(args.residuals)
    device = resolve_device(args.device)
    pass_result = project_cache(
        dictionary,
        bundle,
        cache,
        cfg,
        device=device,
        ridge=float(args.ridge),
        batch_limit=args.batch_limit,
    )
    metrics = evaluate_split(
        dictionary,
        bundle,
        cache,
        cfg,
        device=device,
        ridge=float(args.ridge),
        batch_limit=args.batch_limit,
    )
    document = {
        "schema_version": "physics_projection_v1",
        "split": cache.split,
        "dictionary": dictionary.identity(),
        "cache": dict(cache.identity),
        "ridge": float(args.ridge),
        "center": metrics["center"],
        "oracle": metrics["oracle"],
        "diagnostics": pass_result.diagnostics,
        "counts": metrics["center"].get("counts", {}),
        **cache_evaluation_scope([cache], bundle, args.batch_limit),
    }
    output = Path(args.output)
    write_json(output / "projection.json", document)
    print(
        "oracle raw MAE: "
        f"{metrics['oracle'].get('raw_mae_all')} "
        f"(center {metrics['center'].get('raw_mae_all')})"
    )
    print(f"report: {output / 'projection.json'}")
    return 0


def cmd_fit_dictionary(args: argparse.Namespace) -> int:
    from sbona.physics.coefficients import evaluate_split

    cfg, data_root, output_root = _load(args)
    bundle = _bundle_for_c4(args, cfg, data_root)
    dictionary = Dictionary.load(args.dictionary)
    train = load_residual_cache(args.train_dir)
    if train.split != "train":
        raise PhysicsConfigError("fit-dictionary requires a train residual cache")
    assert_cache_matches_bundle(train, bundle)
    assert_dictionary_matches_cache(dictionary, train)
    fit_kwargs = dict(
        epochs=int(args.epochs),
        learning_rate=float(args.learning_rate),
        ridge=float(args.ridge),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
    )
    if dictionary.physics is not None or dictionary.dynamics is not None:
        trained = fit_conditional_dictionary(
            dictionary,
            bundle,
            train,
            device=resolve_device(args.device),
            **fit_kwargs,
        )
    else:
        trained = fit_dictionary_templates(
            dictionary,
            torch.from_numpy(train.residual),
            torch.from_numpy(train.valid),
            **fit_kwargs,
        )
    trained.metadata.update(
        {
            "source_cache": dict(train.identity),
            **cache_evaluation_scope([train], bundle),
        }
    )
    output = Path(args.output)
    trained.save(output)
    device = resolve_device(args.device)
    report: dict[str, Any] = {
        "schema_version": "physics_dictionary_fit_v1",
        "dictionary": trained.identity(),
        "train_cache": dict(train.identity),
        **cache_evaluation_scope([train], bundle),
        "train": evaluate_split(
            trained, bundle, train, cfg, device=device, ridge=float(args.ridge)
        ),
    }
    if args.val_dir:
        val = load_residual_cache(args.val_dir)
        report["val"] = evaluate_split(
            trained, bundle, val, cfg, device=device, ridge=float(args.ridge)
        )
        report.update(cache_evaluation_scope([train, val], bundle))
    write_json(output / "fit_report.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_train_coefficients(args: argparse.Namespace) -> int:
    cfg, data_root, output_root = _load(args)
    cfg = _with_batch_size(cfg, args.batch_size, args.batch_size)
    bundle = _bundle_for_c4(args, cfg, data_root)
    dictionary = Dictionary.load(args.dictionary)
    train = load_residual_cache(args.train_dir)
    val = load_residual_cache(args.val_dir)
    result = train_coefficients(
        dictionary,
        bundle,
        train,
        val,
        cfg,
        device=resolve_device(args.device),
        kind=args.predictor,
        ridge=float(args.ridge),
        batch_limit=args.batch_limit,
        mlp_hidden=int(args.mlp_hidden),
        mlp_epochs=int(args.mlp_epochs),
        mlp_patience=int(args.mlp_patience),
        mlp_lr=float(args.mlp_lr),
        mlp_dropout=float(args.mlp_dropout),
        auxiliary_weight=float(args.auxiliary_weight),
        seed=int(cfg.seed),
    )
    document = result["document"]
    output = Path(args.output)
    predictor_path = save_predictor(output, result["predictor"])
    document["predictor_file"] = str(predictor_path)
    document["output"] = str(output)
    write_coefficients(output, document)
    methods = document["methods"]
    print(
        "val raw MAE: "
        f"center={methods['center'].get('raw_mae_all')} "
        f"oracle={methods['oracle'].get('raw_mae_all')} "
        f"predicted={methods['predicted'].get('raw_mae_all')}"
    )
    print(f"report: {output / 'coefficients.json'}")
    print(f"predictor: {predictor_path}")
    return 0


def cmd_build_memory(args):
    from sbona.physics.memory import build_memory

    cfg, data_root, _ = _load(args)
    bundle = _bundle_for_c4(args, cfg, data_root)
    memory = build_memory(
        Dictionary.load(args.dictionary),
        bundle,
        load_residual_cache(args.train_dir),
        cfg,
        device=resolve_device(args.device),
        max_entries=args.max_entries,
        seed=cfg.seed,
    )
    memory.save(args.output)
    print(f"memory: {args.output} ({len(memory.origins)} training entries)")
    return 0


def cmd_train_forecast(args):
    from sbona.physics.forecast import train_forecast
    from sbona.physics.identity import file_sha256
    from sbona.physics.memory import CoefficientMemory

    cfg, data_root, output_root = _load(args)
    bundle = _bundle_for_c4(args, cfg, data_root)
    train, val = load_residual_cache(args.train_dir), load_residual_cache(args.val_dir)
    checkpoint = Path(args.center_checkpoint)
    if checkpoint.is_dir():
        checkpoint /= "checkpoint_best.pt"
    if file_sha256(checkpoint) != train.identity["center_checkpoint_hash"]:
        raise ValueError("forecast center checkpoint does not match residuals")
    context = _center_context(args, cfg, bundle, data_root, output_root)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()) and args.resume is None:
        raise ValueError(f"forecast output already contains files: {output}")
    _, document = train_forecast(
        context.model,
        Dictionary.load(args.dictionary),
        CoefficientMemory.load(args.memory),
        bundle,
        train,
        val,
        cfg,
        resolve_base_config(cfg, data_root)[1],
        output,
        device=resolve_device(args.device),
        candidates=args.candidates,
        neighbors=args.neighbors,
        hidden=args.hidden,
        epochs=args.max_epochs,
        patience=args.patience,
        point_weight=args.point_weight,
        energy_weight=args.energy_weight,
        anchors=args.anchors,
        uniform_weights=args.uniform_weights,
        resume=args.resume,
    )
    print(f"forecast: {output}; validation deployed MAE: {document['best_val_raw_mae']}")
    return 0


def cmd_evaluate_forecast(args):
    from sbona.physics.forecast import evaluate_forecast, load_forecaster

    cfg, data_root, _ = _load(args)
    bundle = _bundle_for_c4(args, cfg, data_root)
    model, document = load_forecaster(args.run, bundle, resolve_device(args.device))
    if cfg.to_dict() != document["config"]:
        # Tuple/list normalisation is handled by PhysicsConfig itself.
        if cfg.hash != PhysicsConfig.from_dict(document["config"]).hash:
            raise ValueError("evaluation config differs from trained forecast config")
    destination = Path(args.run)
    prediction_path = (
        destination / f"predictions_{args.split}.npz"
        if args.save_predictions or args.save_support
        else None
    )
    metrics = evaluate_forecast(
        model,
        bundle,
        args.split,
        cfg,
        device=resolve_device(args.device),
        batch_limit=args.batch_limit,
        predictions=prediction_path,
        save_support=args.save_support,
        metadata={
            "model_sha256": document["model_sha256"],
            "bundle_fingerprint": bundle.identity["bundle_fingerprint"],
        },
    )
    metrics["scientific"] = metrics["scientific"] and document["scientific"]
    write_json(destination / f"metrics_{args.split}.json", metrics)
    print(json.dumps(metrics, indent=2, default=str))
    return 0


def cmd_profile_forecast(args):
    from sbona.evaluation.profiler import measure_latency
    from sbona.physics.forecast import load_forecaster

    cfg, data_root, _ = _load(args)
    bundle = _bundle_for_c4(args, cfg, data_root)
    device = resolve_device(args.device)
    model, _ = load_forecaster(args.run, bundle, device)
    sample = next(iter(make_physics_loader(bundle, "val", args.batch_size)))
    inp = move_physics_sample(sample, device).physics_input
    graph, physical, scaler = (
        bundle.legacy_graph.to(device),
        bundle.graph.to(device),
        bundle.flow_scaler.to(device),
    )

    def analytic():
        return model(inp, graph, physical, scaler, variance=False)["mean"]

    def explicit():
        return model(inp, graph, physical, scaler, variance=False, explicit_mean=True)["mean"]

    with torch.no_grad():
        a, b = analytic(), explicit()
        difference = (a - b).abs()
        report = {
            "batch_size": args.batch_size,
            "device": str(device),
            "mean_max_absolute_error": float(difference.max()),
            "mean_relative_l2_error": float((a - b).norm() / b.norm().clamp_min(1e-8)),
            "analytic": measure_latency(analytic, args.warmup, args.iterations, device),
            "explicit": measure_latency(explicit, args.warmup, args.iterations, device),
            "includes": "history descriptors, retrieval, backbone, center, coefficient head, synthesis",
        }
    write_json(Path(args.run) / "profile.json", report)
    print(json.dumps(report, indent=2))
    return 0


def cmd_predict(args):
    import numpy as np

    from sbona.physics.data import move_physics_input
    from sbona.physics.forecast import input_from_history, load_forecaster

    cfg, data_root, _ = _load(args)
    bundle = _bundle_for_c4(args, cfg, data_root)
    device = resolve_device(args.device)
    model, _ = load_forecaster(args.run, bundle, device)
    with np.load(args.history, allow_pickle=False) as archive:
        if set(archive.files) != {"traffic_raw", "origins"}:
            raise ValueError("history NPZ must contain only traffic_raw and origins")
        inp = input_from_history(archive["traffic_raw"], archive["origins"], bundle)
    inp = move_physics_input(inp, device)
    with torch.no_grad():
        result = model(
            inp,
            bundle.legacy_graph.to(device),
            bundle.graph.to(device),
            bundle.flow_scaler.to(device),
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        origins=inp.origins.cpu().numpy(),
        **{
            key: result[key].cpu().numpy()
            for key in ("mean", "variance", "coefficients", "weights")
        },
    )
    print(f"predictions: {output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    batch_size = getattr(args, "batch_size", None)
    if batch_size is not None and batch_size < 1:
        parser.error("--batch-size must be >= 1")
    smoke = getattr(args, "smoke_batches", None)
    if smoke is not None and smoke < 1:
        parser.error("--smoke-batches must be >= 1")
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
