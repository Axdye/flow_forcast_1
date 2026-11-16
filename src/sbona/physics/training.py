"""Physics center training, checkpointing and deployed validation.

Selection uses the deployed raw MAE of the *center* on the validation split.
The frozen Base prediction is measured in the same pass, so every logged epoch
contains a like-for-like Base/Center pair.  No target ever enters the center
forward.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from sbona.backbones import build_backbone
from sbona.config import Config, load_config
from sbona.data.manifest import sha256_array
from sbona.evaluation.artifacts import RunArtifacts, collect_environment
from sbona.evaluation.metrics import MetricAccumulator
from sbona.physics.center import PhysicsCenter
from sbona.physics.config import PhysicsConfig, load_physics_config
from sbona.physics.data import (
    PhysicsBundle,
    make_physics_loader,
    move_physics_sample,
)
from sbona.physics.evaluation import (
    append_experiment_rows,
    center_experiment_rows,
    physics_metrics_document,
    write_physics_metrics,
)
from sbona.training.checkpoint import (
    CheckpointError,
    checkpoint_sha256,
    load_checkpoint,
    load_state_dict_strict,
    restore_rng_state,
    save_checkpoint,
    validate_resume,
)
from sbona.training.stages import build_optimizer, parameter_report
from sbona.training.trainer import backbone_identity_hash

CENTER_STAGE = "PHYS_CENTER"
CENTER_MODEL_KIND = "physics_center"
CENTER_RESUME_KEYS = (
    "center_config_hash",
    "bundle_fingerprint",
    "raw_array_hash",
    "training_array_hash",
    "node_order_hash",
    "split_hash",
    "window_key",
    "flow_scaler_hash",
    "qov_scaler_hash",
    "graph_variant_hash",
    "fd_hash",
    "backbone_identity_hash",
    "base_checkpoint_hash",
    "num_nodes",
    "channels",
    "seed",
)


class PhysicsTrainError(RuntimeError):
    """Raised for an invalid base checkpoint or training configuration."""


def resolve_base_config(cfg: PhysicsConfig, data_root: str | Path) -> tuple[Path, Config]:
    path = Path(cfg.base.config_file)
    if not path.is_absolute():
        path = Path(data_root) / path
    if not path.is_file():
        raise PhysicsTrainError(
            f"base.config_file not found: {path}; point it at the legacy config "
            "generated inside the bundle (e.g. PEMS08/configs/staeformer_L12_T12_s11.json)"
        )
    base_cfg = load_config(path)
    if base_cfg.seed != cfg.seed:
        raise PhysicsTrainError("base config seed must match the physics seed")
    if base_cfg.data.dataset != cfg.bundle.dataset:
        raise PhysicsTrainError(
            f"base config dataset {base_cfg.data.dataset!r} != bundle dataset "
            f"{cfg.bundle.dataset!r}"
        )
    if base_cfg.data.input_steps != cfg.bundle.history:
        raise PhysicsTrainError(
            f"base config L={base_cfg.data.input_steps} != bundle L={cfg.bundle.history}"
        )
    if base_cfg.data.output_steps != cfg.bundle.horizon:
        raise PhysicsTrainError(
            f"base config T={base_cfg.data.output_steps} != bundle T={cfg.bundle.horizon}"
        )
    if base_cfg.data.steps_per_day != cfg.bundle.steps_per_day:
        raise PhysicsTrainError(
            f"base config steps_per_day={base_cfg.data.steps_per_day} != "
            f"bundle {cfg.bundle.steps_per_day}"
        )
    if base_cfg.data.day_of_week:
        raise PhysicsTrainError(
            "base config enables day_of_week, but this bundle has no verified weekdays"
        )
    if base_cfg.backbone.dow_embedding_dim != 0:
        raise PhysicsTrainError(
            "base config must set backbone.dow_embedding_dim=0 when weekdays are unavailable"
        )
    return path, base_cfg


def resolve_base_checkpoint(
    cfg: PhysicsConfig,
    output_root: str | Path,
    explicit: str | Path | None = None,
) -> Path:
    if explicit is not None:
        # CLI paths are resolved against the working directory, like every
        # other command-line argument.
        path = Path(explicit)
    elif cfg.base.checkpoint is not None:
        path = Path(cfg.base.checkpoint)
        if not path.is_absolute():
            # A checkpoint recorded in the config is relative to the run root.
            path = Path(output_root) / path
    else:
        raise PhysicsTrainError(
            "no base checkpoint; pass --base-checkpoint (Stage-A checkpoint_best.pt) "
            "or set base.checkpoint in the physics config"
        )
    if path.is_dir():
        path = path / "checkpoint_best.pt"
    if not path.is_file():
        raise PhysicsTrainError(f"base checkpoint not found: {path}")
    return path


def verify_base_checkpoint(
    bundle: PhysicsBundle,
    base_cfg: Config,
    payload: dict[str, Any],
    path: str | Path,
) -> None:
    """Refuse a Stage-A checkpoint trained on different data or architecture."""
    stage = payload.get("stage")
    if stage != "A":
        raise PhysicsTrainError(
            f"base checkpoint {path} has stage {stage!r}; expected a Stage-A 'A' checkpoint"
        )
    stored = payload.get("hashes", {})
    expected = {
        "backbone_identity_hash": backbone_identity_hash(base_cfg),
        "data_hash": sha256_array(bundle.flow),
        "valid_hash": sha256_array(bundle.flow_valid.astype(np.uint8)),
        "graph_hash": bundle.legacy_graph.graph_hash,
        "split_hash": bundle.identity["split_hash"],
        "scaler_hash": bundle.identity["flow_scaler_hash"],
        "num_nodes": int(bundle.num_nodes),
    }
    for key, value in expected.items():
        if stored.get(key) != value:
            raise PhysicsTrainError(
                f"base checkpoint mismatch for {key}: checkpoint={stored.get(key)!r}, "
                f"bundle={value!r}. Train the Base on this bundle/config, or pass the "
                "matching --base-checkpoint."
            )
    resolved = payload.get("resolved_config") or {}
    data_section = resolved.get("data", {})
    if data_section.get("dataset") != bundle.dataset:
        raise PhysicsTrainError(
            f"base checkpoint dataset {data_section.get('dataset')!r} != {bundle.dataset!r}"
        )
    if int(data_section.get("input_steps", -1)) != bundle.history:
        raise PhysicsTrainError("base checkpoint input_steps differs from the bundle")
    if int(data_section.get("output_steps", -1)) != bundle.horizon:
        raise PhysicsTrainError("base checkpoint output_steps differs from the bundle")


def center_hashes(
    *,
    cfg: PhysicsConfig,
    bundle: PhysicsBundle,
    base_cfg: Config,
    base_checkpoint: Path,
) -> dict[str, Any]:
    return {
        "config_hash": cfg.hash,
        "center_config_hash": cfg.center_identity_hash(bundle.num_nodes),
        **bundle.identity,
        "backbone_identity_hash": backbone_identity_hash(base_cfg),
        "base_checkpoint_hash": checkpoint_sha256(base_checkpoint),
        "num_nodes": int(bundle.num_nodes),
        "input_steps": int(bundle.history),
        "output_steps": int(bundle.horizon),
        "channels": list(cfg.center.channels),
        "seed": int(cfg.seed),
    }


def build_center_model(
    *,
    cfg: PhysicsConfig,
    base_cfg: Config,
    bundle: PhysicsBundle,
    base_checkpoint: str | Path,
    device: torch.device,
) -> tuple[PhysicsCenter, dict[str, Any]]:
    """Load the Stage-A backbone, verify it against the bundle, build the center."""
    base_checkpoint = Path(base_checkpoint)
    payload = load_checkpoint(base_checkpoint, map_location="cpu")
    verify_base_checkpoint(bundle, base_cfg, payload, base_checkpoint)
    backbone = build_backbone(
        base_cfg.backbone,
        num_nodes=bundle.num_nodes,
        in_steps=bundle.history,
        out_steps=bundle.horizon,
        steps_per_day=bundle.steps_per_day,
    )
    load_state_dict_strict(backbone, payload["state_dict"], "base backbone")
    backbone.set_mode("frozen")
    backbone.to(device)
    center = PhysicsCenter(
        backbone,
        channels=cfg.center.channels,
        in_steps=bundle.history,
        out_steps=bundle.horizon,
        num_nodes=bundle.num_nodes,
        hidden_dim=cfg.center.hidden_dim,
        temporal_dim=cfg.center.temporal_dim,
        temporal_kernel=cfg.center.temporal_kernel,
        head_hidden_dim=cfg.center.head_hidden_dim,
        dropout=cfg.center.dropout,
        zero_init=cfg.center.zero_init,
        spatial_context=cfg.center.spatial_context,
    ).to(device)
    return center, payload


def center_run_dir(output_root: str | Path, cfg: PhysicsConfig, run_id: str | None) -> Path:
    if run_id:
        return Path(output_root) / "center" / run_id
    return (
        Path(output_root)
        / "center"
        / cfg.bundle.dataset
        / f"L{cfg.bundle.history}_T{cfg.bundle.horizon}"
        / cfg.center.kind
        / f"s{cfg.seed}"
    )


@dataclass
class CenterTrainResult:
    run_dir: Path
    best_checkpoint: Path | None
    latest_checkpoint: Path | None
    best_metric: float | None
    epochs_run: int


def _epoch_seed(base_seed: int, epoch: int) -> int:
    return int(base_seed + 100_003 * epoch)


def _masked_mse(pred: Tensor, target: Tensor, valid: Tensor) -> tuple[Tensor, int]:
    if pred.shape != target.shape or pred.shape != valid.shape:
        raise PhysicsTrainError("pred/target/valid shapes must match")
    mask = valid.float()
    count = int(mask.sum().item())
    if count == 0:
        return pred.new_zeros(()), 0
    loss = (((pred - target) ** 2) * mask).sum() / count
    return loss, count


class CenterTrainer:
    """Train only the projector/qov encoder/shared residual head."""

    def __init__(
        self,
        cfg: PhysicsConfig,
        base_cfg: Config,
        bundle: PhysicsBundle,
        base_checkpoint: str | Path,
        run: RunArtifacts,
        device: torch.device,
    ) -> None:
        self.cfg = cfg
        self.base_cfg = base_cfg
        self.bundle = bundle
        self.run = run
        self.device = device
        self.base_checkpoint = Path(base_checkpoint)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.stats = bundle.flow_scaler.to(device)
        self.graph = bundle.legacy_graph.to(device)
        self.physical_graph = bundle.graph.to(device)

        self.model, payload = build_center_model(
            cfg=cfg,
            base_cfg=base_cfg,
            bundle=bundle,
            base_checkpoint=base_checkpoint,
            device=device,
        )
        self.optimizer = build_optimizer(
            self.model,
            cfg.training.lr,
            cfg.training.weight_decay,
        )
        self.hashes = center_hashes(
            cfg=cfg,
            bundle=bundle,
            base_cfg=base_cfg,
            base_checkpoint=self.base_checkpoint,
        )
        self.base_checkpoint_payload = payload
        self._val_loader = make_physics_loader(
            bundle,
            "val",
            cfg.training.eval_batch_size,
            shuffle=False,
            seed=cfg.seed,
            num_workers=cfg.training.num_workers,
        )

    # -- data ---------------------------------------------------------------

    def _train_loader(self, epoch: int):
        return make_physics_loader(
            self.bundle,
            "train",
            self.cfg.training.batch_size,
            shuffle=True,
            seed=_epoch_seed(self.cfg.seed, epoch),
            num_workers=self.cfg.training.num_workers,
        )

    # -- train/validate -----------------------------------------------------

    def _train_epoch(self, epoch: int, smoke_batches: int | None = None) -> tuple[float, int, int]:
        self.model.train()
        loader = self._train_loader(epoch)
        total_loss = 0.0
        total_count = 0
        steps = 0
        for batch_index, sample in enumerate(loader):
            if smoke_batches is not None and batch_index >= smoke_batches:
                break
            moved = move_physics_sample(sample, self.device)
            target_z = self.stats.standardize(moved.target.values_raw)
            self.optimizer.zero_grad(set_to_none=True)
            output = self.model(moved.physics_input, self.graph, self.physical_graph, self.stats)
            loss, count = _masked_mse(output.center_pred_z, target_z, moved.target.valid)
            if count == 0:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                self.cfg.training.gradient_clip,
            )
            self.optimizer.step()
            steps += 1
            total_loss += float(loss.detach()) * count
            total_count += count
        return total_loss / max(total_count, 1), total_count, steps

    @torch.no_grad()
    def validate(self, smoke_batches: int | None = None) -> dict[str, Any]:
        self.model.eval()
        self.backbone_eval()
        base_acc = MetricAccumulator(
            self.cfg.evaluation.mape_min_abs_target,
            self.cfg.evaluation.horizons,
            collect_per_sample=True,
        )
        center_acc = MetricAccumulator(
            self.cfg.evaluation.mape_min_abs_target,
            self.cfg.evaluation.horizons,
            collect_per_sample=True,
        )
        z_sum = 0.0
        z_count = 0
        for batch_index, sample in enumerate(self._val_loader):
            if smoke_batches is not None and batch_index >= smoke_batches:
                break
            moved = move_physics_sample(sample, self.device)
            output = self.model(moved.physics_input, self.graph, self.physical_graph, self.stats)
            target_z = self.stats.standardize(moved.target.values_raw)
            _, count = _masked_mse(output.center_pred_z, target_z, moved.target.valid)
            if count:
                z_sum += float(
                    (((output.center_pred_z - target_z) ** 2) * moved.target.valid.float()).sum()
                )
                z_count += count
            base_acc.update(
                output.base_pred_raw,
                moved.target.values_raw,
                moved.target.valid,
                envelope=self.stats.envelope,
                sample_ids=moved.target.sample_ids,
            )
            center_acc.update(
                output.center_pred_raw,
                moved.target.values_raw,
                moved.target.valid,
                envelope=self.stats.envelope,
                sample_ids=moved.target.sample_ids,
            )
        return {
            "base": base_acc.result(),
            "center": center_acc.result(),
            "center_z_mse": (z_sum / z_count) if z_count else None,
        }

    def backbone_eval(self) -> None:
        """The frozen backbone must stay in eval mode in every phase."""
        self.model.backbone.set_mode("frozen")

    # -- checkpoints --------------------------------------------------------

    def _payload(
        self,
        *,
        epoch: int,
        global_step: int,
        best_metric: float | None,
        patience_counter: int,
        parent_checkpoint_hash: str | None,
    ) -> dict[str, Any]:
        return {
            "stage": CENTER_STAGE,
            "base_smoke_batches": self.base_checkpoint_payload.get("smoke_batches"),
            "model_kind": CENTER_MODEL_KIND,
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": None,
            "amp": None,
            "epoch": int(epoch),
            "global_step": int(global_step),
            "best_metric": best_metric,
            "patience_counter": int(patience_counter),
            "resolved_config": self.cfg.to_dict(),
            "base_config": self.base_cfg.to_dict(),
            "hashes": self.hashes,
            "upstream_lock_hash": None,
            "parent_checkpoint_hash": parent_checkpoint_hash,
            "parameter_report": parameter_report(self.model),
            "center_parameter_report": self.model.trainable_parameter_report(),
        }

    def load_weights(self, path: str | Path) -> None:
        payload = load_checkpoint(path, map_location=self.device)
        if payload.get("stage") != CENTER_STAGE:
            raise CheckpointError(f"expected stage {CENTER_STAGE}, got {payload.get('stage')!r}")
        load_state_dict_strict(self.model, payload["state_dict"], "physics center")
        self.model.backbone.set_mode("frozen")

    # -- fit ----------------------------------------------------------------

    def fit(
        self,
        resume: str | Path | None = None,
        max_epochs: int | None = None,
        patience_override: int | None = None,
        smoke_batches: int | None = None,
    ) -> CenterTrainResult:
        max_epochs = max_epochs or self.cfg.training.max_epochs
        patience = patience_override or self.cfg.training.patience
        if smoke_batches is not None and smoke_batches < 1:
            raise PhysicsTrainError("smoke_batches must be >= 1 when provided")
        start_epoch = 0
        best_metric: float | None = None
        patience_counter = 0
        global_step = 0
        parent_hash = checkpoint_sha256(self.base_checkpoint)
        if resume is not None:
            payload = load_checkpoint(resume, map_location=self.device)
            if payload.get("smoke_batches") is not None and smoke_batches is None:
                raise PhysicsTrainError("cannot resume a smoke center as a scientific run")
            if payload.get("stage") != CENTER_STAGE:
                raise CheckpointError(
                    f"expected stage {CENTER_STAGE}, got {payload.get('stage')!r}"
                )
            validate_resume(payload, self.hashes, keys=CENTER_RESUME_KEYS)
            load_state_dict_strict(self.model, payload["state_dict"], "physics center")
            self.optimizer.load_state_dict(payload["optimizer"])
            start_epoch = int(payload["epoch"]) + 1
            best_metric = payload.get("best_metric")
            patience_counter = int(payload.get("patience_counter", 0))
            global_step = int(payload.get("global_step", 0))
            parent_hash = checkpoint_sha256(resume)
            restore_rng_state(payload["rng"])
            self.model.backbone.set_mode("frozen")

        self.run.write_resolved_config(self.cfg.to_yaml())
        started = time.perf_counter()
        latest: Path | None = None
        best_path = self.run.path("checkpoint_best.pt") if resume is not None else None
        if best_path is not None and not best_path.is_file():
            raise PhysicsTrainError(
                "resume requires the original run directory and best checkpoint"
            )
        epochs_run = 0
        for epoch in range(start_epoch, max_epochs):
            train_loss, count, steps = self._train_epoch(epoch, smoke_batches)
            if count == 0 or steps == 0:
                raise PhysicsTrainError(
                    "no valid training samples in an epoch; refusing to optimize"
                )
            global_step += steps
            metrics = self.validate(smoke_batches)
            metric = metrics["center"].get("raw_mae_all")
            if metric is None:
                raise PhysicsTrainError(
                    "validation center raw MAE is undefined; refusing to select a checkpoint"
                )
            improved = best_metric is None or metric < best_metric - self.cfg.training.min_delta
            if improved:
                best_metric = float(metric)
                patience_counter = 0
            else:
                patience_counter += 1
            payload = self._payload(
                epoch=epoch,
                global_step=global_step,
                best_metric=best_metric,
                patience_counter=patience_counter,
                parent_checkpoint_hash=parent_hash,
            )
            payload["smoke_batches"] = smoke_batches
            latest = save_checkpoint(self.run.path("checkpoint_latest.pt"), payload)
            if improved:
                best_path = save_checkpoint(self.run.path("checkpoint_best.pt"), payload)
            epochs_run += 1
            self.run.log_train(
                {
                    "stage": CENTER_STAGE,
                    "epoch": epoch,
                    "elapsed_seconds": time.perf_counter() - started,
                    "train_z_mse": train_loss,
                    "train_valid_elements": count,
                    "optimizer_steps": steps,
                    "smoke_batches": smoke_batches,
                    "val": metrics,
                    "best_metric": best_metric,
                    "patience_counter": patience_counter,
                    "gpu_peak_mb": (
                        torch.cuda.max_memory_allocated(self.device) / (1024**2)
                        if self.device.type == "cuda"
                        else None
                    ),
                }
            )
            if patience_counter >= patience:
                break
        return CenterTrainResult(
            run_dir=self.run.run_dir,
            best_checkpoint=best_path,
            latest_checkpoint=latest,
            best_metric=best_metric,
            epochs_run=epochs_run,
        )


# ---------------------------------------------------------------------------
# Command-side helpers
# ---------------------------------------------------------------------------


def read_physics_config(path: str | Path) -> PhysicsConfig:
    return load_physics_config(path)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_run_manifest(
    *,
    cfg: PhysicsConfig,
    base_cfg: Config,
    base_config_path: Path,
    base_checkpoint: Path,
    bundle: PhysicsBundle,
    run: RunArtifacts,
    hashes: dict[str, Any],
    smoke_batches: int | None = None,
) -> dict[str, Any]:
    environment = collect_environment()
    scope = "full_split" if smoke_batches is None else "limited_smoke"
    manifest = {
        "stage": CENTER_STAGE,
        "status": "running",
        "created_at": _now(),
        "run_dir": str(run.run_dir),
        "dataset": bundle.dataset,
        "input_steps": bundle.history,
        "output_steps": bundle.horizon,
        "channels": list(cfg.center.channels),
        "center_kind": cfg.center.kind,
        "seed": int(cfg.seed),
        "config_hash": cfg.hash,
        "config": cfg.to_dict(),
        "evaluation_scope": scope,
        "smoke_batches": smoke_batches,
        "base_config_path": str(base_config_path),
        "base_config": base_cfg.to_dict(),
        "base_checkpoint": str(base_checkpoint),
        "identity": dict(bundle.identity),
        "hashes": dict(hashes),
        "environment": environment,
    }
    run.write_manifest(manifest)
    return manifest


def finish_center_run(
    *,
    cfg: PhysicsConfig,
    bundle: PhysicsBundle,
    run: RunArtifacts,
    output_root: Path,
    manifest: dict[str, Any],
    trainer: CenterTrainer,
    best_checkpoint: Path,
    base_checkpoint: Path,
    best_metric: float | None,
    epochs_run: int,
    smoke_batches: int | None = None,
) -> dict[str, Any]:
    """Reload the selected checkpoint, write metrics, append the table rows.

    ``smoke_batches`` limits validation to the first N batches.  Smoke runs are
    reported as ``limited_smoke`` / ``scientific: false`` and never append to
    ``experiments_physics.csv`` so partial numbers cannot leak into the results.
    """
    trainer.load_weights(best_checkpoint)
    metrics = trainer.validate(smoke_batches)
    scientific = (
        smoke_batches is None and trainer.base_checkpoint_payload.get("smoke_batches") is None
    )
    scope = "full_split" if scientific else "limited_smoke"
    document = physics_metrics_document(
        cfg=cfg,
        bundle=bundle,
        split="val",
        base_metrics=metrics["base"],
        center_metrics=metrics["center"],
        best_metric=best_metric,
        epochs_run=epochs_run,
        hashes=trainer.hashes,
        extra={
            "center_z_mse": metrics.get("center_z_mse"),
            "evaluation_scope": scope,
            "smoke_batches": smoke_batches,
            "scientific": scientific,
        },
    )
    write_physics_metrics(run.run_dir, document)
    table: Path | None = None
    if scientific:
        rows = center_experiment_rows(
            cfg=cfg,
            bundle=bundle,
            document=document,
            run_dir=run.run_dir,
            base_checkpoint=base_checkpoint,
            center_checkpoint=best_checkpoint,
            git_state=manifest.get("environment", {}),
        )
        table = append_experiment_rows(output_root, rows)
    manifest = {
        **manifest,
        "status": "completed",
        "best_checkpoint": str(best_checkpoint),
        "best_metric": best_metric,
        "epochs_run": epochs_run,
        "metrics_file": "metrics.json",
        "evaluation_scope": scope,
        "smoke_batches": smoke_batches,
        "scientific": scientific,
        "experiment_table": None if table is None else str(table),
        "finished_at": _now(),
    }
    run.write_manifest(manifest)
    return document


__all__ = [
    "CENTER_STAGE",
    "CENTER_MODEL_KIND",
    "CENTER_RESUME_KEYS",
    "PhysicsTrainError",
    "CenterTrainResult",
    "CenterTrainer",
    "build_center_model",
    "center_hashes",
    "center_run_dir",
    "create_run_manifest",
    "finish_center_run",
    "read_physics_config",
    "resolve_base_checkpoint",
    "resolve_base_config",
    "verify_base_checkpoint",
]
