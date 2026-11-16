"""Fresh backbone training directly on the verified bundle windows."""

from __future__ import annotations

from pathlib import Path

import torch

from sbona.backbones import build_backbone
from sbona.data.manifest import sha256_array
from sbona.evaluation.artifacts import RunArtifacts
from sbona.evaluation.metrics import MetricAccumulator
from sbona.physics.data import make_physics_loader, move_physics_sample
from sbona.training.checkpoint import (
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
    validate_resume,
)
from sbona.training.trainer import backbone_identity_hash


def train_base(
    cfg,
    base_cfg,
    bundle,
    output,
    device,
    *,
    epochs=None,
    patience=None,
    smoke_batches=None,
    resume=None,
):
    output = Path(output)
    if output.exists() and any(output.iterdir()) and resume is None:
        raise ValueError(f"base output already contains files: {output}")
    run = RunArtifacts(output)
    torch.manual_seed(cfg.seed)
    model = build_backbone(
        base_cfg.backbone,
        num_nodes=bundle.num_nodes,
        in_steps=bundle.history,
        out_steps=bundle.horizon,
        steps_per_day=bundle.steps_per_day,
    ).to(device)
    model.set_mode("full")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay
    )
    hashes = {
        "backbone_identity_hash": backbone_identity_hash(base_cfg),
        "data_hash": sha256_array(bundle.flow),
        "valid_hash": sha256_array(bundle.flow_valid.astype("uint8")),
        "graph_hash": bundle.legacy_graph.graph_hash,
        "split_hash": bundle.identity["split_hash"],
        "scaler_hash": bundle.identity["flow_scaler_hash"],
        "num_nodes": bundle.num_nodes,
        "bundle_fingerprint": bundle.identity["bundle_fingerprint"],
    }
    best, stale, start = float("inf"), 0, 0
    if resume is not None:
        payload = load_checkpoint(resume, map_location=device)
        validate_resume(payload, hashes, keys=tuple(hashes))
        model.load_state_dict(payload["state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        restore_rng_state(payload["rng"])
        best, stale, start = payload["best_metric"], payload.get("stale", 0), payload["epoch"] + 1
        if payload.get("smoke_batches") is not None and smoke_batches is None:
            raise ValueError("cannot resume a smoke Base as a scientific run")
    graph, scaler = bundle.legacy_graph.to(device), bundle.flow_scaler.to(device)
    epochs = cfg.training.max_epochs if epochs is None else epochs
    patience = cfg.training.patience if patience is None else patience
    if epochs < 1 or patience < 1 or (smoke_batches is not None and smoke_batches < 1):
        raise ValueError("positive epochs, patience and smoke batch limit required")
    for epoch in range(start, epochs):
        model.train()
        steps, total = 0, 0.0
        loader = make_physics_loader(
            bundle, "train", cfg.training.batch_size, shuffle=True, seed=cfg.seed + epoch
        )
        for i, sample in enumerate(loader):
            if smoke_batches is not None and i >= smoke_batches:
                break
            sample = move_physics_sample(sample, device)
            target = sample.target
            if not bool(target.valid.any()):
                continue
            pred = model.encode_and_predict(sample.physics_input.base_input, graph).base_pred_z
            loss = (pred - scaler.standardize(target.values_raw)).square()[target.valid].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.training.gradient_clip, error_if_nonfinite=True
            )
            optimizer.step()
            steps += 1
            total += float(loss.detach())
        if not steps:
            raise ValueError("no valid Base training targets")
        model.eval()
        accumulator = MetricAccumulator(cfg.evaluation.mape_min_abs_target, cfg.evaluation.horizons)
        with torch.no_grad():
            for i, sample in enumerate(
                make_physics_loader(bundle, "val", cfg.training.eval_batch_size)
            ):
                if smoke_batches is not None and i >= smoke_batches:
                    break
                sample = move_physics_sample(sample, device)
                pred = model.encode_and_predict(sample.physics_input.base_input, graph).base_pred_z
                accumulator.update(
                    scaler.inverse(pred), sample.target.values_raw, sample.target.valid
                )
        metrics = accumulator.result()
        mae = metrics["raw_mae_all"]
        if mae is None:
            raise ValueError("no valid Base validation targets")
        improved = mae < best
        best, stale = (mae, 0) if improved else (best, stale + 1)
        payload = {
            "stage": "A",
            "model_kind": "backbone",
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "hashes": hashes,
            "resolved_config": base_cfg.to_dict(),
            "best_metric": best,
            "stale": stale,
            "smoke_batches": smoke_batches,
        }
        save_checkpoint(output / "checkpoint_latest.pt", payload)
        if improved:
            save_checkpoint(output / "checkpoint_best.pt", payload)
        run.log_train({"epoch": epoch, "loss": total / steps, "val": metrics})
        run.write_metrics(
            {
                "val": metrics,
                "best_val_raw_mae": best,
                "scientific": smoke_batches is None,
                "smoke_batches": smoke_batches,
            }
        )
        if stale >= patience:
            break
    return output / "checkpoint_best.pt"
