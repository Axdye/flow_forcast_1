"""Complete frozen-center Retrieve–Adapt distribution training and deployment."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sbona.backbones import build_backbone
from sbona.config import Config
from sbona.contracts import ModelInput
from sbona.evaluation.artifacts import collect_environment, write_json
from sbona.evaluation.metrics import MetricAccumulator
from sbona.physics.center import PhysicsCenter
from sbona.physics.config import PhysicsConfig
from sbona.physics.contracts import PhysicsInput
from sbona.physics.data import (
    PhysicsWindowDataset,
    collate_physics_samples,
    make_physics_loader,
    move_physics_sample,
)
from sbona.physics.descriptors import history_descriptors, input_history_descriptors
from sbona.physics.dictionary import Dictionary
from sbona.physics.dictionary_training import assert_dictionary_matches_cache
from sbona.physics.distribution import (
    CoefficientDistribution,
    energy_score,
    mixture_moments,
    probabilistic_metrics,
    synthesize_candidates,
)
from sbona.physics.identity import file_sha256, sha256_payload
from sbona.physics.memory import CoefficientMemory
from sbona.physics.residuals import assert_cache_matches_bundle, cache_evaluation_scope
from sbona.training.checkpoint import load_checkpoint, restore_rng_state, save_checkpoint


def verify_memory(memory, dictionary, bundle, cache=None):
    if memory.identity["dictionary"] != sha256_payload(dictionary.identity()):
        raise ValueError("memory was built for another dictionary")
    if memory.identity["bundle_fingerprint"] != bundle.identity["bundle_fingerprint"]:
        raise ValueError("memory was built from another bundle")
    if cache is not None:
        if (
            memory.identity["source_cache"]["center_checkpoint_hash"]
            != cache.identity["center_checkpoint_hash"]
        ):
            raise ValueError("memory/center mismatch")
        assert_dictionary_matches_cache(dictionary, cache)


def input_from_history(traffic_raw, origins, bundle):
    """Build an online input; no future observations or labels are needed.

    origins use the bundle's relative step axis, where t is the FIRST forecast
    step and the last supplied observation is t-1. New origins may extend past
    the end of the bundle; only frozen train statistics and graph are reused.
    """
    raw = np.asarray(traffic_raw, dtype=np.float32)
    origins = np.asarray(origins, dtype=np.int64)
    if raw.ndim != 4 or raw.shape[1:] != (bundle.history, bundle.num_nodes, 3):
        raise ValueError("traffic_raw must be [B,L,N,3] with the bundle node order")
    if origins.shape != (len(raw),) or np.any(origins < bundle.history):
        raise ValueError("origins must be [B] and at least L")
    valid = np.isfinite(raw)
    reliability = ~((raw[..., 0] == 0) & (raw[..., 1] == 0))
    filled = np.where(valid, raw, bundle.qov_mean).astype(np.float32)
    z = np.where(valid, (filled - bundle.qov_mean) / bundle.qov_std, 0).astype(np.float32)
    phase = (origins[:, None] + np.arange(-bundle.history, 0)[None]) % bundle.steps_per_day
    flow = torch.from_numpy(filled[..., :1].copy())
    return PhysicsInput(
        base_input=ModelInput(
            history=bundle.flow_scaler.standardize(flow),
            observed=torch.from_numpy(valid[..., :1].copy()),
            time_of_day=torch.from_numpy((phase / bundle.steps_per_day).astype(np.float32)),
            day_of_week=torch.zeros(phase.shape, dtype=torch.int64),
        ),
        traffic_raw=torch.from_numpy(filled),
        traffic_z=torch.from_numpy(z),
        feature_valid=torch.from_numpy(valid),
        physical_reliability=torch.from_numpy(reliability),
        relative_phase=torch.from_numpy(phase.astype(np.int64)),
        origins=torch.from_numpy(origins),
    )


class TrafficForecaster(nn.Module):
    """Forward accepts only PhysicsInput, graphs and training scaler constants."""

    def __init__(self, center, dictionary, memory, distribution, neighbors=16):
        super().__init__()
        self.center, self.dictionary, self.memory = center, dictionary, memory
        self.distribution, self.neighbors = distribution, neighbors
        for p in center.parameters():
            p.requires_grad_(False)
        center.eval()

    def train(self, mode=True):
        super().train(mode)
        self.center.eval()
        return self

    def forward(
        self,
        inp,
        graph,
        physical_graph,
        scaler,
        *,
        candidates=False,
        variance=True,
        explicit_mean=False,
    ):
        with torch.no_grad():
            base = self.center(inp, graph, physical_graph, scaler)
        result = self.from_center(
            inp,
            physical_graph,
            base.center_pred_raw,
            candidates=candidates,
            variance=variance,
            explicit_mean=explicit_mean,
        )

        result["base"] = base.base_pred_raw
        return result

    def from_center(
        self,
        inp,
        physical_graph,
        center,
        *,
        candidates=False,
        variance=True,
        context=None,
        explicit_mean=False,
    ):
        retrieved, retrieval_weights = None, None
        if context is None:
            features = input_history_descriptors(inp)
            context, retrieved, retrieval_weights = self.memory.retrieve(
                features,
                inp.origins.detach().cpu().numpy(),
                self.neighbors,
            )
        device = center.device
        coefficients, weights = self.distribution(torch.from_numpy(context).to(device))
        basis = self.dictionary.basis_for(inp, physical_graph, out_steps=center.shape[1])
        explicit = None
        if explicit_mean:
            explicit = synthesize_candidates(center, basis, coefficients)
            mean = (weights[:, :, None, None, None] * explicit).sum(1)
            result = {"mean": mean}
            if variance:
                result["variance"] = (
                    weights[:, :, None, None, None] * (explicit - mean[:, None]).square()
                ).sum(1)
        else:
            result = mixture_moments(center, basis, coefficients, weights, variance=variance)
        result.update(
            coefficients=coefficients,
            weights=weights,
            center=center,
            retrieved=retrieved,
            retrieval_weights=retrieval_weights,
        )
        if candidates:
            result["candidates"] = (
                explicit
                if explicit is not None
                else synthesize_candidates(center, basis, coefficients)
            )
        return result


def _batches(bundle, cache, rows, batch_size, device):
    dataset = PhysicsWindowDataset(bundle, cache.split)
    for start in range(0, len(rows), batch_size):
        indices = rows[start : start + batch_size]
        batch = collate_physics_samples([dataset[int(i)] for i in indices])
        yield indices, move_physics_sample(batch, device).physics_input


def _cache_validation(model, bundle, cache, batch_size, device, contexts=None):
    model.eval()
    total = count = 0
    with torch.no_grad():
        for rows, inp in _batches(bundle, cache, np.arange(cache.num_samples), batch_size, device):
            center = torch.from_numpy(cache.arrays["center_raw"][rows]).to(device)
            target = torch.from_numpy(cache.arrays["target_raw"][rows]).to(device)
            valid = torch.from_numpy(cache.valid[rows]).to(device)
            output = model.from_center(
                inp,
                bundle.graph.to(device),
                center,
                variance=False,
                context=None if contexts is None else contexts[rows],
            )
            total += float((output["mean"] - target).abs()[valid].sum())
            count += int(valid.sum())
    if not count:
        raise ValueError("no valid validation targets")
    return total / count


def train_forecast(
    center,
    dictionary,
    memory,
    bundle,
    train_cache,
    val_cache,
    cfg,
    base_cfg,
    output,
    *,
    device,
    candidates=8,
    neighbors=16,
    hidden=128,
    epochs=None,
    patience=None,
    energy_weight=1.0,
    point_weight=1.0,
    anchors="cluster",
    uniform_weights=False,
    resume=None,
):
    if train_cache.split != "train" or val_cache.split != "val":
        raise ValueError("forecast training requires train/val caches")
    for cache in (train_cache, val_cache):
        assert_cache_matches_bundle(cache, bundle)
        verify_memory(memory, dictionary, bundle, cache)
    if (
        not np.isfinite([energy_weight, point_weight]).all()
        or energy_weight < 0
        or point_weight < 0
        or energy_weight + point_weight <= 0
    ):
        raise ValueError("at least one nonnegative prediction loss must be positive")
    if neighbors < 0:
        raise ValueError("neighbors must be nonnegative")
    if anchors not in ("cluster", "random", "sobol"):
        raise ValueError("anchors must be cluster, random or sobol")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    a = memory.coefficients
    mean, scale = a.mean(0), np.maximum(a.std(0), 1e-3)
    initial_anchors = None
    if candidates > 1 and anchors == "cluster":
        from sbona.physics.initialization import _kmeans

        values = ((a - mean) / scale).astype(np.float32)
        if len(values) < candidates:
            raise ValueError("fewer training coefficients than candidate anchors")
        if len(values) > 4000:
            values = values[rng.choice(len(values), 4000, replace=False)]
        _, centers = _kmeans(values, candidates, seed=cfg.seed)
        initial_anchors = torch.from_numpy(centers)
    elif candidates > 1 and anchors == "random":
        initial_anchors = torch.randn(candidates, dictionary.count)
    input_dim = 2 * memory.keys.shape[1] + 2 * dictionary.count + 3
    distribution = CoefficientDistribution(
        input_dim, dictionary.count, candidates, hidden, cfg.seed, initial_anchors, uniform_weights
    ).to(device)
    distribution.coefficient_mean.copy_(torch.from_numpy(mean).to(device))
    distribution.coefficient_scale.copy_(torch.from_numpy(scale).to(device))
    model = TrafficForecaster(center, dictionary, memory, distribution, neighbors).to(device)
    optimizer = torch.optim.AdamW(
        distribution.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay
    )
    best, best_state, stale, history = float("inf"), None, 0, []
    graph = bundle.graph.to(device)
    batch_size = cfg.training.batch_size
    sigma = max(float(bundle.flow_scaler.sigma), 1e-6)
    epochs = cfg.training.max_epochs if epochs is None else epochs
    patience = cfg.training.patience if patience is None else patience
    if epochs < 1 or patience < 1:
        raise ValueError("positive epochs and patience required")

    # Retrieval has no trainable parameters. Compute its causal contexts once,
    # rather than repeating a quadratic train-bank search every epoch.
    def contexts_for(cache):
        features = history_descriptors(bundle, cache.split)[: cache.num_samples]
        return np.concatenate(
            [
                memory.retrieve(
                    features[i : i + 128], cache.arrays["origins"][i : i + 128], neighbors
                )[0]
                for i in range(0, len(features), 128)
            ]
        )

    train_contexts, val_contexts = contexts_for(train_cache), contexts_for(val_cache)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    signature = sha256_payload(
        {
            "config": cfg.to_dict(),
            "dictionary": dictionary.identity(),
            "memory": memory.fingerprint(),
            "distribution": distribution.spec,
            "neighbors": neighbors,
            "energy_weight": energy_weight,
            "point_weight": point_weight,
            "anchors": anchors,
        }
    )
    start_epoch = 0
    if resume is not None:
        state = load_checkpoint(resume, map_location=device)
        if state.get("training_signature") != signature:
            raise ValueError("forecast resume configuration/artifact mismatch")
        distribution.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        best, best_state, stale, history = (
            state["best"],
            state["best_state"],
            state["stale"],
            state["history"],
        )
        start_epoch = state["epoch"] + 1
        rng.bit_generator.state = state["numpy_generator"]
        restore_rng_state(state["rng"])
    for epoch in range(start_epoch, epochs):
        model.train()
        total, steps = 0.0, 0
        for rows, inp in _batches(
            bundle, train_cache, rng.permutation(train_cache.num_samples), batch_size, device
        ):
            center_values = torch.from_numpy(train_cache.arrays["center_raw"][rows]).to(device)
            target = torch.from_numpy(train_cache.arrays["target_raw"][rows]).to(device)
            valid = torch.from_numpy(train_cache.valid[rows]).to(device)
            if not bool(valid.any()):
                continue
            result = model.from_center(
                inp,
                graph,
                center_values,
                candidates=energy_weight > 0,
                variance=False,
                context=train_contexts[rows],
            )
            point = ((result["mean"] - target).abs()[valid]).mean() / sigma
            loss = point_weight * point
            if energy_weight > 0:
                loss = loss + energy_weight * energy_score(
                    result["candidates"] / sigma, result["weights"], target / sigma, valid
                )
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite forecast training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                distribution.parameters(), cfg.training.gradient_clip, error_if_nonfinite=True
            )
            optimizer.step()
            total += float(loss.detach())
            steps += 1
        if not steps:
            raise ValueError("no valid training samples")
        val_mae = _cache_validation(
            model, bundle, val_cache, cfg.training.eval_batch_size, device, val_contexts
        )
        history.append({"epoch": epoch, "train_loss": total / steps, "val_raw_mae": val_mae})
        if val_mae < best:
            best, stale = val_mae, 0
            best_state = {k: v.detach().cpu().clone() for k, v in distribution.state_dict().items()}
        else:
            stale += 1
        save_checkpoint(
            output / "checkpoint_latest.pt",
            {
                "stage": "FORECAST",
                "state_dict": distribution.state_dict(),
                "resolved_config": cfg.to_dict(),
                "hashes": {"training_signature": signature},
                "training_signature": signature,
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best": best,
                "best_state": best_state,
                "stale": stale,
                "history": history,
                "numpy_generator": rng.bit_generator.state,
            },
        )
        if stale >= patience:
            break
    distribution.load_state_dict(best_state)
    model.eval()
    scope = cache_evaluation_scope([train_cache, val_cache], bundle)
    document = {
        "schema": "physics_forecast_v1",
        "config": cfg.to_dict(),
        "base_config": base_cfg.to_dict(),
        "bundle_identity": bundle.identity,
        "seed": cfg.seed,
        "neighbors": neighbors,
        "distribution": distribution.spec,
        "anchors": anchors,
        "point_weight": point_weight,
        "energy_weight": energy_weight,
        "selection": "validation_deployed_raw_mae",
        "trainable_parameters": sum(
            p.numel() for p in distribution.parameters() if p.requires_grad
        ),
        "center_parameters": sum(p.numel() for p in center.parameters()),
        "best_val_raw_mae": best,
        "history": history,
        "environment": collect_environment(),
        **scope,
        "center_checkpoint_hash": train_cache.identity["center_checkpoint_hash"],
    }
    dictionary.save(output / "dictionary")
    memory.save(output / "memory")
    torch.save(
        {
            "center": {k: v.detach().cpu() for k, v in center.state_dict().items()},
            "distribution": best_state,
        },
        output / "model.pt",
    )
    document["model_sha256"] = file_sha256(output / "model.pt")
    write_json(output / "forecast.json", document)
    return model, document


def load_forecaster(folder, bundle, device):
    folder = Path(folder)
    doc = json.loads((folder / "forecast.json").read_text())
    if doc.get("schema") != "physics_forecast_v1" or doc["bundle_identity"] != bundle.identity:
        raise ValueError("forecast/bundle identity mismatch")
    cfg, base = PhysicsConfig.from_dict(doc["config"]), Config.from_dict(doc["base_config"])
    if file_sha256(folder / "model.pt") != doc["model_sha256"]:
        raise ValueError("forecast model checksum mismatch")
    backbone = build_backbone(
        base.backbone,
        num_nodes=bundle.num_nodes,
        in_steps=bundle.history,
        out_steps=bundle.horizon,
        steps_per_day=bundle.steps_per_day,
    )
    center = PhysicsCenter(
        backbone,
        in_steps=bundle.history,
        out_steps=bundle.horizon,
        num_nodes=bundle.num_nodes,
        **asdict(cfg.center),
    )
    distribution = CoefficientDistribution(**doc["distribution"])
    state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    center.load_state_dict(state["center"], strict=True)
    distribution.load_state_dict(state["distribution"], strict=True)
    dictionary, memory = (
        Dictionary.load(folder / "dictionary"),
        CoefficientMemory.load(folder / "memory"),
    )
    verify_memory(memory, dictionary, bundle)
    if memory.identity["source_cache"]["center_checkpoint_hash"] != doc["center_checkpoint_hash"]:
        raise ValueError("forecast/memory center mismatch")
    return TrafficForecaster(center, dictionary, memory, distribution, doc["neighbors"]).to(
        device
    ).eval(), doc


@torch.no_grad()
def evaluate_forecast(
    model,
    bundle,
    split,
    cfg,
    *,
    device,
    batch_limit=None,
    predictions=None,
    save_support=False,
    metadata=None,
):
    model.eval()
    metrics = {
        name: MetricAccumulator(cfg.evaluation.mape_min_abs_target, cfg.evaluation.horizons)
        for name in ("center", "mean", "oracle_candidate_mae")
    }
    scores, denominators, outputs = {}, {}, []
    health = {"entropy": 0.0, "spread": 0.0, "samples": 0}
    oracle_sums, oracle_count = {}, 0
    usage = np.zeros(model.distribution.k, dtype=np.int64)
    graph, physical, scaler = (
        bundle.legacy_graph.to(device),
        bundle.graph.to(device),
        bundle.flow_scaler.to(device),
    )
    for step, sample in enumerate(make_physics_loader(bundle, split, cfg.training.eval_batch_size)):
        if batch_limit is not None and step >= batch_limit:
            break
        moved = move_physics_sample(sample, device)
        inp, target = moved.physics_input, moved.target
        result = model(inp, graph, physical, scaler, candidates=True)
        valid = target.valid
        if not bool(valid.any()):
            continue
        weights, candidates = result["weights"], result["candidates"]
        errors = (
            ((candidates - target.values_raw[:, None]).abs() * valid[:, None]).flatten(2).sum(-1)
        )
        winner = errors.argmin(1)
        for k in sorted(
            {1, model.distribution.k} | {i for i in (2, 4, 8, 16) if i <= model.distribution.k}
        ):
            oracle_sums[k] = oracle_sums.get(k, 0.0) + float(errors[:, :k].min(1).values.sum())
        oracle_count += int(valid.sum())
        usage += np.bincount(winner.cpu().numpy(), minlength=len(usage))
        oracle = candidates[torch.arange(len(winner), device=device), winner]
        for name, prediction in (
            ("center", result["center"]),
            ("mean", result["mean"]),
            ("oracle_candidate_mae", oracle),
        ):
            metrics[name].update(
                prediction,
                target.values_raw,
                valid,
                sample_ids=target.sample_ids,
                envelope=scaler.envelope,
            )
        batch_scores, score_counts = probabilistic_metrics(
            candidates,
            weights,
            target.values_raw,
            valid,
            return_counts=True,
        )
        for key, value in batch_scores.items():
            if value is None:
                continue
            count = score_counts[key]
            scores[key] = scores.get(key, 0.0) + value * count
            denominators[key] = denominators.get(key, 0) + count
        health["entropy"] += float((-(weights * weights.clamp_min(1e-12).log()).sum(1)).sum())
        health["spread"] += float(result["variance"].flatten(1).mean(1).sum())
        health["samples"] += len(weights)
        if predictions is not None:
            outputs.append(
                {
                    "origins": inp.origins.cpu().numpy(),
                    "base": result["base"].cpu().numpy(),
                    "center": result["center"].cpu().numpy(),
                    **(
                        {"support": candidates.cpu().numpy(), "weights": weights.cpu().numpy()}
                        if save_support
                        else {}
                    ),
                    "mean": result["mean"].cpu().numpy(),
                    "variance": result["variance"].cpu().numpy(),
                    "target": target.values_raw.cpu().numpy(),
                    "valid": valid.cpu().numpy(),
                }
            )
    if not health["samples"]:
        raise ValueError("no valid evaluation samples")
    health["entropy"] /= health["samples"]
    health["spread"] /= health["samples"]
    health["effective_support"] = float(np.exp(health["entropy"]))
    health["oracle_winner_usage"] = usage.tolist()
    if predictions is not None:
        np.savez_compressed(
            predictions,
            neighbors=model.neighbors,
            split=split,
            seed=cfg.seed,
            limited=batch_limit is not None,
            **(metadata or {}),
            **{k: np.concatenate([o[k] for o in outputs]) for k in outputs[0]},
        )
    return {
        "split": split,
        "methods": {k: v.result() for k, v in metrics.items()},
        "probabilistic": {k: v / denominators[k] for k, v in scores.items()},
        "health": health,
        "oracle_candidate_scaling_mae": {str(k): v / oracle_count for k, v in oracle_sums.items()},
        "oracle_scaling_protocol": "fixed trained K; nested prefixes; whole-trajectory raw MAE; diagnostic only",
        "evaluation_scope": "limited_smoke" if batch_limit else "full_split",
        "scientific": batch_limit is None and model.memory.identity.get("scientific", False),
    }
