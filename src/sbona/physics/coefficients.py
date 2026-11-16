"""History-only coefficient prediction for a frozen center and dictionary.

The deployed path is ``C_raw + P @ a_hat(history)``.  Oracle coefficients
``a*`` are computed by masked ridge on the *train* residuals and stay on the
trainer side.  The deployed predictor only sees ``PhysicsInput``/history
descriptors.

Three result columns are always reported together:

1. ``center``    - the frozen center without any dictionary correction;
2. ``oracle``    - ``C + P a*`` (expression ceiling, uses residual targets);
3. ``predicted`` - ``C + P a_hat(history)`` (deployment number).

Predictors: ``mean`` (constant train coefficient), ``linear`` (standardised
ridge on train coefficients) and ``mlp`` (output-space loss, with the oracle
coefficient only as an auxiliary term).  Selection uses validation deployed raw
MAE, not oracle reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from sbona.evaluation.metrics import MetricAccumulator
from sbona.physics.config import PhysicsConfig
from sbona.physics.data import (
    PhysicsBundle,
    PhysicsWindowDataset,
    collate_physics_samples,
    make_physics_loader,
    move_physics_sample,
)
from sbona.physics.descriptors import (
    DescriptorNormalizer,
    align_descriptors,
    fit_descriptor_normalizer,
    history_descriptors,
)
from sbona.physics.dictionary import Dictionary
from sbona.physics.dictionary_training import assert_dictionary_matches_cache
from sbona.physics.identity import sha256_payload
from sbona.physics.projection import masked_ridge
from sbona.physics.residuals import (
    ResidualCache,
    assert_cache_matches_bundle,
    cache_evaluation_scope,
)

COEFF_SCHEMA = "physics_coefficients_v1"
PREDICTOR_KINDS = ("mean", "linear", "mlp")
PREDICTOR_FILE = "predictor.pt"
DEFAULT_RIDGE = 1e-4


class CoefficientError(RuntimeError):
    """Raised for an invalid coefficient-training request."""


@dataclass(frozen=True)
class ProjectionPass:
    coefficients: np.ndarray  # [n, M]
    active: np.ndarray  # bool [n, M]
    origins: np.ndarray  # int64 [n]
    diagnostics: dict[str, Any]

    @property
    def samples(self) -> int:
        return int(self.coefficients.shape[0])


@dataclass
class Predictor:
    kind: str
    weights: np.ndarray | None = None  # [d, M]
    bias: np.ndarray | None = None  # [M]
    normalizer: DescriptorNormalizer | None = None
    mlp_state: dict[str, Tensor] | None = None
    hidden: int = 64
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float32)
        if self.kind == "mean":
            if self.bias is None:
                raise CoefficientError("mean predictor is missing its bias")
            return np.tile(self.bias[None, :], (values.shape[0], 1))
        if self.kind == "linear":
            if self.weights is None or self.bias is None:
                raise CoefficientError("linear predictor is missing its weights")
            if self.normalizer is not None:
                values = self.normalizer.transform(values)
            return values @ self.weights + self.bias
        if self.kind == "mlp":
            return _predict_mlp(self, values)
        raise CoefficientError(f"unknown predictor kind {self.kind!r}")

    def descriptor(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "hidden": int(self.hidden),
            "has_normalizer": self.normalizer is not None,
            "metadata": dict(self.metadata),
        }


class CoefficientMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.net(values)


def _predict_mlp(predictor: Predictor, values: np.ndarray) -> np.ndarray:
    if predictor.mlp_state is None or predictor.bias is None:
        raise CoefficientError("MLP predictor is missing its state or output size")
    model = CoefficientMLP(
        input_dim=int(values.shape[1]),
        output_dim=int(predictor.bias.shape[0]),
        hidden=int(predictor.hidden),
    )
    model.load_state_dict({key: value.detach().cpu() for key, value in predictor.mlp_state.items()})
    model.eval()
    if predictor.normalizer is not None:
        values = predictor.normalizer.transform(values)
    with torch.no_grad():
        output = model(torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)))
    return output.cpu().numpy()


def _aligned_indices(cache: ResidualCache, origins: np.ndarray, offset: int) -> np.ndarray:
    expected = cache.arrays["origins"][offset : offset + origins.shape[0]]
    if not np.array_equal(expected, origins[: expected.size]):
        raise CoefficientError(
            "loader order does not match the residual cache; re-export the cache"
        )
    return np.arange(offset, offset + expected.size)


def _basis_for(
    dictionary: Dictionary,
    inp: Any,
    physical_graph: Any,
    bundle: PhysicsBundle,
) -> Tensor:
    return dictionary.basis_for(
        inp,
        physical_graph,
        out_steps=bundle.horizon,
        steps_per_day=bundle.steps_per_day,
    )


def project_cache(
    dictionary: Dictionary,
    bundle: PhysicsBundle,
    cache: ResidualCache,
    cfg: PhysicsConfig,
    *,
    device: torch.device,
    ridge: float = DEFAULT_RIDGE,
    batch_limit: int | None = None,
) -> ProjectionPass:
    """Compute oracle coefficients for every sample of ``cache``."""
    assert_cache_matches_bundle(cache, bundle)
    assert_dictionary_matches_cache(dictionary, cache)
    loader = make_physics_loader(
        bundle,
        cache.split,
        cfg.training.eval_batch_size,
        shuffle=False,
        seed=cfg.seed,
        num_workers=cfg.training.num_workers,
    )
    physical_graph = bundle.graph.to(device)
    residual = torch.from_numpy(cache.residual).to(device)
    valid = torch.from_numpy(cache.valid).to(device)
    coefficients: list[np.ndarray] = []
    active: list[np.ndarray] = []
    diagnostics: list[dict[str, Any]] = []
    offset = 0
    with torch.no_grad():
        for batch_index, sample in enumerate(loader):
            if batch_limit is not None and batch_index >= batch_limit:
                break
            if offset >= cache.num_samples:
                break
            moved = move_physics_sample(sample, device)
            index = _aligned_indices(cache, moved.physics_input.origins.cpu().numpy(), offset)
            basis = _basis_for(dictionary, moved.physics_input, physical_graph, bundle)
            basis = basis[: index.size]
            result = masked_ridge(basis, residual[index], valid[index], ridge=ridge)
            coefficients.append(result.coefficients.cpu().numpy())
            active.append(result.active.cpu().numpy())
            diagnostics.append(result.diagnostics)
            offset += int(index.size)
    if not coefficients:
        raise CoefficientError("no batches were projected")
    if batch_limit is None and offset != cache.num_samples:
        raise CoefficientError(
            f"projected {offset} samples but the cache holds {cache.num_samples}"
        )
    return ProjectionPass(
        coefficients=np.concatenate(coefficients, axis=0),
        active=np.concatenate(active, axis=0),
        origins=np.asarray(cache.arrays["origins"][:offset], dtype=np.int64),
        diagnostics={
            "batches": diagnostics,
            "ridge": float(ridge),
            "coefficient_energy": _energy(
                np.concatenate(coefficients, axis=0),
                np.concatenate(active, axis=0),
            ),
        },
    )


def _energy(coefficients: np.ndarray, active: np.ndarray) -> dict[str, Any]:
    magnitudes = np.abs(coefficients)
    return {
        "mean_abs": float(magnitudes.mean()) if magnitudes.size else None,
        "max_abs": float(magnitudes.max()) if magnitudes.size else None,
        "positive_fraction": float((coefficients > 0).mean()) if coefficients.size else None,
        "negative_fraction": float((coefficients < 0).mean()) if coefficients.size else None,
        "active_fraction": float(active.mean()) if active.size else None,
    }


def evaluate_split(
    dictionary: Dictionary,
    bundle: PhysicsBundle,
    cache: ResidualCache,
    cfg: PhysicsConfig,
    *,
    device: torch.device,
    predicted_coefficients: np.ndarray | None = None,
    ridge: float = DEFAULT_RIDGE,
    batch_limit: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Center/oracle/(predicted) metrics on one split in a single pass."""
    assert_cache_matches_bundle(cache, bundle)
    assert_dictionary_matches_cache(dictionary, cache)
    loader = make_physics_loader(
        bundle,
        cache.split,
        cfg.training.eval_batch_size,
        shuffle=False,
        seed=cfg.seed,
        num_workers=cfg.training.num_workers,
    )
    physical_graph = bundle.graph.to(device)
    envelope = bundle.flow_scaler.envelope
    accumulators = {
        "center": MetricAccumulator(
            cfg.evaluation.mape_min_abs_target,
            cfg.evaluation.horizons,
            collect_per_sample=False,
        ),
        "oracle": MetricAccumulator(cfg.evaluation.mape_min_abs_target, cfg.evaluation.horizons),
    }
    if predicted_coefficients is not None:
        accumulators["predicted"] = MetricAccumulator(
            cfg.evaluation.mape_min_abs_target, cfg.evaluation.horizons
        )
    center_raw = torch.from_numpy(cache.arrays["center_raw"]).to(device)
    target_raw = torch.from_numpy(cache.arrays["target_raw"]).to(device)
    valid = torch.from_numpy(cache.valid).to(device)
    residual = torch.from_numpy(cache.residual).to(device)
    offset = 0
    with torch.no_grad():
        for batch_index, sample in enumerate(loader):
            if batch_limit is not None and batch_index >= batch_limit:
                break
            if offset >= cache.num_samples:
                break
            moved = move_physics_sample(sample, device)
            index = _aligned_indices(cache, moved.physics_input.origins.cpu().numpy(), offset)
            basis = _basis_for(dictionary, moved.physics_input, physical_graph, bundle)
            basis = basis[: index.size]
            solution = masked_ridge(basis, residual[index], valid[index], ridge=ridge)
            centers = center_raw[index]
            targets = target_raw[index]
            masks = valid[index]
            accumulators["center"].update(centers, targets, masks, envelope=envelope)
            accumulators["oracle"].update(
                centers + solution.reconstruction, targets, masks, envelope=envelope
            )
            if predicted_coefficients is not None:
                predicted = torch.from_numpy(
                    np.ascontiguousarray(predicted_coefficients[index], dtype=np.float32)
                ).to(device)
                correction = torch.einsum("bm,bmtn->btn", predicted, basis[..., 0]).unsqueeze(-1)
                accumulators["predicted"].update(
                    centers + correction, targets, masks, envelope=envelope
                )
            offset += int(index.size)
    if batch_limit is None and offset != cache.num_samples:
        raise CoefficientError(
            f"evaluated {offset} samples but the cache holds {cache.num_samples}"
        )
    return {name: accumulator.result() for name, accumulator in accumulators.items()}


def fit_mean_predictor(
    coefficients: np.ndarray,
    active: np.ndarray,
) -> Predictor:
    mask = active.astype(np.float64)
    count = np.maximum(mask.sum(axis=0), 1.0)
    bias = (coefficients.astype(np.float64) * mask).sum(axis=0) / count
    return Predictor(kind="mean", bias=bias.astype(np.float32))


def fit_linear_predictor(
    features: np.ndarray,
    coefficients: np.ndarray,
    active: np.ndarray,
    *,
    ridge: float = DEFAULT_RIDGE,
) -> Predictor:
    normalizer = fit_descriptor_normalizer(features)
    design = normalizer.transform(features).astype(np.float64)
    targets = np.where(active, coefficients, 0.0).astype(np.float64)
    gram = design.T @ design
    gram = gram + float(ridge) * np.eye(gram.shape[0], dtype=np.float64)
    rhs = design.T @ targets
    try:
        weights = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        weights = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    bias = (targets - design @ weights).mean(axis=0)
    return Predictor(
        kind="linear",
        weights=weights.astype(np.float32),
        bias=bias.astype(np.float32),
        normalizer=normalizer,
        metadata={"ridge": float(ridge)},
    )


def _masked_mse(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    weight = mask.to(prediction.dtype)
    count = weight.sum().clamp_min(1.0)
    return (((prediction - target) ** 2) * weight).sum() / count


def _train_mlp(
    dictionary: Dictionary,
    bundle: PhysicsBundle,
    train_cache: ResidualCache,
    val_cache: ResidualCache,
    cfg: PhysicsConfig,
    features_train: np.ndarray,
    features_val: np.ndarray,
    train_coefficients: np.ndarray,
    train_active: np.ndarray,
    *,
    device: torch.device,
    hidden: int,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    dropout: float,
    auxiliary_weight: float,
    ridge: float,
    batch_limit: int | None,
) -> Predictor:
    if max_epochs < 1:
        raise CoefficientError("max_epochs must be >= 1")
    normalizer = fit_descriptor_normalizer(features_train)
    features_tensor = torch.from_numpy(normalizer.transform(features_train))
    coefficients_target = torch.from_numpy(train_coefficients).float()
    active_target = torch.from_numpy(train_active).bool()
    input_dim = int(features_tensor.shape[1])
    output_dim = int(train_coefficients.shape[1])
    model = CoefficientMLP(input_dim, output_dim, hidden=hidden, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    physical_graph = bundle.graph.to(device)
    residual = torch.from_numpy(train_cache.residual).to(device)
    valid = torch.from_numpy(train_cache.valid).to(device)
    dataset = PhysicsWindowDataset(bundle, "train")
    if int(train_coefficients.shape[0]) > len(dataset):
        raise CoefficientError("train coefficient rows exceed the bundle split")
    best_mae = float("inf")
    best_state: dict[str, Tensor] | None = None
    best_epoch = -1
    stale = 0
    history: list[dict[str, Any]] = []
    sample_count = int(train_coefficients.shape[0])
    generator = torch.Generator().manual_seed(int(cfg.seed))
    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0.0
        steps = 0
        order = torch.randperm(sample_count, generator=generator).numpy()
        for batch_index, start in enumerate(range(0, sample_count, cfg.training.batch_size)):
            if batch_limit is not None and batch_index >= batch_limit:
                break
            index = order[start : start + cfg.training.batch_size]
            batch = collate_physics_samples([dataset[int(row)] for row in index.tolist()])
            moved = move_physics_sample(batch, device)
            basis = _basis_for(dictionary, moved.physics_input, physical_graph, bundle)
            prediction = model(features_tensor[index].to(device))
            correction = torch.einsum("bm,bmtn->btn", prediction, basis[..., 0]).unsqueeze(-1)
            loss = _masked_mse(correction, residual[index], valid[index])
            if auxiliary_weight > 0:
                mask = active_target[index].to(device)
                auxiliary = _masked_mse(prediction, coefficients_target[index].to(device), mask)
                loss = loss + float(auxiliary_weight) * auxiliary
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach())
            steps += 1
        model.eval()
        predictor = Predictor(
            kind="mlp",
            bias=np.zeros((output_dim,), dtype=np.float32),
            normalizer=normalizer,
            mlp_state={key: value.detach().cpu() for key, value in model.state_dict().items()},
            hidden=hidden,
            metadata={"epoch": epoch + 1, "auxiliary_weight": float(auxiliary_weight)},
        )
        predicted = predictor.predict(features_val)
        metrics = evaluate_split(
            dictionary,
            bundle,
            val_cache,
            cfg,
            device=device,
            predicted_coefficients=predicted,
            ridge=ridge,
            batch_limit=batch_limit,
        )
        val_mae = metrics["predicted"]["raw_mae_all"]
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": epoch_loss / max(steps, 1),
                "val_predicted_mae": val_mae,
            }
        )
        if val_mae is not None and float(val_mae) < best_mae - 1e-9:
            best_mae = float(val_mae)
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            best_epoch = epoch + 1
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        best_epoch = max_epochs
        best_mae = float("nan")
    predictor = Predictor(
        kind="mlp",
        bias=np.zeros((output_dim,), dtype=np.float32),
        normalizer=normalizer,
        mlp_state=best_state,
        hidden=hidden,
        metadata={
            "best_epoch": best_epoch,
            "best_val_mae": None if best_mae != best_mae else best_mae,
            "auxiliary_weight": float(auxiliary_weight),
            "history": history,
        },
    )
    return predictor


def save_predictor(folder: str | Path, predictor: Predictor) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "kind": predictor.kind,
        "hidden": int(predictor.hidden),
        "metadata": dict(predictor.metadata),
        "normalizer": None if predictor.normalizer is None else predictor.normalizer.to_dict(),
        "weights": None if predictor.weights is None else torch.from_numpy(predictor.weights),
        "bias": None if predictor.bias is None else torch.from_numpy(predictor.bias),
        "mlp_state": predictor.mlp_state,
    }
    path = folder / PREDICTOR_FILE
    torch.save(payload, path)
    return path


def load_predictor(path: str | Path) -> Predictor:
    path = Path(path)
    if path.is_dir():
        path = path / PREDICTOR_FILE
    if not path.is_file():
        raise CoefficientError(f"predictor not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    normalizer_payload = payload.get("normalizer")
    normalizer = None
    if normalizer_payload is not None:
        normalizer = DescriptorNormalizer(
            mean=np.asarray(normalizer_payload["mean"], dtype=np.float32),
            std=np.asarray(normalizer_payload["std"], dtype=np.float32),
        )
    weights = payload.get("weights")
    bias = payload.get("bias")
    return Predictor(
        kind=str(payload["kind"]),
        weights=None if weights is None else weights.cpu().numpy(),
        bias=None if bias is None else bias.cpu().numpy(),
        normalizer=normalizer,
        mlp_state=payload.get("mlp_state"),
        hidden=int(payload.get("hidden", 64)),
        metadata=dict(payload.get("metadata", {})),
    )


def _assert_alignment(cache: ResidualCache, bundle: PhysicsBundle) -> None:
    expected = np.asarray(bundle.starts[cache.split], dtype=np.int64)
    origins = np.asarray(cache.arrays["origins"], dtype=np.int64)
    if origins.size > expected.size or not np.array_equal(origins, expected[: origins.size]):
        raise CoefficientError(f"{cache.split} residual origins do not match the bundle windows")


def train_coefficients(
    dictionary: Dictionary,
    bundle: PhysicsBundle,
    train_cache: ResidualCache,
    val_cache: ResidualCache,
    cfg: PhysicsConfig,
    *,
    device: torch.device,
    kind: str = "linear",
    ridge: float = DEFAULT_RIDGE,
    batch_limit: int | None = None,
    mlp_hidden: int = 64,
    mlp_epochs: int = 30,
    mlp_patience: int = 6,
    mlp_lr: float = 1e-3,
    mlp_dropout: float = 0.0,
    auxiliary_weight: float = 0.1,
    seed: int | None = None,
) -> dict[str, Any]:
    """Fit a history-only predictor and report center/oracle/predicted."""
    if kind not in PREDICTOR_KINDS:
        raise CoefficientError(f"unknown predictor kind {kind!r}")
    if train_cache.split != "train" or val_cache.split != "val":
        raise CoefficientError("coefficient training needs train and val caches")
    if train_cache.identity.get("center_checkpoint_hash") != val_cache.identity.get(
        "center_checkpoint_hash"
    ):
        raise CoefficientError("train/val caches were exported from different centers")
    if train_cache.identity.get("dataset") != val_cache.identity.get("dataset"):
        raise CoefficientError("train/val caches use different datasets")
    _assert_alignment(train_cache, bundle)
    _assert_alignment(val_cache, bundle)

    features_train = align_descriptors(
        history_descriptors(bundle, "train"), bundle, "train", train_cache
    )
    features_val = align_descriptors(history_descriptors(bundle, "val"), bundle, "val", val_cache)
    if features_train.shape[0] != train_cache.num_samples:
        raise CoefficientError("train descriptors and residual cache disagree")
    if features_val.shape[0] != val_cache.num_samples:
        raise CoefficientError("val descriptors and residual cache disagree")

    train_pass = project_cache(
        dictionary,
        bundle,
        train_cache,
        cfg,
        device=device,
        ridge=ridge,
        batch_limit=batch_limit,
    )
    train_used = train_pass.samples
    features_train = features_train[:train_used]
    if batch_limit is None:
        val_limit = val_cache.num_samples
    else:
        val_limit = min(val_cache.num_samples, int(batch_limit) * cfg.training.eval_batch_size)
    features_val = features_val[:val_limit]
    if kind == "mean":
        predictor = fit_mean_predictor(train_pass.coefficients, train_pass.active)
    elif kind == "linear":
        predictor = fit_linear_predictor(
            features_train,
            train_pass.coefficients,
            train_pass.active,
            ridge=float(ridge),
        )
    else:
        if seed is not None:
            torch.manual_seed(int(seed))
        predictor = _train_mlp(
            dictionary,
            bundle,
            train_cache,
            val_cache,
            cfg,
            features_train,
            features_val,
            train_pass.coefficients,
            train_pass.active,
            device=device,
            hidden=int(mlp_hidden),
            max_epochs=int(mlp_epochs),
            patience=int(mlp_patience),
            learning_rate=float(mlp_lr),
            dropout=float(mlp_dropout),
            auxiliary_weight=float(auxiliary_weight),
            ridge=float(ridge),
            batch_limit=batch_limit,
        )

    predicted_val = predictor.predict(features_val)
    predicted_train = predictor.predict(features_train)
    val_metrics = evaluate_split(
        dictionary,
        bundle,
        val_cache,
        cfg,
        device=device,
        predicted_coefficients=predicted_val,
        ridge=ridge,
        batch_limit=batch_limit,
    )
    if kind != "mlp":
        # MLP already observed validation each epoch; reuse the final numbers.
        pass
    train_metrics = evaluate_split(
        dictionary,
        bundle,
        train_cache,
        cfg,
        device=device,
        predicted_coefficients=predicted_train,
        ridge=ridge,
        batch_limit=batch_limit,
    )
    document = {
        "schema_version": COEFF_SCHEMA,
        "dataset": bundle.dataset,
        "split": "val",
        "input_steps": int(bundle.history),
        "output_steps": int(bundle.horizon),
        "seed": int(cfg.seed),
        "dictionary": dictionary.identity(),
        "diagnostics": train_pass.diagnostics,
        "ridge": float(ridge),
        **cache_evaluation_scope([train_cache, val_cache], bundle, batch_limit),
        "batch_limit": batch_limit,
        "predictor": predictor.descriptor(),
        "methods": {
            "center": val_metrics["center"],
            "oracle": val_metrics["oracle"],
            "predicted": val_metrics["predicted"],
        },
        "train_methods": {
            "center": train_metrics["center"],
            "oracle": train_metrics["oracle"],
            "predicted": train_metrics["predicted"],
        },
        "counts": val_metrics["center"].get("counts", {}),
        "cache_identity": {
            "train": dict(train_cache.identity),
            "val": dict(val_cache.identity),
        },
        "hashes": {
            "train_origins_hash": sha256_payload(train_cache.identity.get("origins_hash")),
            "val_origins_hash": sha256_payload(val_cache.identity.get("origins_hash")),
        },
    }
    return {"document": document, "predictor": predictor}


def write_coefficients(folder: str | Path, document: dict[str, Any]) -> Path:
    from sbona.evaluation.artifacts import write_json

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return write_json(folder / "coefficients.json", document)


__all__ = [
    "COEFF_SCHEMA",
    "PREDICTOR_KINDS",
    "PREDICTOR_FILE",
    "DEFAULT_RIDGE",
    "CoefficientError",
    "ProjectionPass",
    "Predictor",
    "CoefficientMLP",
    "project_cache",
    "evaluate_split",
    "fit_mean_predictor",
    "fit_linear_predictor",
    "train_coefficients",
    "save_predictor",
    "load_predictor",
    "write_coefficients",
]
