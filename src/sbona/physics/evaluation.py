"""Physics metrics documents and the ``experiments_physics.csv`` table.

The legacy ``physics_metrics_v1`` schema is intentionally independent from the
SBoN candidate metrics: a center is selected by deployed raw MAE, never by an
oracle reconstruction.  Both the Base and the Center numbers are stored in one
document so the comparison cannot be assembled from different runs by accident.
"""

from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sbona.evaluation.artifacts import _jsonable, write_json
from sbona.physics.config import PhysicsConfig
from sbona.physics.data import PhysicsBundle

PHYSICS_METRICS_SCHEMA = "physics_metrics_v1"
EXPERIMENT_TABLE = "experiments_physics.csv"
EXPERIMENT_COLUMNS = (
    "stage",
    "method",
    "dataset",
    "input_steps",
    "output_steps",
    "channels",
    "seed",
    "split",
    "metric",
    "value",
    "run_dir",
    "center_checkpoint",
    "base_checkpoint",
    "git_commit",
    "git_dirty",
    "created_at",
)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def comparison(base: dict[str, Any], center: dict[str, Any]) -> dict[str, Any]:
    """Reporting-only deltas; undefined metrics stay ``None``, never zero."""
    result: dict[str, Any] = {}
    for key in ("raw_mae_all", "raw_rmse_all", "raw_mape_all"):
        base_value = base.get(key)
        center_value = center.get(key)
        if base_value is None or center_value is None:
            result[key] = {"base": base_value, "center": center_value, "delta": None}
            continue
        delta = float(center_value) - float(base_value)
        result[key] = {
            "base": base_value,
            "center": center_value,
            "delta": delta,
            "relative": (delta / float(base_value)) if float(base_value) != 0.0 else None,
        }
    return result


def physics_metrics_document(
    *,
    cfg: PhysicsConfig,
    bundle: PhysicsBundle,
    split: str,
    base_metrics: dict[str, Any],
    center_metrics: dict[str, Any],
    best_metric: float | None,
    epochs_run: int,
    hashes: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema_version": PHYSICS_METRICS_SCHEMA,
        "protocol_id": cfg.protocol_id,
        "stage": "PHYS_CENTER",
        "dataset": bundle.dataset,
        "split": split,
        "input_steps": bundle.history,
        "output_steps": bundle.horizon,
        "channels": list(cfg.center.channels),
        "center_kind": cfg.center.kind,
        "seed": int(cfg.seed),
        "counts": dict(center_metrics.get("counts", {})),
        "methods": {"base": base_metrics, "center": center_metrics},
        "comparison": comparison(base_metrics, center_metrics),
        "selection": {
            "metric": "raw_mae_all",
            "split": "val",
            "best": best_metric,
        },
        "epochs_run": int(epochs_run),
        "hashes": dict(hashes),
        "identity": dict(bundle.identity),
    }
    if extra:
        document.update(extra)
    validate_physics_metrics_document(document)
    return document


def validate_physics_metrics_document(document: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "protocol_id",
        "stage",
        "dataset",
        "split",
        "methods",
        "counts",
        "selection",
        "hashes",
    }
    missing = required - set(document)
    if missing:
        raise ValueError(f"physics metrics document missing keys: {sorted(missing)}")
    if document["schema_version"] != PHYSICS_METRICS_SCHEMA:
        raise ValueError(
            f"unsupported physics metrics schema {document['schema_version']!r}; "
            f"expected {PHYSICS_METRICS_SCHEMA!r}"
        )
    methods = document["methods"]
    if not isinstance(methods, dict) or not {"base", "center"} <= set(methods):
        raise ValueError("physics metrics methods must contain 'base' and 'center'")
    selection = document["selection"]
    if not isinstance(selection, dict) or selection.get("metric") != "raw_mae_all":
        raise ValueError("physics center must be selected by deployed raw MAE")
    if selection.get("split") != "val":
        raise ValueError("physics center selection split must be val")


def append_experiment_rows(
    output_root: str | Path,
    rows: list[dict[str, Any]],
) -> Path:
    """Append rows to ``experiments_physics.csv``; create the header once."""
    path = Path(output_root) / EXPERIMENT_TABLE
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    if exists:
        with path.open("r", encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle), [])
        if tuple(header) != EXPERIMENT_COLUMNS:
            raise ValueError(
                f"{path} has an incompatible header {header}; refusing to mix tables"
            )
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPERIMENT_COLUMNS, extrasaction="raise")
        if not exists:
            writer.writeheader()
        for row in rows:
            missing = set(EXPERIMENT_COLUMNS) - set(row)
            if missing:
                raise ValueError(f"experiment row missing columns: {sorted(missing)}")
            writer.writerow({key: _jsonable(row[key]) for key in EXPERIMENT_COLUMNS})
    return path


def center_experiment_rows(
    *,
    cfg: PhysicsConfig,
    bundle: PhysicsBundle,
    document: dict[str, Any],
    run_dir: Path,
    base_checkpoint: Path,
    center_checkpoint: Path,
    git_state: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One row per method, all sharing the same run identity."""
    state = git_state or {}
    created = _now()
    rows: list[dict[str, Any]] = []
    for method in ("base", "center"):
        metrics = document["methods"][method]
        rows.append(
            {
                "stage": "PHYS_CENTER",
                "method": method,
                "dataset": bundle.dataset,
                "input_steps": bundle.history,
                "output_steps": bundle.horizon,
                "channels": "+".join(cfg.center.channels),
                "seed": int(cfg.seed),
                "split": document["split"],
                "metric": "raw_mae_all",
                "value": metrics.get("raw_mae_all"),
                "run_dir": str(run_dir),
                "center_checkpoint": str(center_checkpoint),
                "base_checkpoint": str(base_checkpoint),
                "git_commit": state.get("git_commit"),
                "git_dirty": state.get("git_dirty"),
                "created_at": created,
            }
        )
    return rows


def write_physics_metrics(run_dir: str | Path, document: dict[str, Any]) -> Path:
    validate_physics_metrics_document(document)
    return write_json(Path(run_dir) / "metrics.json", document)


__all__ = [
    "PHYSICS_METRICS_SCHEMA",
    "EXPERIMENT_TABLE",
    "EXPERIMENT_COLUMNS",
    "physics_metrics_document",
    "validate_physics_metrics_document",
    "append_experiment_rows",
    "center_experiment_rows",
    "write_physics_metrics",
    "comparison",
]
