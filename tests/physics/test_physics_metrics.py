"""The physics metrics schema and its experiment table are independent of SBoN."""

from __future__ import annotations

import csv
import json

import pytest

from sbona.physics.evaluation import (
    EXPERIMENT_COLUMNS,
    EXPERIMENT_TABLE,
    PHYSICS_METRICS_SCHEMA,
    append_experiment_rows,
    center_experiment_rows,
    comparison,
    physics_metrics_document,
    validate_physics_metrics_document,
    write_physics_metrics,
)


def _metrics(mae: float | None, rmse: float | None = 2.0) -> dict:
    return {
        "counts": {"valid_elements": 100},
        "raw_mae_all": mae,
        "raw_rmse_all": rmse,
        "raw_mape_all": 10.0 if mae is not None else None,
        "per_horizon": {},
    }


def test_document_schema_and_comparison(physics_config, bundle, tmp_path) -> None:
    document = physics_metrics_document(
        cfg=physics_config,
        bundle=bundle,
        split="val",
        base_metrics=_metrics(4.0),
        center_metrics=_metrics(3.5),
        best_metric=3.5,
        epochs_run=2,
        hashes={"any": "hash"},
    )
    assert document["schema_version"] == PHYSICS_METRICS_SCHEMA
    assert document["stage"] == "PHYS_CENTER"
    assert document["selection"] == {"metric": "raw_mae_all", "split": "val", "best": 3.5}
    assert document["comparison"]["raw_mae_all"]["delta"] == pytest.approx(-0.5)
    validate_physics_metrics_document(document)
    path = write_physics_metrics(tmp_path, document)
    assert json.loads(path.read_text())["methods"]["center"]["raw_mae_all"] == 3.5

    document["selection"]["metric"] = "oracle_mae_all"
    with pytest.raises(ValueError, match="deployed raw MAE"):
        validate_physics_metrics_document(document)


def test_undefined_metrics_never_become_zero() -> None:
    result = comparison(_metrics(None), _metrics(3.0))
    assert result["raw_mae_all"] == {"base": None, "center": 3.0, "delta": None}


def test_experiment_table_is_append_only(physics_config, bundle, tmp_path) -> None:
    document = physics_metrics_document(
        cfg=physics_config,
        bundle=bundle,
        split="val",
        base_metrics=_metrics(4.0),
        center_metrics=_metrics(3.0),
        best_metric=3.0,
        epochs_run=1,
        hashes={},
    )
    rows = center_experiment_rows(
        cfg=physics_config,
        bundle=bundle,
        document=document,
        run_dir=tmp_path / "run",
        base_checkpoint=tmp_path / "base.pt",
        center_checkpoint=tmp_path / "center.pt",
        git_state={"git_commit": "abc", "git_dirty": False},
    )
    assert [row["method"] for row in rows] == ["base", "center"]
    table = append_experiment_rows(tmp_path, rows)
    append_experiment_rows(tmp_path, rows)
    with table.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == EXPERIMENT_COLUMNS
        stored = list(reader)
    assert len(stored) == 4
    assert table.name == EXPERIMENT_TABLE
    assert {row["channels"] for row in stored} == {"flow+occupancy+speed"}
