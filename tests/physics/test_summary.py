"""Prevent smoke runs, duplicate seeds and different protocols being pooled."""

import importlib.util
import json
from pathlib import Path

import pytest


def _module():
    path = Path(__file__).resolve().parents[2] / "scripts/summarize_experiments.py"
    spec = importlib.util.spec_from_file_location("physics_summary", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(root, name, seed, value, *, smoke=False, candidates=8):
    folder = root / name / "forecast"
    (folder / "dictionary").mkdir(parents=True)
    doc = {
        "scientific": not smoke,
        "seed": seed,
        "config": {
            "bundle": {"dataset": "PEMS08", "history": 12, "horizon": 12},
            "protocol_id": "test",
            "center": {},
            "training": {},
        },
        "base_config": {"backbone": {"name": "staeformer"}},
        "distribution": {
            "atoms": 16,
            "candidates": candidates,
            "uniform_weights": False,
            "hidden": 128,
        },
        "neighbors": 16,
        "anchors": "cluster",
        "point_weight": 1,
        "energy_weight": 1,
        "bundle_identity": {"bundle_fingerprint": "same"},
    }
    metrics = {
        "scientific": not smoke,
        "methods": {"mean": {"raw_mae_all": value}, "center": {"raw_mae_all": 15}},
        "probabilistic": {"crps": 2},
    }
    (folder / "forecast.json").write_text(json.dumps(doc))
    (folder / "metrics_val.json").write_text(json.dumps(metrics))
    (folder / "dictionary/dictionary.json").write_text(
        json.dumps({"definition": {"kind": "physics"}})
    )


def test_summary_groups_protocols_and_excludes_smoke(tmp_path):
    _run(tmp_path, "seed11", 11, 10)
    _run(tmp_path, "seed22", 22, 12)
    _run(tmp_path, "smoke", 33, 1, smoke=True)
    _run(tmp_path, "single", 11, 13, candidates=1)
    rows = _module().summarize(tmp_path)
    assert len(rows) == 2
    multiple = next(row for row in rows if row["K"] == 8)
    assert multiple["n_seeds"] == 2
    assert multiple["mean_mae_mean"] == 11
    assert multiple["mean_mae_std"] == pytest.approx(2**0.5)
    assert next(row for row in rows if row["K"] == 1)["mean_mae_std"] is None
    _run(tmp_path, "duplicate", 11, 11)
    with pytest.raises(ValueError, match="duplicate seed"):
        _module().summarize(tmp_path)
