"""Check forensic independence, guard fairness, precise tables and offline inputs."""

import csv
import importlib.util
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from sbona.calibration.data import Forecast
from sbona.calibration.forensics import inspect, python_quantiles
from sbona.calibration.grouped import compare, fit
from sbona.calibration.metrics import LEVELS, score
from sbona.calibration.paperdata import exact_comparisons, export_curves
from sbona.calibration.timing import interleave


def data(n=128, t=2, nodes=3, start=10):
    rng = np.random.default_rng(11)
    shape = (n, t, nodes)
    return Forecast(
        np.arange(start, start + n),
        np.zeros(shape),
        np.ones(shape),
        rng.normal(size=shape),
        np.ones(shape, bool),
    )


def test_independent_quantile_matches_known_interpolation():
    assert python_quantiles([9, 1, 5], [0, 0.25, 0.5, 0.75, 1]) == [1, 3, 5, 7, 9]


def test_physics_drift_cell_and_guard_triggers_identified(tmp_path):
    calibration = data()
    evaluation = data(30, start=1000)
    calibration.sigma[:, 0, 0] = 1e-6
    evaluation.sigma[:, 0, 0] = 100
    result = inspect(calibration, evaluation, tmp_path, top=1, reference_all=True)
    assert result["reference_matches"]
    assert result["guard_counts"]["tiny_scale"] == 1
    assert result["guard_counts"]["extreme"] == 1
    assert result["mpiw90"] > 1e6
    with (tmp_path / "top_cells.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["node_index"] == "0" and rows[0]["horizon_step"] == "1"
    horizon = fit(calibration, "horizon")
    table = fit(calibration, "node_horizon", horizon.values)
    native = score(evaluation, table.predict(evaluation))["metrics"]
    assert native["mpiw90"] == pytest.approx(result["mpiw90"])
    assert native["wis"] == pytest.approx(result["wis"])


def test_guarded_wis_has_its_own_guarded_selection_and_switches():
    train, audit, cal, evaluation = [data(100, start=s) for s in (10, 300, 600, 900)]
    train.sigma[:, 0, 0] = cal.sigma[:, 0, 0] = 1e-6
    choices, diagnostics, results = compare(train, audit, cal, evaluation, 100)
    expected = min(diagnostics, key=lambda g: diagnostics[g]["audit_wis_guarded"])
    assert choices["validation_wis_guarded"] == expected
    horizon = fit(cal, "horizon")
    table = horizon if expected == "horizon" else fit(cal, expected, horizon.values)
    measured = score(evaluation, table.guarded().predict(evaluation))["metrics"]
    assert results["validation_wis_guarded"]["metrics"] == measured
    assert results["validation_wis_guarded_no_guard"]["metrics"] == results[expected]["metrics"]
    original = choices["validation_wis"]
    original_table = horizon if original == "horizon" else fit(cal, original, horizon.values)
    assert (
        results["validation_wis_post_guard"]["metrics"]
        == score(evaluation, original_table.guarded().predict(evaluation))["metrics"]
    )


def test_daily_target_time_and_node_counts_are_preserved(tmp_path):
    calibration = data()
    evaluation = data(2, t=2, nodes=2, start=287)
    table = fit(calibration[:2], "horizon")
    # Calibration and evaluation share the horizon, node counts may differ for a horizon table.
    metrics = score(evaluation, table.predict(evaluation))
    report = {"methods": {"horizon": metrics}, "levels": LEVELS.tolist()}
    export_curves(evaluation, {"horizon": table}, report, tmp_path, "dev")
    with (tmp_path / "daily_picp90_width.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(r["relative_day"], r["count"]) for r in rows] == [("0", "2"), ("1", "6")]
    assert sum(int(r["count"]) for r in rows) == evaluation.valid.sum()
    with (tmp_path / "node_picp90.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["count"]) for r in rows] == [4, 4]


def test_full_precision_values_never_roundtrip_through_float(tmp_path):
    path = tmp_path / "original.csv"
    path.write_text(
        "dataset,method,crps,wis\nPEMS08,horizon,2.0000000000000000001,4\n"
        "PEMS08,audit,1.0000000000000000001,3\n"
    )
    count, _ = exact_comparisons([path], tmp_path)
    assert count == 2
    with (tmp_path / "full_precision_source.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["crps"] == "2.0000000000000000001"
    with (tmp_path / "relative_improvements_full_precision.csv").open() as f:
        rows = list(csv.DictReader(f))
    value = next(r["reduction_percent"] for r in rows if r["metric"] == "crps")
    assert Decimal(value) != Decimal(50)


def test_paired_timing_alternates_order_and_keeps_every_observation():
    calls = []
    result, rows = interleave(
        {"A": lambda: calls.append("A"), "B": lambda: calls.append("B")},
        rounds=2,
        iterations=3,
        warmup=0,
    )
    assert len(rows) == 12
    assert calls[:4] == ["A", "B", "B", "A"]
    assert calls[6:8] == ["B", "A"]
    assert result["methods"]["A"]["count"] == 6
    assert result["methods"]["A"]["p95_ms"] >= 0


def script(name):
    path = Path(__file__).resolve().parents[2] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_plot_inputs_are_rounded_aggregates_only():
    module = script("plot_calibration_report.py")
    report = Path(__file__).resolve().parents[2] / "docs/calibration/RESULTS_20261229.md"
    rows = module.extract(report.read_text())
    assert len(rows) == 218
    assert all(row["rounded_source"] for row in rows)
    assert (
        len(
            [
                r
                for r in rows
                if r["segment"] == "test"
                and r["group"] == "matrix"
                and r["dictionary"] == "learned"
                and r["method"] == "audit"
            ]
        )
        == 6
    )


def test_official_archive_checksums_and_offline_unpack(tmp_path):
    module = script("install_calibration_offline.py")
    root = Path(__file__).resolve().parents[2]
    records = module.unpack_sources(root, tmp_path / "sources")
    assert set(records) == {"scale", "deepstuq"}
    for name in records:
        assert (
            json.loads((tmp_path / "sources" / name / ".source.json").read_text()) == records[name]
        )
    file = tmp_path / "bad"
    file.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        module.verify(file, "0" * 64)
