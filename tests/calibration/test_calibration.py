"""Numerical reference tests and temporal isolation for the supplemental experiments."""

import json
from dataclasses import replace

import numpy as np
import pytest

from sbona.calibration.baselines import causal_history, forest_quantiles
from sbona.calibration.data import Forecast, load_cache, split_rows
from sbona.calibration.experiment import inputs, run_calibration, score_external
from sbona.calibration.grouped import (
    GROUPS,
    cells,
    compare,
    fit,
    grouped_quantiles,
    select,
)
from sbona.calibration.metrics import COVERAGES, LEVELS, MASS, mixture_quantiles, score


def sample(n=500, t=2, nodes=3, start=20):
    rng = np.random.default_rng(11)
    shape = (n, t, nodes)
    return Forecast(
        np.arange(start, start + n, dtype=np.int64),
        np.zeros(shape),
        np.ones(shape),
        rng.normal(size=shape),
        np.ones(shape, bool),
    )


@pytest.mark.parametrize("group", GROUPS)
def test_grouped_quantiles_match_independent_numpy(group):
    data = sample(80)
    data.valid[::3, 0, 0] = False
    idx, counts = cells(data, group)
    q = grouped_quantiles(data.residual(), idx, counts, LEVELS)
    for key, count in enumerate(counts):
        if count:
            np.testing.assert_allclose(
                q[key], np.quantile(data.residual()[idx == key], LEVELS), atol=2e-7
            )
        else:
            assert np.isnan(q[key]).all()


def test_score_matches_independent_scalar_formula_and_chunks():
    data = sample(3, 2, 2)
    data.valid[1, 1, 0] = False
    q = np.broadcast_to(np.linspace(-2, 2, len(LEVELS)), (*data.mean.shape, len(LEVELS)))
    computed = score(data, lambda i, h, n: q[i, h, n], chunk=1)
    combined = score(data, lambda i, h, n: q[i, h, n], chunk=4096)
    assert computed["metrics"] == pytest.approx(combined["metrics"])
    expected = {k: [] for k in computed["metrics"] if not any(z in k for z in ("node", "picp"))}
    hit = {c: [] for c in COVERAGES}
    for i, h, n in zip(*data.valid.nonzero(), strict=True):
        y = data.target[i, h, n]
        pred = q[i, h, n]
        loss = np.array(
            [max(tau * (y - v), (tau - 1) * (y - v)) for tau, v in zip(LEVELS, pred, strict=True)]
        )
        expected["crps"].append(2 * np.dot(MASS, loss))
        wis = 0.5 * abs(pred[len(LEVELS) // 2] - y)
        for c in COVERAGES:
            lo = pred[np.argmin(abs(LEVELS - (100 - c) / 200))]
            hi = pred[np.argmin(abs(LEVELS - (100 + c) / 200))]
            alpha = 1 - c / 100
            interval = hi - lo + 2 / alpha * (max(lo - y, 0) + max(y - hi, 0))
            hit[c].append(lo <= y <= hi)
            expected[f"mpiw{c}"].append(hi - lo)
            expected[f"winkler{c}"].append(interval)
            if c != 95:
                wis += alpha / 2 * interval
        expected["wis"].append(wis / 3.5)
    for key, values in expected.items():
        assert computed["metrics"][key] == pytest.approx(np.mean(values))
    for c in COVERAGES:
        assert computed["metrics"][f"picp{c}"] == np.mean(hit[c])
    assert len(LEVELS) == 49 and MASS.sum() == pytest.approx(1)
    np.testing.assert_allclose(LEVELS, 1 - LEVELS[::-1])


def test_constant_distribution_crps_equals_absolute_error():
    data = sample()
    q = score(data, lambda i, h, n: np.zeros((len(i), 49)))
    assert q["metrics"]["crps"] == pytest.approx(abs(data.target).mean())


def test_subset_metrics_omit_unavailable_full_distribution_scores():
    data = sample()
    levels = np.array([0.05, 0.95])
    q = score(data, lambda i, h, n: np.tile([-1.0, 1.0], (len(i), 1)), levels)
    assert set(q["metrics"]) == {
        "mpiw90",
        "winkler90",
        "picp90",
        "node_std90",
        "node_gap90",
        "worst10_picp90",
    }


def test_masked_values_never_enter_scores_or_quantiles():
    data = sample()
    data.valid[::2, 0, 0] = False
    before = fit(data, "horizon")
    data.target[~data.valid] = np.nan
    data.mean[~data.valid] = np.inf
    data.sigma[~data.valid] = np.nan
    after = fit(data, "horizon")
    np.testing.assert_equal(before.values, after.values)
    assert np.isfinite(list(score(data, after.predict(data))["metrics"].values())).all()


def test_monotonicity_and_negative_scales_checked():
    data = sample()
    with pytest.raises(ValueError, match="scale"):
        replace(data, sigma=-data.sigma)
    with pytest.raises(ValueError, match="scale"):
        replace(data, sigma=np.zeros_like(data.sigma))
    with pytest.raises(ValueError, match="crossing"):
        score(data, lambda i, h, n: np.tile(np.arange(49)[::-1], (len(i), 1)))
    for c in [0, -1]:
        with pytest.raises(ValueError):
            score(data, lambda i, h, n: np.zeros((len(i), 49)), chunk=c)


def test_split_identical_before_test_and_no_overlapping_targets():
    val = sample(1000, 12)
    dev = split_rows(val)
    test = split_rows(val, sample(60, 12, start=2000))
    for x, y in zip(dev[:3], test[:3], strict=True):
        np.testing.assert_equal(x.origins, y.origins)
    for x, y in zip(dev[:-1], dev[1:], strict=True):
        assert x.origins[-1] + 12 <= y.origins[0]
    with pytest.raises(ValueError, match="overlap"):
        split_rows(val, sample(60, 12, start=val.origins[-1] + 10))
    with pytest.raises(ValueError, match="not enough"):
        split_rows(sample(30, 12))


def test_sparse_history_never_uses_future_residual():
    a = sample(20, 3, 2)
    b = sample(10, 3, 2, start=70)
    x, _ = causal_history((a, b), 4)
    changed = replace(b, target=b.target.copy())
    changed.target[4:] = 1e9
    y, _ = causal_history((a, changed), 4)
    np.testing.assert_equal(x[: len(a.origins) + 5], y[: len(a.origins) + 5])
    np.testing.assert_equal(x[len(a.origins)], 0)
    np.testing.assert_allclose(x[-1, -1], b.target[-2, 0])


def test_guardrails_fallback_by_horizon_and_empty_cells():
    data = sample(80, 2, 3)
    table = fit(data, "node_horizon", fit(data, "horizon").values)
    q = table.values.copy()
    q[0] = 100
    table = replace(table, values=q)
    guarded = table.guarded()
    assert guarded.reasons["extreme"] == 1
    np.testing.assert_allclose(
        guarded.predict(data)(np.array([0]), np.array([0]), np.array([0])),
        guarded.fallback[0, None],
    )
    np.testing.assert_allclose(table.values[0], 100)
    empty = fit(data, "node_horizon_hour", fit(data, "horizon").values)
    later = sample(5, 2, 3, start=9999)
    assert np.isfinite(empty.predict(later)(*np.nonzero(later.valid))).all()


def test_node_selection_is_used_instead_of_forced_joint():
    data = sample(1500, t=2)
    # Large stable node scale differences. Horizon-free groups have ample counts.
    data.target *= np.array([0.1, 3.0, 20.0])
    train, audit, cal, evaluation = split_rows(data)
    choices, stats, results = compare(train, audit, cal, evaluation, min_count=800)
    assert stats["node"]["min_count"] >= 800 > stats["node_horizon"]["min_count"]
    assert choices["audit"] == "node"
    assert results["audit"]["metrics"] == results["node"]["metrics"]
    assert results["raw_node_horizon"]["metrics"] == results["node_horizon"]["metrics"]


def test_qrf_empirical_distribution_not_quantiles_of_tree_means():
    x = np.zeros((20, 2))
    y = np.c_[np.arange(20), np.arange(20) * 2]
    result = forest_quantiles(x, y, np.zeros((3, 2)), [0.1, 0.5, 0.9], trees=2)
    np.testing.assert_equal(result[0, 0], [1, 9, 17])
    np.testing.assert_equal(result[0, 1], [2, 18, 34])


def native_cache(tmp_path):
    data = sample(500)
    run = tmp_path / "run"
    folder = run / "forecast"
    (folder / "dictionary").mkdir(parents=True)
    doc = {
        "seed": 11,
        "neighbors": 0,
        "config": {"bundle": {"dataset": "PEMS08", "horizon": 2, "steps_per_day": 288}},
        "base_config": {"backbone": {"name": "staeformer"}},
        "scientific": True,
        "model_sha256": "model",
        "bundle_identity": {"bundle_fingerprint": "bundle"},
        "distribution": {"candidates": 2},
    }
    (folder / "forecast.json").write_text(json.dumps(doc))
    (folder / "dictionary/dictionary.json").write_text(
        json.dumps({"definition": {"kind": "learned"}})
    )
    arrays = dict(
        origins=data.origins,
        mean=data.mean,
        variance=data.sigma**2,
        target=data.target,
        valid=data.valid,
        neighbors=0,
        seed=11,
        split="val",
        limited=False,
        model_sha256="model",
        bundle_fingerprint="bundle",
    )
    np.savez(folder / "predictions_val.npz", **arrays)
    return run, doc, arrays


def test_cache_identity_and_metadata_enforced(tmp_path):
    run, doc, arrays = native_cache(tmp_path)
    assert load_cache(run / "forecast", "val", doc)[1] is False
    arrays["model_sha256"] = "wrong"
    np.savez(run / "forecast/predictions_val.npz", **arrays)
    with pytest.raises(ValueError, match="mismatch"):
        inputs(run, False)


def test_validation_does_not_open_test_and_csv_roundtrip(tmp_path, monkeypatch):
    run, _, _ = native_cache(tmp_path)
    (run / "forecast/predictions_test.npz").write_text("not a valid archive")
    report = run_calibration(run, tmp_path / "scores", min_count=50)
    assert report["source"]["split"] == "validation_holdout"
    assert len(report["methods"]) >= 11
    assert (tmp_path / "scores/scores.csv").read_text().count("\n") > 11
    assert "bootstrap" not in json.dumps(report).lower()
    assert "p_value" not in json.dumps(report)
    with pytest.raises(ValueError, match="output exists"):
        run_calibration(run, tmp_path / "scores", min_count=50)
    with pytest.raises(ValueError, match="dictionary|weights|archive|allow_pickle"):
        inputs(run, True)


def test_external_predictions_must_match_run_and_origins(tmp_path):
    run, _, _ = native_cache(tmp_path)
    info, folds = inputs(run, False)
    evaluation = folds[-1]
    q = np.broadcast_to(np.linspace(-1, 1, 49), (*evaluation.mean.shape, 49))
    out = tmp_path / "external.npz"
    np.savez(
        out,
        quantiles=q,
        levels=LEVELS,
        origins=evaluation.origins,
        source=json.dumps(info),
        method="example",
        protocol=json.dumps({}),
    )
    name, result = score_external(out, evaluation, info)
    assert name == "example" and "wis" in result["metrics"]
    wrong = {**info, "model_sha256": "wrong"}
    with pytest.raises(ValueError, match="misaligned"):
        score_external(out, evaluation, wrong)


def test_mixture_quantile_inverse_with_zero_weights():
    q = mixture_quantiles(np.array([[100.0, 0.0, 10.0]]), np.array([[0.0, 0.3, 0.7]]))
    assert (q[0, LEVELS <= 0.3] == 0).all()
    assert (q[0, LEVELS > 0.3] == 10).all()


def test_selected_partition_unchanged_by_holdout_targets():
    folds = split_rows(sample(800))
    choices, _ = select(*folds[:3], 100)
    changed = replace(folds[-1], target=np.full_like(folds[-1].target, 1e8))
    next_choices, _, _ = compare(*folds[:3], changed, 100)
    assert next_choices == choices


@pytest.mark.parametrize("group", GROUPS)
def test_deployment_table_roundtrip_matches_numpy_without_targets(tmp_path, group):
    import torch

    from sbona.calibration.deployment import TorchCalibrator, load_table, save_table

    data = sample(80)
    horizon = fit(data, "horizon")
    table = (horizon if group == "horizon" else fit(data, group, horizon.values)).guarded()
    source = {"horizon": 2, "model_sha256": "example"}
    path = tmp_path / "table.npz"
    save_table(path, table, source)
    loaded = load_table(path, source)
    deploy = TorchCalibrator(loaded, 2, 3)
    with torch.inference_mode():
        q = deploy(torch.tensor(data.mean), torch.tensor(data.sigma**2), torch.tensor(data.origins))
    i, h, n = np.nonzero(data.valid)
    np.testing.assert_allclose(q.numpy()[i, h, n], table.predict(data)(i, h, n))
    with pytest.raises(ValueError, match="mismatch"):
        load_table(path, {"horizon": 2, "model_sha256": "wrong"})


def test_float32_external_levels_preserve_supported_metrics():
    data = sample()

    def q(i, h, n):
        return np.tile(np.linspace(-1, 1, len(LEVELS)), (len(i), 1))

    a = score(data, q, LEVELS)
    b = score(data, q, LEVELS.astype(np.float32))
    assert b["metrics"] == pytest.approx(a["metrics"], rel=1e-6)
