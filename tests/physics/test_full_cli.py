"""Run the same fresh pipeline command intended for the development machine."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from sbona.physics.cli import build_parser, main


@pytest.mark.parametrize(
    ("kind", "candidates", "regions"), [("physics", 2, 1), ("learned", 1, 2), ("hybrid", 2, 1)]
)
def test_run_experiment_and_online_prediction(
    synthetic_dataset, tmp_path, capsys, kind, candidates, regions
):
    script = Path(__file__).resolve().parents[2] / "scripts/run_experiment.py"
    spec = importlib.util.spec_from_file_location("run_physics_experiment", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "complete_run"
    assert (
        module.main(
            [
                "--data-root",
                str(synthetic_dataset["root"]),
                "--output",
                str(output),
                "--atoms",
                "4",
                "--clusters",
                "2",
                "--candidates",
                str(candidates),
                "--dictionary",
                kind,
                "--regions",
                str(regions),
                "--neighbors",
                "0" if candidates == 1 else "2",
                "--smoke-batches",
                "1",
                "--device",
                "cpu",
                "--skip-diagnostics",
                "--evaluate-test",
            ]
        )
        == 0
    )
    for name in (
        "config.yaml",
        "forecast/model.pt",
        "forecast/forecast.json",
        "forecast/metrics_val.json",
        "forecast/metrics_test.json",
        "forecast/profile.json",
    ):
        assert (output / name).is_file()
    report = json.loads((output / "forecast/forecast.json").read_text())
    assert report["scientific"] is False
    profile = json.loads((output / "forecast/profile.json").read_text())
    assert profile["mean_relative_l2_error"] < 1e-5
    # Supply ONLY the last history, with an origin beyond the dataset end.
    history = tmp_path / "online_history.npz"
    np.savez(history, traffic_raw=synthetic_dataset["raw"][-12:][None], origins=np.array([600]))
    prediction = tmp_path / "prediction.npz"
    assert (
        main(
            [
                "predict",
                "--config",
                str(output / "config.yaml"),
                "--run",
                str(output / "forecast"),
                "--history",
                str(history),
                "--output",
                str(prediction),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    with np.load(prediction) as arrays:
        assert arrays["mean"].shape == (1, 12, 4, 1)
        assert np.isfinite(arrays["variance"]).all()
        np.testing.assert_allclose(arrays["weights"].sum(1), 1, atol=1e-6)
    with pytest.raises(ValueError, match="already contains files"):
        module.main(["--data-root", str(synthetic_dataset["root"]), "--output", str(output)])
    capsys.readouterr()


def test_router_commands_and_parameters_have_been_removed():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["train-router"])
    init = parser.parse_args(
        ["init-dictionary", "--config", "x", "--train-dir", "x", "--output", "x"]
    )
    assert init.kind == "physics"
