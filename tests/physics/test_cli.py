"""The physics CLI is a separate entry point and never touches legacy runs."""

from __future__ import annotations

import json

import pytest

from sbona.physics.cli import main
from sbona.physics.config import PhysicsConfigError, load_physics_config


def _write_config(physics_config, tmp_path):
    path = tmp_path / "physics.yaml"
    path.write_text(physics_config.to_yaml(), encoding="utf-8")
    return path


def test_validate_input_bundle_only(physics_config, bundle, tmp_path, capsys) -> None:
    path = _write_config(physics_config, tmp_path)
    code = main(
        [
            "validate-input",
            "--config",
            str(path),
            "--bundle-only",
            "--split",
            "val",
            "--batch-size",
            "2",
        ]
    )
    assert code == 0
    document = json.loads(capsys.readouterr().out)
    assert document["bundle"]["dataset"] == physics_config.bundle.dataset
    assert document["batch"]["base_input_history"] == [
        2,
        bundle.history,
        bundle.num_nodes,
        1,
    ]
    assert document["batch"]["target"][0] == 2
    assert document["base"].startswith("skipped")
    assert load_physics_config(path).hash == physics_config.hash


def test_existing_run_dir_requires_an_explicit_choice(
    physics_config, tmp_path, base_checkpoint
) -> None:
    path = _write_config(physics_config, tmp_path)
    output_root = tmp_path / "outputs"
    run_dir = output_root / "center" / "occupied"
    run_dir.mkdir(parents=True)
    (run_dir / "old.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(PhysicsConfigError, match="already contains files"):
        main(
            [
                "train-center",
                "--config",
                str(path),
                "--output-root",
                str(output_root),
                "--base-checkpoint",
                str(base_checkpoint),
                "--run-id",
                "occupied",
                "--device",
                "cpu",
            ]
        )
    assert (run_dir / "old.txt").read_text(encoding="utf-8") == "keep me"
