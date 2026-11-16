"""End-to-end CLI wiring for the C4/C5 commands on the synthetic bundle."""

from __future__ import annotations

import json

from sbona.physics.cli import main


def _write_config(physics_config, root) -> str:
    path = root / "physics_cli.yaml"
    path.write_text(physics_config.to_yaml(), encoding="utf-8")
    return str(path)


def test_c4_c5_cli_pipeline(
    physics_config,
    base_checkpoint,
    residual_caches,
    synthetic_dataset,
    tmp_path,
) -> None:
    root = synthetic_dataset["root"]
    config = _write_config(physics_config, tmp_path)
    output_root = tmp_path / "outputs"
    common = [
        "--config",
        config,
        "--data-root",
        str(root),
        "--output-root",
        str(output_root),
        "--base-checkpoint",
        str(base_checkpoint),
        "--device",
        "cpu",
    ]
    center_checkpoint = str(residual_caches["checkpoint"])
    assert (
        main(
            [
                "export-residuals",
                *common,
                "--center-checkpoint",
                center_checkpoint,
                "--splits",
                "train",
                "val",
                "--batch-limit",
                "2",
                "--residual-id",
                "cli_smoke",
            ]
        )
        == 0
    )
    root_dir = output_root / "residuals" / physics_config.bundle.dataset / "cli_smoke"
    train_dir = root_dir / "train"
    val_dir = root_dir / "val"
    assert (train_dir / "metadata.json").is_file()
    assert (val_dir / "residuals.npz").is_file()
    export = json.loads((root_dir / "export.json").read_text())
    assert {entry["split"] for entry in export["splits"]} == {"train", "val"}

    analysis_dir = tmp_path / "analysis"
    assert (
        main(
            [
                "analyze-residuals",
                "--train-dir",
                str(train_dir),
                "--val-dir",
                str(val_dir),
                "--output",
                str(analysis_dir),
                "--dimensions",
                "2",
                "--max-fit-samples",
                "32",
            ]
        )
        == 0
    )
    analysis = json.loads((analysis_dir / "residual_analysis.json").read_text())
    assert analysis["rows"][0]["dimension"] == 2

    dictionary_dir = tmp_path / "dictionary"
    assert (
        main(
            [
                "init-dictionary",
                *common,
                "--train-dir",
                str(train_dir),
                "--val-dir",
                str(val_dir),
                "--output",
                str(dictionary_dir),
                "--kind",
                "cluster",
                "--clusters",
                "2",
                "--atoms",
                "2",
            ]
        )
        == 0
    )
    assert (dictionary_dir / "dictionary.json").is_file()
    assert (dictionary_dir / "initialization.json").is_file()

    projection_dir = tmp_path / "projection"
    assert (
        main(
            [
                "project-residuals",
                *common,
                "--dictionary",
                str(dictionary_dir),
                "--residuals",
                str(val_dir),
                "--output",
                str(projection_dir),
                "--ridge",
                "1e-4",
            ]
        )
        == 0
    )
    projection = json.loads((projection_dir / "projection.json").read_text())
    assert projection["oracle"]["raw_mae_all"] is not None
    assert projection["center"]["raw_mae_all"] is not None

    coefficients_dir = tmp_path / "coefficients"
    assert (
        main(
            [
                "train-coefficients",
                *common,
                "--dictionary",
                str(dictionary_dir),
                "--train-dir",
                str(train_dir),
                "--val-dir",
                str(val_dir),
                "--output",
                str(coefficients_dir),
                "--predictor",
                "linear",
                "--batch-limit",
                "2",
            ]
        )
        == 0
    )
    document = json.loads((coefficients_dir / "coefficients.json").read_text())
    assert document["evaluation_scope"] == "limited_smoke"
    for method in ("center", "oracle", "predicted"):
        assert document["methods"][method]["raw_mae_all"] is not None
    assert (coefficients_dir / "predictor.pt").is_file()


def test_cli_exposes_new_commands() -> None:
    from sbona.physics.cli import build_parser

    parser = build_parser()
    help_text = parser.format_help()
    for command in (
        "export-residuals",
        "analyze-residuals",
        "init-dictionary",
        "project-residuals",
        "fit-dictionary",
        "train-coefficients",
    ):
        assert command in help_text
