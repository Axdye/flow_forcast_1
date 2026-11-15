"""The delivered data scripts live in exactly one tracked location.

``scripts/pems_physics.py`` predates this route and is still untracked in some
working trees.  Until it is removed, the two copies must stay byte-identical;
the check is skipped on a clean checkout where the legacy file is absent.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

from sbona.data.windows import build_window_scheme

REPO_ROOT = Path(__file__).resolve().parents[2]
DELIVERY = REPO_ROOT / "scripts" / "physics_data_v1"
DELIVERED = (
    "README.md",
    "pems_physics.py",
    "pems_sources.lock.json",
    "rebuild_pems_data.py",
    "test_rebuild_pems_data.py",
)


def test_delivered_files_are_tracked_here() -> None:
    missing = [name for name in DELIVERED if not (DELIVERY / name).is_file()]
    assert not missing, f"missing delivered data files: {missing}"


def test_legacy_untracked_copy_does_not_diverge() -> None:
    legacy = REPO_ROOT / "scripts" / "pems_physics.py"
    if not legacy.is_file():
        pytest.skip("legacy scripts/pems_physics.py is absent on this checkout")
    assert legacy.read_bytes() == (DELIVERY / "pems_physics.py").read_bytes(), (
        "scripts/pems_physics.py and scripts/physics_data_v1/pems_physics.py "
        "differ; update both or delete the legacy copy explicitly"
    )


def test_source_lock_matches_delivered_entry_points() -> None:
    lock = json.loads((DELIVERY / "pems_sources.lock.json").read_text(encoding="utf-8"))
    assert set(lock) == {"PEMS04", "PEMS08"}
    for dataset, spec in lock.items():
        assert spec["dataset"] == dataset
        names = {item["name"] for item in spec["files"]}
        assert names == {f"{dataset}.npz", f"{dataset}.csv"}
        for item in spec["files"]:
            assert len(item["sha256"]) == 64
            assert item["size_bytes"] > 0


def _import_builder(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(DELIVERY))
    importlib.invalidate_caches()
    if "rebuild_pems_data" in sys.modules:
        del sys.modules["rebuild_pems_data"]
    return importlib.import_module("rebuild_pems_data")


@pytest.mark.parametrize("total", [1000, 17856])
@pytest.mark.parametrize("horizon", [12, 24, 48])
def test_bundle_windows_match_prepared_scheme(monkeypatch, total: int, horizon: int) -> None:
    builder = _import_builder(monkeypatch)
    windows = builder.make_windows(total, 12, horizon, "target_only")
    scheme = build_window_scheme(total, 12, horizon)
    for split in ("train", "val", "test"):
        # ``target_only`` keeps a training window at origin == L even when the
        # split starts at 0; the legacy scheme does the same.
        assert windows[split].tolist() == scheme.starts[split].tolist()


def test_strict_policy_is_not_the_legacy_scheme(monkeypatch) -> None:
    builder = _import_builder(monkeypatch)
    strict = builder.make_windows(1000, 12, 12, "strict")
    scheme = build_window_scheme(1000, 12, 12)
    assert strict["val"][0] == scheme.starts["val"][0] + 12
