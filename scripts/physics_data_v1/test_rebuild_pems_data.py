"""Behavior tests: fresh bootstrap, leakage, window boundaries and immutable outputs."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import rebuild_pems_data as data_tools
from pems_physics import SOURCE_COMMIT, build_graphs, file_hash


def fixture(root):
    folder = root / "raw" / "PEMS08_ASTGCN"
    folder.mkdir(parents=True)
    t = np.arange(288 * 10)[:, None]
    n = np.arange(4)[None, :]
    raw = np.stack(np.broadcast_arrays(
        100 + 30*np.sin(t/20 + n) + n,
        .1 + .03*np.sin(t/23+n),
        50 + 10*np.cos(t/25+n)), axis=-1).astype(np.float32)
    raw[0, 0, :2] = 0  # Ambiguous physical observation, still a valid flow target.
    np.savez_compressed(folder / "PEMS08.npz", data=raw)
    (folder / "PEMS08.csv").write_text("from,to,cost\n0,1,2\n0,1,2\n1,2,3\n")
    files = []
    for name in ("PEMS08.npz", "PEMS08.csv"):
        path = folder / name
        files.append({"name": name, "size_bytes": path.stat().st_size, "sha256": file_hash(path),
                      "url": f"https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/{SOURCE_COMMIT}/data/PEMS08/{name}"})
    return folder, {"dataset": "PEMS08", "shape": list(raw.shape), "files": files}, raw


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.raw_folder, self.spec, self.raw = fixture(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, **kwargs):
        return data_tools.build_bundle(self.raw_folder, self.root / "fresh", self.spec, **kwargs)

    def test_fresh_build_without_legacy_data_or_checkpoint(self):
        folder = self.build()
        self.assertEqual(data_tools.verify_bundle(folder, leakage_check=True)["holdout_perturbation"], "passed")
        dataset = data_tools.PhysicsWindows(folder, split="val")
        inp, target = dataset[0]
        self.assertEqual(inp["traffic_raw"].shape, (12, 4, 3))
        self.assertEqual(target["flow_raw"].shape, (12, 4, 1))
        self.assertNotIn("target", inp)
        self.assertNotIn("flow_raw", inp)
        self.assertFalse(list(folder.rglob("*.pt")))
        with np.load(folder / "data.npz", allow_pickle=False) as flow:
            self.assertEqual(flow["data"].shape, self.raw.shape[:2])
            self.assertTrue(flow["mask"][0, 0])
        self.assertFalse(np.load(folder / "physics/physical_reliability.npy")[0, 0])

    def test_build_is_idempotent_but_refuses_other_protocol(self):
        folder = self.build()
        original = file_hash(folder / "manifest.json")
        self.assertEqual(self.build(), folder)
        self.assertEqual(original, file_hash(folder / "manifest.json"))
        with self.assertRaisesRegex(ValueError, "different settings"):
            self.build(history=24)

    def test_detects_tampered_output(self):
        folder = self.build()
        (folder / "PEMS08.csv").write_text("from,to,cost\n0,1,3\n")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            data_tools.verify_bundle(folder)

    def test_bad_source_cannot_overwrite_existing_output(self):
        folder = self.build()
        before = file_hash(folder / "manifest.json")
        (self.raw_folder / "PEMS08.csv").write_text("broken")
        with self.assertRaises(ValueError):
            self.build()
        self.assertEqual(before, file_hash(folder / "manifest.json"))

    def test_training_statistics_ignore_holdout(self):
        a, _ = data_tools.split_bounds(len(self.raw))
        original = data_tools.fit_train_statistics(self.raw, a)
        altered = self.raw.copy()
        altered[a:] = np.nan
        changed = data_tools.fit_train_statistics(altered, a)
        for key in ("mean", "std", "periodic_mean", "occupancy_grid", "flow_grid",
                    "capacity_flow_per_5min", "supported_two_branches", "train_flow_q995"):
            np.testing.assert_array_equal(original[key], changed[key])
        self.assertEqual(original["params"], changed["params"])

    def test_relative_calendar_is_not_fake_weekday(self):
        folder = self.build()
        manifest = json.loads((folder / "manifest.json").read_text())
        self.assertFalse(manifest["calendar"]["weekday_available"])
        self.assertFalse((folder / "calendar.npz").exists())
        cfg = json.loads((folder / "configs/staeformer_L12_T12_s11.json").read_text())
        self.assertIsNone(cfg["data"]["timestamps_file"])
        self.assertFalse(cfg["data"]["day_of_week"])
        self.assertEqual(cfg["backbone"]["dow_embedding_dim"], 0)

    def test_strict_window_policy_has_no_legacy_configs(self):
        folder = self.build(policy="strict")
        self.assertEqual(list((folder / "configs").iterdir()), [])

    def test_offline_missing_source_has_actionable_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "--fetch"):
            data_tools.fetch_sources(self.root / "empty", self.spec)

    def test_download_checks_hash_before_committing(self):
        payload = b"not a valid locked source"
        with patch("urllib.request.urlopen", return_value=io.BytesIO(payload)), patch("time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "Could not fetch"):
                data_tools.fetch_sources(self.root / "download", self.spec, fetch=True)
        self.assertFalse((self.root / "download/PEMS08_ASTGCN/PEMS08.npz").exists())
        self.assertEqual(list((self.root / "download").rglob("*.part")), [])


class WindowAndGraphTests(unittest.TestCase):
    def test_target_windows_match_legacy_semantics(self):
        a, b = data_tools.split_bounds(1000)
        windows = data_tools.make_windows(1000, 12, 12)
        self.assertEqual(windows["train"][0], 12)
        self.assertEqual(windows["val"][0], a)
        self.assertEqual(windows["test"][0], b)
        for name, (lo, hi) in {"train": (0, a), "val": (a, b), "test": (b, 1000)}.items():
            self.assertTrue((windows[name] >= lo).all())
            self.assertTrue((windows[name] + 12 <= hi).all())
        strict = data_tools.make_windows(1000, 12, 12, "strict")
        self.assertEqual(strict["val"][0], a + 12)
        self.assertEqual(strict["test"][0], b + 12)

    def test_directed_pulse_duplicates_costs_and_isolate(self):
        edges = np.array([[0, 1], [0, 1], [1, 2]])
        graph = build_graphs(edges, np.array([3., 2., 4.]), 4)
        result = graph["P_down"] @ np.array([1., 0., 0., 0.])
        np.testing.assert_array_equal(result, [0., 1., 0., 0.])
        np.testing.assert_array_equal(graph["edge_index"].T, edges)
        self.assertEqual(graph["edge_multiplicity"][0, 1], 2)
        self.assertEqual(graph["cost_min"][0, 1], 2.)
        self.assertTrue((graph["P_down"][3] == 0).all())

    def test_invalid_or_empty_windows_fail(self):
        with self.assertRaises(ValueError):
            data_tools.make_windows(20, 12, 12)
        with self.assertRaises(ValueError):
            data_tools.make_windows(1000, 0, 12)


if __name__ == "__main__":
    unittest.main()
