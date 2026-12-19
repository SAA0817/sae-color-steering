import sys
import unittest
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]

from fpsae import analysis as A  # noqa: E402


def shards(seed_shift=(0.0, 0.0, 0.0), n=20):
    rng = np.random.default_rng(0)
    base = rng.normal(-1.0, 0.5, size=n)
    out = []
    for s, shift in zip((1, 2, 3), seed_shift):
        rows = []
        for i in range(n):
            for direction, scale in (("target", 1.0), ("random", 0.1)):
                rows.append({"scene_id": f"s{i}", "side": 0, "group_id": f"g{i // 2}", "split": "test_iid",
                             "kind": "remove", "magnitude": "matched", "direction": direction, "mean_norm": 4.0,
                             "effect": {"target": scale * (base[i] + shift), "other_side": 0.05, "shape": -0.02}})
        out.append({"seed": s, "color": "red", "matched": True, "rows": rows})
    return out


class Analysis(unittest.TestCase):
    def test_collect_and_metrics(self):
        cells = A.collect(shards())
        cell = cells[("red", "remove", "matched", "target")]
        self.assertEqual(cell["effects"]["target"].shape, (20, 3))
        sa = A.sign_agreement(cell["effects"]["target"], -1)
        self.assertGreaterEqual(sa["observed"], sa["independence"])
        self.assertAlmostEqual(A.dispersion(cell["effects"]["target"]), 0.0)
        sel = A.selectivity(cell, cells[("red", "remove", "matched", "random")], -1)
        self.assertTrue(all(abs(r - 10.0) < 1e-9 for r in sel["target_over_random"]))

    def test_variance_components(self):
        rng = np.random.default_rng(1)
        items = rng.normal(0, 2.0, size=(400, 1))
        seeds = np.array([[-1.0, 0.0, 1.0]])
        vc = A.variance_components(items + seeds + rng.normal(0, 0.1, size=(400, 3)))
        self.assertAlmostEqual(vc["seed"], 1.0, delta=0.05)
        self.assertAlmostEqual(vc["item"], 4.0, delta=0.8)

    def test_bootstrap_and_holm(self):
        groups = [f"g{i // 3}" for i in range(30)]
        x = np.arange(30.0)
        est, lo, hi, vals = A.bootstrap(groups, lambda idx: x[idx].mean(), replicates=500)
        self.assertTrue(lo < est < hi)
        self.assertLess(A.one_sided_p(vals), 0.01)
        adj = A.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adj["a"], 0.03); self.assertAlmostEqual(adj["c"], 0.06); self.assertAlmostEqual(adj["b"], 0.06)

    def test_input_checks(self):
        sh = shards()
        sh[2]["rows"] = [r for r in sh[2]["rows"] if r["scene_id"] != "s0"]
        with self.assertRaises(ValueError):            # an item missing in one seed
            A.collect(sh)
        sh = shards()
        sh[0]["rows"].append(dict(sh[0]["rows"][0]))
        with self.assertRaises(ValueError):            # duplicate row
            A.collect(sh)
        with self.assertRaises(ValueError):            # a whole seed missing
            A.collect(shards()[:2])
        sh = shards(); sh[2] = {"seed": 3, "color": "red", "matched": False, "rows": []}
        self.assertEqual(A.collect(sh)[("red", "remove", "matched", "target")]["seeds"], [1, 2])

    def test_image_level_and_stack(self):
        sh = shards()
        for shard in sh:                               # make s1 a second object (side 1) of image s0
            for r in shard["rows"]:
                if r["scene_id"] == "s1":
                    r["scene_id"], r["side"], r["group_id"] = "s0", 1, "g0"
        cell = A.collect(sh)[("red", "remove", "matched", "target")]
        img = A.image_level(cell)
        self.assertEqual(len(img["items"]), 19)
        i0 = img["items"].index("s0")
        self.assertEqual(img["objects_per_image"][i0], 2)
        np.testing.assert_allclose(img["effects"]["target"][i0], cell["effects"]["target"][:2].mean(0))
        both = A.stack([img, img])
        self.assertEqual(both["effects"]["target"].shape, (38, 3))

    def test_h3_parts(self):
        cells = A.collect(shards())
        t, r = cells[("red", "remove", "matched", "target")], cells[("red", "remove", "matched", "random")]
        parts = A.h3_parts(t, r, None, -1)
        idx = np.arange(len(t["items"]))
        expected_t = -t["effects"]["target"].mean(0)
        self.assertAlmostEqual(parts["random"](idx), float(np.min(expected_t - (-r["effects"]["target"].mean(0)))))
        self.assertAlmostEqual(parts["offtarget"](idx), float(np.min(expected_t - 0.035)))
        bad = dict(r, items=r["items"][::-1])
        with self.assertRaises(ValueError):
            A.h3_parts(t, bad, None, -1)


if __name__ == "__main__":
    unittest.main()
