import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "fpsae" / "shared")]

from fpsae import matching as M  # noqa: E402


VARIANTS = ("base", "a", "b", "c", "d", "e")


def manifest(n_val=1):
    groups = []
    for split in ("train", "validation", "test_iid", "test_composition"):
        for i in range(n_val if split == "validation" else 1):
            groups.append({"group_id": f"{split}{i}", "split": split,
                           "scenes": [{"variant": v, "objects": [{"color": "red"}, {"color": "blue"}]}
                                      for v in VARIANTS]})
    return {"groups": groups}


class Matching(unittest.TestCase):
    def test_only_validation_is_read(self):
        got = {g["split"] for g, _ in M.scenes_for_split(manifest(), expected_groups=1)}
        self.assertEqual(got, {"validation"})
        self.assertEqual(len(M.scenes_for_split(manifest(40))), 240)
        for bad in (("test_iid",), ("validation", "test_iid"), ("train",)):
            with self.assertRaises(ValueError):
                M.scenes_for_split(manifest(), bad, expected_groups=1)

    def test_manifest_checks(self):
        with self.assertRaises(ValueError):           # 39 of 40 validation groups
            M.scenes_for_split(manifest(39))
        m = manifest(40)
        m["groups"][0]["split"] = "holdout"            # unknown split
        with self.assertRaises(ValueError):
            M.scenes_for_split(m)
        m = manifest(40)
        m["groups"][1]["scenes"].pop()                 # a validation group missing a scene
        with self.assertRaises(ValueError):
            M.scenes_for_split(m)

    def test_loader_refuses_test_groups(self):
        calls = []
        load = lambda *args: calls.append(args) or {}
        m = manifest()
        for group in m["groups"]:
            if group["split"] == "validation":
                M.load_matching_scene(load, "c", group, group["scenes"][0], 6)
            else:
                with self.assertRaises(PermissionError):
                    M.load_matching_scene(load, "c", group, group["scenes"][0], 6)
        self.assertEqual(calls, [("c", "validation0", "base", 6)])

    def test_no_validation_groups_raises(self):
        m = manifest()
        m["groups"] = [g for g in m["groups"] if g["split"] != "validation"]
        with self.assertRaises(ValueError):
            M.scenes_for_split(m, expected_groups=1)

    def test_zero_coverage_object_raises(self):
        with self.assertRaises(ValueError):
            M.object_codes(np.ones((2, 3)), np.array([[1.0, 0.0], [0.0, 0.0]]))

    def test_coverage_threshold_matches_edit_mask(self):
        from fpsae.intervene import MASK_THRESHOLD
        self.assertEqual(M.TOKEN_COVERAGE, MASK_THRESHOLD)

    def test_auroc_matches_pairwise_definition(self):
        rng = np.random.default_rng(0)
        scores = rng.integers(0, 4, size=(30, 5)).astype(float)
        labels = rng.random(30) < 0.4
        got = M.auroc_columns(scores, labels)
        for j in range(5):
            pos, neg = scores[labels, j], scores[~labels, j]
            want = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
            self.assertAlmostEqual(got[j], want)

    def test_object_codes_weighted_mean(self):
        z = np.array([[1.0, 0], [3.0, 2]])
        cov = np.array([[1.0, 1.0], [0.0, 2.0]])
        np.testing.assert_allclose(M.object_codes(z, cov), [[2.0, 1.0], [3.0, 2.0]])

    def _stats(self, freq, aurocs, mean_pos):
        width = len(freq)
        aurocs_all = {c: np.full(width, 0.5) for c in M.COLORS}
        aurocs_all.update(aurocs)
        return {"frequency": np.array(freq), "aurocs": aurocs_all,
                "pos_active_sum": {c: np.array(mean_pos, float) for c in M.COLORS},
                "pos_active_count": {c: np.ones(width, int) for c in M.COLORS}}

    def test_frequency_filter_and_ties(self):
        # Feature 0 has the best AUROC but fires too often; 1 and 2 tie, 2 has larger mean.
        stats = self._stats([0.9, 0.1, 0.1, 0.1], {"red": np.array([0.99, 0.9, 0.9, 0.7])}, [9, 1, 2, 5])
        row = M.match_color(stats, "red")
        self.assertTrue(row["matched"])
        self.assertEqual(row["feature"], 2)
        self.assertEqual(row["runner_up"], 1)
        stats = self._stats([0.1, 0.1], {"red": np.array([0.9, 0.9])}, [1, 1])
        self.assertEqual(M.match_color(stats, "red")["feature"], 0)

    def test_unmatched_below_threshold(self):
        stats = self._stats([0.1, 0.1], {"red": np.array([0.79, 0.6])}, [1, 1])
        row = M.match_color(stats, "red")
        self.assertFalse(row["matched"])
        self.assertIn("0.79", row["reason"])
        stats = self._stats([0.001, 0.9], {"red": np.array([0.99, 0.99])}, [1, 1])
        self.assertFalse(M.match_color(stats, "red")["matched"])

    def test_nontarget(self):
        stats = self._stats([0.10, 0.11, 0.115, 0.30, 0.10],
                            {"red": np.array([0.95, 0.65, 0.5, 0.5, 0.5])}, [1] * 5)
        # 1 is selective for red (0.65 >= 0.6); 3 is out of frequency range; 4 is closest.
        self.assertEqual(M.nontarget_feature(stats, 0), 4)
        stats = self._stats([0.10, 0.5], {}, [1, 1])
        self.assertIsNone(M.nontarget_feature(stats, 0))

    def test_natural_edit_norms(self):
        z = np.array([[3.0, 0], [0.0, 0], [1.0, 0], [5.0, 0]])
        cov = np.array([[1, 1, 0, 0], [0, 0, 1, 0.4]], float)
        rows = {"red": {"matched": True, "feature": 0, "mu_active": 2.0},
                "blue": {"matched": False}}
        remove, insert = {c: [] for c in M.COLORS}, {c: [] for c in M.COLORS}
        M.natural_edit_norms(z, cov, [{"color": "red"}, {"color": "green"}], rows, 2.0, remove, insert)
        self.assertEqual(remove["red"], [6.0])          # inactive token 1 skipped
        self.assertEqual(insert["red"], [2.0])          # side 1: token 2 only (token 3 coverage 0.4)
        self.assertEqual(remove["blue"] + insert["blue"], [])

    def test_random_direction_shared_and_unit(self):
        a, b = M.random_direction(3584, "red"), M.random_direction(3584, "red")
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(np.linalg.norm(a), 1.0)
        self.assertLess(abs(a @ M.random_direction(3584, "blue")), 0.1)

    def test_accumulator_end_to_end(self):
        rng = np.random.default_rng(1)
        acc = M.Accumulator(8)
        for _ in range(40):
            colors = rng.choice(M.COLORS, size=2, replace=False)
            cov = np.zeros((2, 10)); cov[0, :5] = 1; cov[1, 5:] = 1
            z = np.zeros((10, 8))
            z[:, 7] = rng.random(10) * (rng.random(10) < 0.3)
            for side, c in enumerate(colors):
                if c == "green":
                    z[side * 5:(side + 1) * 5, 3] = 2.0
            acc.add(z, cov, [{"color": c} for c in colors])
        stats = acc.finish()
        row = M.match_color(stats, "green")
        self.assertTrue(row["matched"])
        self.assertEqual(row["feature"], 3)
        self.assertAlmostEqual(row["auroc"], 1.0)
        self.assertAlmostEqual(row["mu_active"], 2.0)


if __name__ == "__main__":
    unittest.main()
