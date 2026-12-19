import copy
import unittest
import numpy as np
from analyze_insert import (bootstrap_indices, indices_sha, metrics, scene_summary, target_flags,
                            validate_roles, verify_inventory, id_gap_decomposition, COLORS, METHODS, PANELS)


def roles(changing=False):
    return [{"panel": p, "seed": s, "color": c, "method": m, "feature": pi if changing else 0}
            for pi, p in enumerate(PANELS) for s in (1, 2, 3) for c in COLORS for m in METHODS]


class AnalysisSyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.indices = bootstrap_indices()

    def test_all_equal_degeneracy(self):
        got = metrics(np.ones((6, 40, 4, 3, 5)))
        self.assertTrue(np.all(got["W"] == 0))
        self.assertTrue(np.all(got["B"] == 0))

    def test_absolute_before_scene_mean(self):
        e = np.zeros((6, 40, 4, 3, 5))
        e[:, :20, 0] = 1
        e[:, 20:, 0] = -1
        got = metrics(e)
        self.assertAlmostEqual(got["W"].mean(), .5)
        self.assertEqual(float(np.abs(e.mean(axis=1)).max()), 0.)

    def test_panel_axis(self):
        e = np.broadcast_to(np.arange(4)[None, None, :, None, None], (6, 40, 4, 3, 5)).copy()
        got = metrics(e)
        np.testing.assert_allclose(got["W"], 10 / 6)
        np.testing.assert_array_equal(got["B"], 0)

    def test_dictionary_axis(self):
        e = np.broadcast_to(np.arange(3)[None, None, None, :, None], (6, 40, 4, 3, 5)).copy()
        got = metrics(e)
        np.testing.assert_allclose(got["B"], 4 / 3)
        np.testing.assert_array_equal(got["W"], 0)

    def test_same_id_exact_zero(self):
        e = np.broadcast_to(np.arange(3)[None, None, None, :, None], (6, 40, 4, 3, 5)).copy()
        result = id_gap_decomposition(e, {"roles": roles()})
        self.assertEqual(result["C"]["W"], 0)
        self.assertEqual(result["C"]["different_ID_fraction"], 0)
        self.assertIsNone(result["C"]["conditional_mean_gap"])

    def test_decomposition_product(self):
        e = np.broadcast_to(np.arange(4)[None, None, :, None, None], (6, 40, 4, 3, 5)).copy()
        result = id_gap_decomposition(e, {"roles": roles(True)})
        self.assertAlmostEqual(result["A"]["W"], result["A"]["different_ID_fraction"] * result["A"]["conditional_mean_gap"])

    def test_prediction_denominators(self):
        self.assertEqual(target_flags(["red", "red", "circle"], ["blue", "red", "square"], "blue"), [1, 0, 1, 1, 1])
        self.assertEqual(target_flags(["blue", "red", "circle"], ["red", "red", "circle"], "blue"), [1, 0, 0, 0, 0])

    def test_color_equal_weight_and_constant_interval(self):
        v = np.zeros((6, 40))
        v[0] = 1
        result = scene_summary(v, self.indices)
        self.assertAlmostEqual(result["point"], 1 / 6)
        np.testing.assert_allclose(result["interval_97_5"], [1 / 6, 1 / 6])
        self.assertEqual(scene_summary(v, self.indices, [1, 2, 3, 4, 5])["point"], 0)

    def test_shared_paired_interval(self):
        rng = np.random.default_rng(5)
        a = rng.normal(size=(6, 40))
        b = a + 2
        got = scene_summary(b - a, self.indices)
        np.testing.assert_allclose(got["interval_97_5"], [2, 2], atol=1e-14)

    def test_full_synthetic_analysis_serializes(self):
        import json
        from analyze_insert import analyze
        effects = np.zeros((6, 40, 4, 3, 5, 3))
        flags = np.zeros((6, 40, 4, 3, 5, 5), dtype=np.int64)
        flags[..., 4] = 1
        candidates = {("red", 2, f): {"effects": np.zeros((40, 3)), "flags": np.zeros((40, 5), dtype=np.int64)} for f in (719, 3364)}
        result, _ = analyze(effects, effects.copy(), flags, np.zeros((6, 40, 3, 3)),
                            np.zeros((6, 40, 3)), np.zeros((6, 40, 5), dtype=np.int64),
                            candidates, {"roles": roles()}, self.indices)
        self.assertEqual(result["primary_C_minus_A_W"]["point"], 0)
        self.assertEqual(result["weighted_role_prediction_counts"]["C"]["baseline_can_transition"], 2880)
        json.loads(json.dumps(result, allow_nan=False))

    def test_index_reproducibility(self):
        self.assertEqual(indices_sha(self.indices), indices_sha(bootstrap_indices()))
        self.assertEqual(self.indices.shape, (10000, 6, 40))
        self.assertTrue(np.all((self.indices >= 0) & (self.indices < 40)))

    def test_wrong_or_duplicate_role(self):
        self.assertEqual(len(validate_roles(roles())), 360)
        bad = roles()
        bad[-1] = bad[0]
        with self.assertRaises(ValueError):
            validate_roles(bad)
        with self.assertRaises(ValueError):
            validate_roles(roles()[:-1])

    def inventory(self):
        gids = [f"g{i}" for i in range(240)]
        hashes = {g: str(i) for i, g in enumerate(gids)}
        completion = {"status": "complete", "groups": 240, "binding": {"panel": "formal"},
                      "progress": [{"group_id": g, "sha256": h} for g, h in hashes.items()]}
        qa = {"status": "engineering_passed", "panel": "formal", "groups": 240,
              "stored_conditions": 4640, "extra_unhook_conditions": 6,
              "question_readouts_including_unhook": 13938, "group_sha256": hashes}
        return gids, completion, qa

    def test_formal_inventory_and_wrong_stage(self):
        gids, completion, qa = self.inventory()
        self.assertEqual(len(verify_inventory(gids, gids, completion, qa)), 240)
        completion["binding"]["panel"] = "pilot"
        with self.assertRaises(ValueError):
            verify_inventory(gids, gids, completion, qa)

    def test_missing_group_and_wrong_sha(self):
        gids, completion, qa = self.inventory()
        with self.assertRaises(ValueError):
            verify_inventory(gids, gids[:-1], completion, qa)
        qa["group_sha256"] = dict(qa["group_sha256"])
        qa["group_sha256"][gids[0]] = "wrong"
        with self.assertRaises(ValueError):
            verify_inventory(gids, gids, completion, qa)


if __name__ == "__main__":
    unittest.main()
