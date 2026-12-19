import unittest
import numpy as np
from select_panels import resampling_weights, rank_color, matched_nontarget, agreement


class PanelSelectionTests(unittest.TestCase):
    def test_fixed_distinct_streams_and_complementary_halves(self):
        b, h = resampling_weights(0)
        b2, h2 = resampling_weights(0)
        np.testing.assert_array_equal(b, b2)
        np.testing.assert_array_equal(h, h2)
        self.assertTrue(np.all(b.sum(1) == 40))
        self.assertTrue(np.all(h.sum(1) == 20))
        self.assertTrue(np.all(h[::2] + h[1::2] == 1))
        self.assertFalse(np.array_equal(b, resampling_weights(1)[0]))

    def fixture(self):
        groups = [f"g{i:03d}" for i in range(40)]
        scores = np.zeros((40, 2))
        scores[:20] = [1, 2]
        labels = np.arange(40) < 20
        data = {}
        for g in groups:
            data[g + "_frequency_count"] = np.ones(2, dtype=np.int64)
            data[g + "_n_tokens"] = np.asarray(10)
            data[g + "_red_sum"] = np.ones(2)
            data[g + "_red_count"] = np.ones(2, dtype=np.int64)
        return scores, labels, np.arange(40), groups, data

    def test_archived_rule_tie_behavior(self):
        result = rank_color(*self.fixture(), np.ones((1, 40), dtype=np.int64), "red")
        self.assertEqual(result["selected"]["A"], [0])
        self.assertEqual(result["selected"]["C"], [1])
        self.assertEqual(result["statuses"], ["matched"])

    def test_invalid_class_retained(self):
        weights = np.ones((1, 40), dtype=np.int64)
        weights[:, :20] = 0
        result = rank_color(*self.fixture(), weights, "red")
        self.assertEqual(result["statuses"], ["invalid"])
        self.assertEqual(result["selected"]["A"], [None])

    def test_integer_nontarget_distance_and_tie(self):
        counts = np.array([100, 90, 110, 100])
        self.assertEqual(matched_nontarget(0, counts, np.array([False, True, True, False])), 1)
        self.assertIsNone(matched_nontarget(0, counts, np.zeros(4, bool)))

    def test_agreement_pair_denominators(self):
        roles = [{"method": m, "color": c, "seed": s, "panel": p, "feature": s}
                 for m in "ABCDE" for c in ["red", "blue", "green", "yellow", "purple", "orange"]
                 for s in (1, 2, 3) for p in ("V1", "V2", "V3", "V4")]
        self.assertEqual(agreement(roles)["C"]["pairs"], 108)
        self.assertEqual(agreement(roles)["C"]["same_id_pairs"], 108)
        self.assertEqual(agreement(roles, "V4")["C"]["pairs"], 54)


if __name__ == "__main__":
    unittest.main()
