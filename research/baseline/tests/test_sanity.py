import sys
import unittest
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]

from fpsae import sanity as S  # noqa: E402
from fpsae.matching import COLORS  # noqa: E402


class Sanity(unittest.TestCase):
    def test_raw_directions_point_to_color(self):
        rng = np.random.default_rng(0)
        basis = {c: rng.standard_normal(8) for c in COLORS}
        objs = [(c, basis[c] + 0.01 * rng.standard_normal(8)) for c in COLORS for _ in range(5)]
        dirs = S.raw_color_directions(objs)
        for c in COLORS:
            self.assertAlmostEqual(np.linalg.norm(dirs[c]), 1.0)
            others = np.mean([basis[o] for o in COLORS if o != c], axis=0)
            expected = (basis[c] - others) / np.linalg.norm(basis[c] - others)
            self.assertGreater(dirs[c] @ expected, 0.99)

    def test_raw_directions_need_every_color(self):
        with self.assertRaises(ValueError):
            S.raw_color_directions([("red", np.ones(3)), ("blue", np.zeros(3))])

    def test_object_vectors(self):
        tokens = np.array([[1.0, 0], [3.0, 2]])
        cov = np.array([[1.0, 0.0], [0.0, 1.0]])
        got = S.object_vectors(tokens, cov, [{"color": "red"}, {"color": "blue"}])
        self.assertEqual([c for c, _ in got], ["red", "blue"])
        np.testing.assert_allclose(got[1][1], [3.0, 2.0])

    def test_absent_color_deterministic_and_absent(self):
        objs = [{"color": "red"}, {"color": "blue"}]
        picks = {S.absent_color(objs, i) for i in range(50)}
        self.assertTrue(picks.isdisjoint({"red", "blue"}))
        self.assertGreater(len(picks), 1)
        self.assertEqual(S.absent_color(objs, 7), S.absent_color(objs, 7))

    def test_summarize(self):
        rows = [{"identity_max_abs_diff": d, "recon_delta": -0.5,
                 "positive": {"x1": {"target": t, "other_location": 0.1},
                              "x4": {"target": 4 * t, "other_location": 0.2}}}
                for d, t in ((0.01, 1.0), (0.02, -0.2))]
        s = S.summarize(rows)
        self.assertEqual(s["identity_max_abs_margin_diff"], 0.02)
        self.assertEqual(s["positive_x1"]["frac_target_gt_other"], 0.5)
        self.assertAlmostEqual(s["positive_x4"]["target_tokens"]["mean"], 1.6)


if __name__ == "__main__":
    unittest.main()
