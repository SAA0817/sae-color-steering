import sys
import unittest
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]

from fpsae import e5  # noqa: E402
from fpsae.matching import COLORS  # noqa: E402

VARIANTS = ("base", "a", "b", "c", "d", "e")


def manifest(n_test=40):
    groups, k = [], 0
    for split, n in (("train", 2), ("validation", 2), ("test_iid", n_test // 2), ("test_composition", n_test - n_test // 2)):
        for i in range(n):
            scenes = []
            for v in VARIANTS:
                a, b = COLORS[k % 6], COLORS[(k + 1 + k // 6) % 6]
                if a == b:
                    b = COLORS[(k + 2) % 6]
                scenes.append({"scene_id": f"{split}{i}_{v}", "variant": v,
                               "objects": [{"color": a, "shape": "circle"}, {"color": b, "shape": "star"}]})
                k += 1
            groups.append({"group_id": f"{split}{i}", "split": split, "scenes": scenes})
    return {"groups": groups}


def matching(nontarget=7):
    per_seed = {str(s): {"colors": {c: {"matched": True, "feature": 10 + s, "mu_active": 5.0 + s,
                                        "nontarget": nontarget} for c in COLORS}} for s in (1, 2, 3)}
    per_seed["3"]["colors"]["red"] = {"matched": False}
    summary = {c: {"matched_norm_r": {"remove": 4.0, "insert": 6.0}} for c in COLORS}
    return {"per_seed": per_seed, "summary": summary}


class E5(unittest.TestCase):
    def test_only_test_splits(self):
        scenes = e5.test_scenes(manifest())
        self.assertEqual({g["split"] for g, _ in scenes}, set(e5.TEST_SPLITS))
        self.assertEqual(len(scenes), 240)
        with self.assertRaises(ValueError):
            e5.test_scenes(manifest(38))

    def test_targets(self):
        scenes = e5.test_scenes(manifest())
        by_id = {s["scene_id"]: s for _, s in scenes}
        for color in COLORS:
            t = e5.edit_targets(scenes, color)
            self.assertTrue(all(by_id[i]["objects"][side]["color"] == color for i, side in t["remove"]))
            self.assertTrue(all(by_id[i]["objects"][side]["color"] != color for i, side in t["insert"]))
            self.assertEqual(len(t["insert"]), len(t["remove"]))
            self.assertEqual(len({i for i, _ in t["insert"]}), len(t["insert"]))   # one per image
            self.assertEqual(t, e5.edit_targets(scenes, color))                     # deterministic

    def test_conditions(self):
        m = matching()
        conds = e5.edit_conditions(m, 1, "blue")
        self.assertEqual(len(conds), 12)
        ins = [c for c in conds if c["kind"] == "insert"]
        self.assertTrue(all(c["value"] == 6.0 for c in ins))
        self.assertTrue(all(c["norm"] == 6.0 for c in ins if c["magnitude"] == "matched"))
        self.assertTrue(all(c["norm"] is None for c in conds if c["magnitude"] == "natural"))
        self.assertEqual({c["nontarget"] for c in conds if c["direction"] == "nontarget"}, {7})
        self.assertEqual(e5.edit_conditions(m, 3, "red"), [])
        self.assertEqual(len(e5.edit_conditions(matching(nontarget=None), 1, "blue")), 8)


if __name__ == "__main__":
    unittest.main()
