import copy
import unittest
import numpy as np
from check_insert_record import log_margin, validate_record
from insert_runner import candidate_specs


class InsertRecordTests(unittest.TestCase):
    def fixture(self):
        plan = {"roles": [{"color": "blue", "seed": 1, "feature": 9}],
                "controls": [{"color": "blue", "seed": 1, "nontarget": 8}]}
        objects = [{"color": "red", "shape": "circle"}, {"color": "green", "shape": "square"}]
        group = {"group_id": "pilot_blue_000", "concept": "blue", "edited_side": 0,
                 "scenes": [{"variant": "base", "objects": objects, "image_sha256": "base"},
                            {"variant": "target_recolor", "objects": [{"color": "blue", "shape": "circle"}, objects[1]], "image_sha256": "recolor"}]}
        color_candidates = ["red", "blue", "green", "yellow", "purple", "orange"]
        shape_candidates = ["circle", "square", "triangle", "pentagon", "hexagon", "star"]
        scores = []
        for candidates, target in [(color_candidates, "blue"), (color_candidates, "green"), (shape_candidates, "circle")]:
            lp = dict(zip(candidates, [-1., -2., -3., -4., -5., -6.]))
            scores.append({"candidates": candidates, "token_ids": [[i] for i in range(6)], "log_probs": lp,
                           "prediction": candidates[0], "margin": log_margin(lp, target)})
        positions = [0, 1]
        coverage = np.zeros((2, 256))
        coverage[0, positions] = 1
        coverage[1, [128, 129]] = 1
        specs = [{"name": "baseline", "kind": "baseline"}, {"name": "identity", "kind": "identity"}]
        specs += candidate_specs(plan, "blue")
        specs += [{"name": f"random{i}", "kind": "random"} for i in range(3)]
        specs += [{"name": "target_recolor", "kind": "semantic_reference"}]
        rows = []
        for spec in specs:
            identity = spec["kind"] == "identity"
            norm = np.zeros(256)
            if not identity:
                norm[positions] = 2
            edit = {"positions": positions, "requested_norm": norm.tolist(), "bf16_norm": norm.tolist(),
                    "hook_calls": 6, "hook_calls_by_question": [2, 2, 2],
                    "all_hook_actual_norm_min": 0 if identity else 2,
                    "all_hook_actual_norm_max": 0 if identity else 2,
                    "actual_outside_support_nonzero_max": 0, "all_actual_finite": True}
            rows.append({"condition": spec["name"], **{k: v for k, v in spec.items() if k != "name"},
                         "scores": copy.deepcopy(scores), "effect": [0., 0., 0.], "edit": edit})
        binding = {"panel": "pilot"}
        record = {"binding": binding, "group": group, "conditions": rows, "post_baseline": scores,
                  "coverage": coverage.tolist(), "positions": positions, "grid": [1, 32, 32], "merge": 2,
                  "image_sha256": "base", "target_recolor_sha256": "recolor", "r_insert": 2.}
        return record, plan, group, binding

    def test_valid_record(self):
        self.assertTrue(validate_record(*self.fixture()))

    def test_missing_condition(self):
        record, *rest = self.fixture()
        record["conditions"].pop()
        with self.assertRaises(ValueError):
            validate_record(record, *rest)

    def test_wrong_candidate_metadata(self):
        record, *rest = self.fixture()
        next(r for r in record["conditions"] if r["condition"].startswith("main"))["feature"] = 10
        with self.assertRaises(ValueError):
            validate_record(record, *rest)

    def test_wrong_margin(self):
        record, *rest = self.fixture()
        record["conditions"][2]["scores"][0]["margin"] += .1
        with self.assertRaises(ValueError):
            validate_record(record, *rest)

    def test_wrong_support(self):
        record, *rest = self.fixture()
        record["positions"] = [0]
        with self.assertRaises(ValueError):
            validate_record(record, *rest)

    def test_actual_write_outside_support(self):
        record, *rest = self.fixture()
        record["conditions"][2]["edit"]["actual_outside_support_nonzero_max"] = 1
        with self.assertRaises(ValueError):
            validate_record(record, *rest)

    def test_required_unhook_missing(self):
        record, *rest = self.fixture()
        record["post_baseline"] = None
        with self.assertRaises(ValueError):
            validate_record(record, *rest)

    def test_question_hook_counts(self):
        record, *rest = self.fixture()
        record["conditions"][2]["edit"]["hook_calls_by_question"] = [3, 3, 0]
        with self.assertRaises(ValueError):
            validate_record(record, *rest)


if __name__ == "__main__":
    unittest.main()
