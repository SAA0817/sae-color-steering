import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fpsae.acceptance import reload_close, verdict  # noqa: E402


def row(fvu=0.037, l0=31.97, dead=0.03, scale=1.5, reported=None):
    val = {"fvu": fvu, "mse_per_token": 90.0, "cosine": 0.97, "l0": l0, "dead_fraction": dead}
    return {"val": val, "val_reported": dict(reported or val), "train_reported": dict(val),
            "k": 32, "scale": scale, "params_finite": True}


class Acceptance(unittest.TestCase):
    def test_all_pass(self):
        v = verdict({"a": row(), "b": row(fvu=0.0371), "c": row(fvu=0.0375)})
        self.assertTrue(all(r["pass"] for r in v.values()))

    def test_each_check_can_fail(self):
        v = verdict({"a": row(), "b": row(), "c": row(fvu=0.06)})
        self.assertFalse(v["c"]["fvu_within_20pct_of_median"])
        self.assertFalse(verdict({"a": row(l0=31.5)})["a"]["l0_equals_k"])
        self.assertFalse(verdict({"a": row(dead=0.11)})["a"]["dead_fraction_below_10pct"])
        self.assertFalse(verdict({"a": row(), "b": row(scale=1.6)})["a"]["scale_identical_across_seeds"])
        bad = row(); bad["params_finite"] = False
        self.assertFalse(verdict({"a": bad})["a"]["pass"])

    def test_reported_metrics(self):
        r = row(); r["val_reported"]["cosine"] = float("nan")
        v = verdict({"a": r})["a"]
        self.assertFalse(v["reported_metrics_finite"]); self.assertFalse(v["pass"])
        r = row(); r["train_reported"] = None
        self.assertFalse(verdict({"a": r})["a"]["pass"])
        r = row(reported={"fvu": 0.04, "mse_per_token": 90.0, "cosine": 0.97, "l0": 31.97, "dead_fraction": 0.03})
        self.assertFalse(verdict({"a": r})["a"]["reload_matches"])

    def test_malformed_and_error_rows_fail_without_raising(self):
        r = row(); r["val"]["fvu"] = None
        v = verdict({"a": r, "b": {"error": "OSError: missing"}, "c": row()})
        self.assertFalse(v["a"]["pass"]); self.assertFalse(v["b"]["pass"]); self.assertTrue(v["c"]["pass"])

    def test_bad_k_scale_params_fail_with_reason(self):
        for key, value in (("k", None), ("k", "32"), ("scale", None), ("scale", float("inf")),
                           ("params_finite", None)):
            r = row(); r[key] = value
            v = verdict({"a": r, "b": row()})
            self.assertFalse(v["a"]["pass"]); self.assertIn(key, v["a"]["error"]); self.assertTrue(v["b"]["pass"])
        r = row(); del r["k"]
        self.assertFalse(verdict({"a": r})["a"]["pass"])
        self.assertFalse(verdict({"a": None})["a"]["pass"])

    def test_reload_close_handles_zero(self):
        self.assertTrue(reload_close(0.0, 0.0))
        self.assertTrue(reload_close(5e-7, 0.0))
        self.assertFalse(reload_close(1e-4, 0.0))


if __name__ == "__main__":
    unittest.main()
