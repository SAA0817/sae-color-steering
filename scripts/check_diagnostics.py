"""Verify post-hoc P4 recognition and position-pair diagnostics from cached codes."""
import argparse
from itertools import product
from math import isclose

import numpy as np

try:
    from scripts.check_tables import DATA, ROOT, RULES, TABLES, read, rows
except ModuleNotFoundError:
    from check_tables import DATA, ROOT, RULES, TABLES, read, rows

HERE = ROOT / "replay/p4_diagnostics"
PANELS = ("V1", "V2", "V3", "V4")


def close(value, expected, tol=1e-10):
    if not isclose(value, float(expected), abs_tol=tol, rel_tol=0):
        raise ValueError(f"Diagnostic mismatch: {value} vs {expected}")


def verify(quiet=False):
    colors = read(TABLES / "results.json")["colors"]
    roles = {(r["seed"], r["color"], r["method"], r["panel"]): r["feature"]
             for r in read(DATA / "roles.json")["roles"]}
    groups = read(HERE / "objects.json")
    cross = rows(HERE / "cross_panel.csv")
    assert len(cross) == 2880 and len(roles) == 720
    remaining = set(product(roles, PANELS))
    cases = {(4, "yellow"), (5, "orange")}
    pairs = []
    for panel, seed in product(PANELS, range(1, 7)):
        with np.load(DATA / "validation" / panel / f"seed{seed}.npz", allow_pickle=False) as pack:
            codes, labels, gids = pack["codes"], pack["colors"], pack["groups"]
        assert codes.shape == (480, 4096) and np.isfinite(codes).all() and (codes >= 0).all()
        for r in cross:
            if r["evaluation_panel"] != panel or int(r["seed"]) != seed:
                continue
            key = (seed, r["color"], r["method"], r["source_panel"])
            remaining.remove((key, panel))
            assert roles[key] == int(r["feature"])
            assert r["same_panel"] == str(panel == r["source_panel"])
            col = codes[:, roles[key]]
            pos = col[labels == r["color"]]
            neg = col[labels != r["color"]]
            diff = pos[:, None] - neg[None, :]
            close(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size, r["auc"])
            for side, a in (("positive", pos), ("negative", neg)):
                # Original averages of cached codes use float32.
                close(float(a.mean()), r[side + "_mean"], 2e-6)
                close((a == 0).mean(), r[side + "_zero_fraction"])

        for s, target in cases:
            if seed != s:
                continue
            features = {roles[seed, target, m, p] for m, p in product("ACD", PANELS)}
            for i, group in enumerate(groups[panel]):
                first = 12 * i
                objects = group["base"]
                assert np.all(gids[first:first+12] == group["group"])
                assert objects == group["position_swap"][::-1]
                assert labels[first:first+4].tolist() == [v["color"] for v in objects + objects[::-1]]
                for side, obj in enumerate(objects):
                    if obj["color"] != target:
                        continue
                    left, right = ((0, 3), (2, 1))[side]
                    for f in features:
                        pairs.append((s, target, f, panel, obj["shape"],
                                      float(codes[first+left, f]), float(codes[first+right, f])))
    assert not remaining

    strata = rows(HERE / "heldout_40_strata.csv")
    with np.load(DATA / "new_heldout.npz", allow_pickle=False) as pack:
        auc = pack["auc"]
    expected = set(product((4, 5, 6), colors, RULES))
    for r in strata:
        seed, color, method = int(r["seed"]), r["color"], r["method"]
        expected.remove((seed, color, method))
        a = auc[:, :, 1, seed-4, colors.index(color), RULES.index(method)]
        assert a.size == int(r["n"]) == 400
        close(a.mean(), r["mean_auc"])
        close((a < .99).mean(), r["below_099"])
    assert not expected

    position = rows(HERE / "position_pairs.csv")
    choices = {item[:3] for item in pairs}
    shapes = ["all", "circle", "square", "triangle", "pentagon", "hexagon", "star"]
    keys = set(product(choices, ("all", *PANELS), shapes))
    assert len(position) == len(keys) == 315
    for r in position:
        id_ = int(r["seed"]), r["target"], int(r["feature"])
        keys.remove((id_, r["panel"], r["shape"]))
        matched = [v[-2:] for v in pairs if v[:3] == id_ and r["panel"] in ("all", v[3])
                   and r["shape"] in ("all", v[4])]
        assert len(matched) == int(r["n"])
        left, right = np.asarray(matched, dtype=float).reshape(-1, 2).T
        for column, values in (("left_mean", left), ("right_mean", right), ("left_minus_right", left-right)):
            if matched:
                close(values.mean(), r[column])
            else:
                assert r[column] == ""
        for col, a, b in (("both_nonzero", True, True), ("both_zero", False, False),
                          ("left_only", True, False), ("right_only", False, True)):
            assert int(r[col]) == int((((left > 0) == a) & ((right > 0) == b)).sum())
    assert not keys
    if not quiet:
        print("PASS P4 diagnostics: 2,880 panel AUROCs, 90 split summaries and 315 position-pair rows",
              flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Suppress the PASS summary line on success.")
    args = parser.parse_args(argv)
    verify(quiet=args.quiet)


if __name__ == "__main__":
    main()
