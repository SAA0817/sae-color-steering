"""Verify post-hoc P4 recognition and position-pair diagnostics from cached codes."""
import argparse
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np

try:
    from scripts.check_tables import ROOT, RULES, read, require, rows
except ModuleNotFoundError:
    from check_tables import ROOT, RULES, read, require, rows

PANELS = ("V1", "V2", "V3", "V4")


def close(value, expected, tol=1e-10):
    if not isclose(value, float(expected), abs_tol=tol, rel_tol=0):
        raise ValueError(f"Diagnostic mismatch: {value} vs {expected}")


def verify(quiet=False, root=ROOT):
    root = Path(root)
    data_dir = root / "SAE-Final/04_Replay"
    tables_dir = root / "SAE-Final/03_Results/P4"
    here = root / "replay/p4_diagnostics"
    require((data_dir / "roles.json").is_file() and (here / "cross_panel.csv").is_file(),
            f"Full snapshot diagnostics not found under {root}. "
            f"Run `python -B scripts/fetch_archive.py` and pass `--root <snapshot_dir>`.")

    colors = read(tables_dir / "results.json")["colors"]
    roles = {(r["seed"], r["color"], r["method"], r["panel"]): r["feature"]
             for r in read(data_dir / "roles.json")["roles"]}
    groups = read(here / "objects.json")
    cross = rows(here / "cross_panel.csv")
    require(len(cross) == 2880 and len(roles) == 720,
            f"Unexpected diagnostic counts: cross={len(cross)}, roles={len(roles)}")
    remaining = set(product(roles, PANELS))
    cases = {(4, "yellow"), (5, "orange")}
    pairs = []
    for panel, seed in product(PANELS, range(1, 7)):
        npz_path = data_dir / "validation" / panel / f"seed{seed}.npz"
        with np.load(npz_path, allow_pickle=False) as pack:
            codes, labels, gids = pack["codes"], pack["colors"], pack["groups"]
        require(codes.shape == (480, 4096) and np.isfinite(codes).all() and (codes >= 0).all(),
                f"Invalid cached codes in {panel}/seed{seed}.npz")
        for r in cross:
            if r["evaluation_panel"] != panel or int(r["seed"]) != seed:
                continue
            key = (seed, r["color"], r["method"], r["source_panel"])
            remaining.remove((key, panel))
            require(roles[key] == int(r["feature"]), f"Feature mismatch for {key}")
            require(r["same_panel"] == str(panel == r["source_panel"]),
                    f"same_panel mismatch for {key}")
            col = codes[:, roles[key]]
            pos = col[labels == r["color"]]
            neg = col[labels != r["color"]]
            diff = pos[:, None] - neg[None, :]
            close(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size, r["auc"])
            for side, values in (("positive", pos), ("negative", neg)):
                # Original averages of cached codes use float32.
                close(float(values.mean()), r[side + "_mean"], 2e-6)
                close((values == 0).mean(), r[side + "_zero_fraction"])

        for s, target in cases:
            if seed != s:
                continue
            features = {roles[seed, target, m, p] for m, p in product("ACD", PANELS)}
            for i, group in enumerate(groups[panel]):
                first = 12 * i
                objects = group["base"]
                require(bool(np.all(gids[first:first + 12] == group["group"])),
                        f"Group ID misalignment in {panel} index {i}")
                require(objects == group["position_swap"][::-1],
                        f"Position swap mismatch in {panel} index {i}")
                require(labels[first:first + 4].tolist()
                        == [v["color"] for v in objects + objects[::-1]],
                        f"Object color ordering mismatch in {panel} index {i}")
                for side, obj in enumerate(objects):
                    if obj["color"] != target:
                        continue
                    left, right = ((0, 3), (2, 1))[side]
                    for feat in features:
                        pairs.append((s, target, feat, panel, obj["shape"],
                                      float(codes[first + left, feat]),
                                      float(codes[first + right, feat])))
    require(not remaining, f"Unchecked cross-panel entries remaining: {len(remaining)}")

    strata = rows(here / "heldout_40_strata.csv")
    with np.load(data_dir / "new_heldout.npz", allow_pickle=False) as pack:
        auc = pack["auc"]
    expected = set(product((4, 5, 6), colors, RULES))
    for r in strata:
        seed, color, method = int(r["seed"]), r["color"], r["method"]
        expected.remove((seed, color, method))
        a = auc[:, :, 1, seed - 4, colors.index(color), RULES.index(method)]
        require(a.size == int(r["n"]) == 400, f"Stratum size mismatch for {(seed, color, method)}")
        close(a.mean(), r["mean_auc"])
        close((a < 0.99).mean(), r["below_099"])
    require(not expected, f"Missing heldout strata: {len(expected)}")

    position = rows(here / "position_pairs.csv")
    choices = {item[:3] for item in pairs}
    shapes = ["all", "circle", "square", "triangle", "pentagon", "hexagon", "star"]
    keys = set(product(choices, ("all", *PANELS), shapes))
    require(len(position) == len(keys) == 315,
            f"Unexpected position-pair row count: {len(position)}")
    for r in position:
        id_ = (int(r["seed"]), r["target"], int(r["feature"]))
        keys.remove((id_, r["panel"], r["shape"]))
        matched = [v[-2:] for v in pairs if v[:3] == id_ and r["panel"] in ("all", v[3])
                   and r["shape"] in ("all", v[4])]
        require(len(matched) == int(r["n"]), f"Position pair count mismatch for {id_}")
        left, right = np.asarray(matched, dtype=float).reshape(-1, 2).T
        for column, values in (("left_mean", left), ("right_mean", right),
                               ("left_minus_right", left - right)):
            if matched:
                close(values.mean(), r[column])
            else:
                require(r[column] == "", f"Expected empty cell for {column}")
        for col, a, b in (("both_nonzero", True, True), ("both_zero", False, False),
                          ("left_only", True, False), ("right_only", False, True)):
            require(int(r[col]) == int((((left > 0) == a) & ((right > 0) == b)).sum()),
                    f"Position count mismatch for {col}")
    require(not keys, f"Unchecked position-pair keys remaining: {len(keys)}")
    if not quiet:
        print(
            "PASS P4 diagnostics: 2,880 panel AUROCs, 90 split summaries and "
            "315 position-pair rows",
            flush=True,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="Repository or verified archive snapshot root.")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Suppress the PASS summary line on success.")
    args = parser.parse_args(argv)
    verify(quiet=args.quiet, root=args.root)


if __name__ == "__main__":
    main()
