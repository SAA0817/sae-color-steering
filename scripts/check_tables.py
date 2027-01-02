"""Cross-check the P4 tables and post-hoc three-dictionary subsets on the saved scores."""
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "SAE-Final/04_Replay"
TABLES = ROOT / "SAE-Final/03_Results/P4"
RULES = "ABCDE"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(Path(path).read_bytes())


def check(actual, expected, name):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, err_msg=name)


def margin(record, color):
    # Target log probability minus the log-sum-exp over the five alternatives.
    scores = record["scores"][0]["log_probs"]
    others = np.array([v for k, v in scores.items() if k != color])
    require(len(others) == 5 and np.isfinite(others).all(), f"Invalid score vector for {color}")
    return scores[color] - np.logaddexp.reduce(others)


def materialize(colors, data_dir=DATA):
    """Return scene effects with axes [color, scene, seed, rule, panel]."""
    data_dir = Path(data_dir)
    plan = read(data_dir / "formal_plan.json")
    require(plan == read(data_dir / "roles.json"), "formal_plan.json differs from roles.json")
    ids = {(v["color"], v["seed"], v["method"], v["panel"]): v["feature"]
           for v in plan["roles"]}
    require(len(ids) == 720, f"Expected 720 roles, got {len(ids)}")
    values = np.empty((6, 20, 6, 5, 4))
    for i, color in enumerate(colors):
        for j in range(20):
            raw = read(data_dir / "formal" / f"p4_formal_{color}_{j:03}.json")
            base = next(v for v in raw["conditions"] if v["condition"] == "baseline")
            m0 = margin(base, color)
            delta = {(v["seed"], v["feature"]): margin(v, color) - m0
                     for v in raw["conditions"] if v["kind"] == "main"}
            for s, m, p in np.ndindex(6, 5, 4):
                feature = ids[color, s + 1, RULES[m], f"V{p + 1}"]
                values[i, j, s, m, p] = delta[s + 1, feature]
    return values


def verify(selection, recognition, root=ROOT):
    root = Path(root)
    data_dir = root / "SAE-Final/04_Replay"
    tables_dir = root / "SAE-Final/03_Results/P4"
    results = read(tables_dir / "results.json")
    require(results["methods"] == list(RULES), "Unexpected rule ordering in results.json")
    x = materialize(results["colors"], data_dir=data_dir)
    # Average over pairs after taking absolute differences on each individual image.
    w = np.mean([np.abs(x[..., i] - x[..., j]) for i, j in combinations(range(4), 2)], axis=0)
    pairs = {(i, j): np.abs(x[:, :, i] - x[:, :, j]).mean(axis=(0, 1, 3))
             for i, j in combinations(range(6), 2)}

    def cohort(seeds):
        return (w[:, :, list(seeds)].mean(axis=(0, 1, 2)),
                np.mean([pairs[pair] for pair in combinations(seeds, 2)], axis=0))

    for label, saved in results["cohorts"].items():
        seeds = [s - 1 for s in saved["seeds"]]
        within, between = cohort(seeds)
        check(within, saved["panel_gap"]["point"], f"W {label}")
        check(between, saved["SAE_gap"]["point"], f"B {label}")
        check(x[:, :, seeds].mean(axis=(0, 1, 2, 4)), saved["mean_target_effect"]["point"], label)

    subset_rows = rows(root / "replay/p4_subsets/subsets.csv")
    require(len(subset_rows) == 20, f"Expected 20 subset rows, got {len(subset_rows)}")
    seen = set()
    for row in subset_rows:
        seeds = tuple(int(n) - 1 for n in row["seeds"].split(","))
        seen.add(seeds)
        within, between = cohort(seeds)
        for name, arr in (("W", within), ("B", between)):
            check([arr[0], arr[2], arr[2] - arr[0]],
                  [float(row[field]) for field in (name + "_A", name + "_C", "C_minus_A_" + name)],
                  row["seeds"] + " " + name)
    require(seen == set(combinations(range(6), 3)), "Subset seed combinations mismatch")

    rules = rows(tables_dir / "five_rules.csv")
    require([r["rule"] for r in rules] == list(RULES), "Unexpected rule rows in five_rules.csv")
    within, between = cohort((3, 4, 5))
    for i, row in enumerate(rules):
        rule = row["rule"]
        agreed = selection["agreement_by_cohort"]["new"][rule]
        require(agreed["valid"] == agreed["pairs"] == int(row["panel_pair_denominator"]) == 108,
                f"Agreement denominator mismatch for rule {rule}")
        require(agreed["same"] == int(row["same_id_pairs"]),
                f"Same-ID count mismatch for rule {rule}")
        cross = recognition["other_panel_AUROC"]["new"][rule]
        require(cross["n"] == 216, f"Cross-panel AUROC denominator mismatch for rule {rule}")
        check([within[i], between[i], x[:, :, 3:, i].mean(), cross["mean"]],
              [float(row[k]) for k in ("W", "B", "mean_target_margin_change",
                                       "other_3_panels_auroc_posthoc")],
              "Rule " + rule)

    # Use one paired draw per color, shared by all six dictionaries and all rules.
    indices = np.random.default_rng(2026121804).integers(20, size=(10000, 6, 20), dtype=np.int64)
    require(hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
            == results["bootstrap_indices_sha256"], "Bootstrap indices SHA-256 mismatch")
    seed_rows = rows(tables_dir / "six_seeds.csv")
    require([int(r["sae_seed"]) for r in seed_rows] == list(range(1, 7)),
            "Unexpected seed rows in six_seeds.csv")
    for k, row in enumerate(seed_rows):
        require(int(row["scene_groups"]) == 120 and int(row["color_count"]) == 6,
                f"Unexpected group/color counts for seed {k + 1}")
        gap = w[:, :, k, 2] - w[:, :, k, 0]
        draws = gap[np.arange(6)[None, :, None], indices].mean(axis=(1, 2))
        interval = np.percentile(draws, [1.25, 98.75])
        check([gap.mean(), *interval],
              [float(row[key]) for key in ("W_C_minus_W_A", "paired_scene_ci97_5_lower",
                                           "paired_scene_ci97_5_upper")],
              f"Seed {k + 1}")
    print("PASS P4 tables: five rules, six paired seed intervals and 20 overlapping subsets",
          flush=True)
