"""Check the revised paper against saved measurements. Use Python 3.10+ and NumPy.

Supports two explicit modes (no silent downgrade):
  --summary-only  (default) 0-download check on the worked orange-circle example,
                  red-feature pair, and lightweight published summaries in `results/`.
  --full          Full 120-scene P4, V1/V2 seed5 ranking, and P1 18,000-selection check
                  against a verified snapshot root containing `SAE-Final/` and `replay/`.
"""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean, median, quantiles

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def describe(values):
    q1, q2, q3 = quantiles(values, n=4, method="inclusive")
    return [min(values), q1, q2, q3, max(values)]


def summarize_condition(cond, target, original, scene_id):
    scores = cond["scores"]
    lp = scores[0]["log_probs"]
    require(len(lp) == 6 and len(scores) == 3, f"Expected 6 colors and 3 questions in {scene_id}")
    for score in scores:
        probs = score["log_probs"]
        require(probs[score["prediction"]] == max(probs.values()),
                f"Prediction does not match argmax in {scene_id}")
    probs = {k: math.exp(v) for k, v in lp.items()}
    total = sum(probs.values())
    share = probs[target] / total
    others = sum(v for k, v in probs.items() if k not in (original, target)) / total
    require(math.isclose(probs[original] / total + share + others, 1.0, abs_tol=1e-12),
            f"Six-color shares do not sum to 1 in {scene_id}")
    margin = math.log(probs[target] / sum(v for k, v in probs.items() if k != target))
    require(abs(margin - scores[0]["margin"]) < 1e-7, f"Stored margin mismatch in {scene_id}")
    return {
        "scene": scene_id,
        "target": target,
        "original": original,
        "share": share,
        "target_probability": probs[target],
        "six_color_probability": total,
        "original_color_share": probs[original] / total,
        "other_four_share": others,
        "margin": margin,
        "old_over_target": probs[original] / probs[target],
        "lead_over_best_other": lp[target] - max(v for k, v in lp.items() if k != target),
        "answers": [s["prediction"] for s in scores],
    }


def check_worked_example_record(record_path):
    rec = read(record_path)
    group = rec["group"]
    target = group["concept"]
    objs = group["scenes"][0]["objects"]
    side = group["edited_side"]
    original_color = objs[side]["color"]
    require(group["group_id"] == "p4_formal_yellow_009", "Unexpected worked-example group ID")
    require(original_color == "orange" and target == "yellow", "Unexpected worked-example colors")

    def unique(kind):
        matches = [c for c in rec["conditions"] if c["kind"] == kind]
        require(len(matches) == 1, f"Expected unique {kind} condition")
        return summarize_condition(matches[0], target, original_color, group["group_id"])

    before = unique("baseline")
    pixel = unique("semantic_reference")
    require(before["answers"][0] == "orange" and pixel["answers"][0] == "yellow",
            "Worked-example baseline/recolor answer mismatch")
    require(before["answers"][1:] == pixel["answers"][1:] == [
        objs[1 - side]["color"], objs[side]["shape"]
    ], "Worked-example off-target answer mismatch")
    pixel["effect"] = pixel["margin"] - before["margin"]

    by_key = {}
    for cond in rec["conditions"]:
        if cond["kind"] != "main":
            continue
        key = (cond["seed"], cond["feature"])
        row = summarize_condition(cond, target, original_color, group["group_id"])
        row["effect"] = row["margin"] - before["margin"]
        require(abs(row["effect"] - cond["effect"][0]) < 1e-7, "Worked-example effect mismatch")
        require(
            row["answers"] == before["answers"],
            "Worked-example edit unexpectedly flipped answer",
        )
        by_key[key] = row

    first = by_key[(5, 1613)]
    second = by_key[(5, 752)]
    for row, displayed in [
        (before, [99.23, 0.67, 0.10]),
        (first, [97.33, 2.59, 0.08]),
        (second, [98.49, 1.40, 0.10]),
    ]:
        shares = [row[k] for k in ("original_color_share", "share", "other_four_share")]
        require([round(100 * v, 2) for v in shares] == displayed,
                f"Displayed shares mismatch: {shares} vs {displayed}")
        require(row["answers"][0] == "orange", "Worked-example winner should remain orange")

    require(
        round(100 * (first["share"] - before["share"]), 3) == 1.925,
        "Yellow share gain mismatch",
    )
    require(round(first["target_probability"], 5) == 0.00431, "Yellow probability mismatch")
    require(
        round(first["six_color_probability"], 5) == 0.16620,
        "Six-color total probability mismatch",
    )
    require(round(100 * pixel["share"], 2) == 99.91, "Recolored yellow share mismatch")
    require(round(first["effect"], 2) == 1.38 and round(second["effect"], 2) == 0.75,
            "Worked-example log-odds gains mismatch")
    require(round(first["effect"] - second["effect"], 2) == 0.63, "Worked-example gap mismatch")
    require(round(pixel["effect"], 2) == 12.03, "Recolor log-odds gain mismatch")
    return {
        "baseline": before,
        "first_selection": first,
        "second_selection": second,
        "recolor": pixel,
    }


def check_red_responses(repo_root):
    match = read(repo_root / "research/baseline/frozen/matching.json")["per_seed"]
    pair = match["2"]["colors"]["red"]
    ids = [pair["feature"], pair["runner_up"]]
    require(ids == [719, 2380] and pair["auroc"] == pair["runner_up_auroc"] == 1,
            "Seed-2 red feature tie mismatch")
    red_rows = read_csv(repo_root / "docs/report/red_responses.csv")
    groups = {(int(r["feature"]), r["group"]): r for r in red_rows}
    require(len(groups) == 4, "Expected 4 aggregate rows in red_responses.csv")
    comparison = []
    for idx, feature in enumerate(ids):
        red, other = groups[feature, "red"], groups[feature, "other"]
        require(
            (int(red["count"]), int(other["count"])) == (50, 430),
            "Unexpected red object counts",
        )
        require(float(red["minimum"]) > float(other["maximum"]), "Red/other separation failed")
        contrast = float(red["sum"]) / 50 - float(other["sum"]) / 430
        require(round(contrast, 2) == [4.74, 2.06][idx], f"Red contrast mismatch for {feature}")
        comparison.append({"feature": feature, "contrast": contrast})
    return comparison


def check_summary_only(repo_root=ROOT):
    repo_root = Path(repo_root)
    worked = check_worked_example_record(repo_root / "results/p4_formal_yellow_009.json")
    red_example = check_red_responses(repo_root)

    rules = read_csv(repo_root / "results/p4_five_rules.csv")
    require([r["rule"] for r in rules] == list("ABCDE"), "Unexpected five_rules.csv order")
    by_rule = {r["rule"]: r for r in rules}
    require(round(float(by_rule["A"]["W"]), 3) == 0.169
            and round(float(by_rule["C"]["W"]), 3) == 0.017,
            "New-cohort W mismatch in p4_five_rules.csv")
    require(round(float(by_rule["A"]["B"]), 3) == 0.433
            and round(float(by_rule["C"]["B"]), 3) == 0.263,
            "New-cohort B mismatch in p4_five_rules.csv")
    require(round(float(by_rule["A"]["other_3_panels_auroc_posthoc"]), 4) == 0.9986
            and round(float(by_rule["C"]["other_3_panels_auroc_posthoc"]), 4) == 0.9849,
            "Cross-panel AUROC mismatch in p4_five_rules.csv")

    seeds = read_csv(repo_root / "results/p4_six_seeds.csv")
    require([int(r["sae_seed"]) for r in seeds] == list(range(1, 7)),
            "Unexpected seed IDs in p4_six_seeds.csv")
    subsets = read_csv(repo_root / "results/p4_subsets.csv")
    require(len(subsets) == 20, "Expected 20 three-seed subsets in p4_subsets.csv")

    p1 = read(repo_root / "results/p1_reselection_verified.json")["overall"]
    require(round(p1["A"]["estimate"], 3) == 0.101 and round(p1["D"]["estimate"], 3) == 0.485,
            "P1 reselection summary mismatch")
    p2 = read(repo_root / "results/p2_equal_results.json")["overall"]
    require(round(p2["equal_G2"]["estimate"], 5) == -0.00709,
            "P2 equal-count summary mismatch")

    return {
        "mode": "summary-only",
        "worked_example": worked,
        "red_example": red_example,
        "five_rules": len(rules),
        "six_seeds": len(seeds),
        "subsets": len(subsets),
        "p1_reselection": {"A": p1["A"]["estimate"], "D": p1["D"]["estimate"]},
        "p2_equal_G2": p2["equal_G2"]["estimate"],
    }


def compute_full_p4(p4_root):
    p4_root = Path(p4_root)
    lock_path = p4_root / "formal_lock.json"
    require(lock_path.is_file(),
            f"Full snapshot not found at {p4_root}. "
            f"Run `python -B scripts/fetch_archive.py` or pass `--root <snapshot_dir>`.")
    hashes = read(lock_path)["record_sha256"]
    rows = []
    changes = [0, 0, 0]
    pix_changes = 0
    inputs, pixels = [], []
    selection = read(p4_root / "roles.json")["roles"]
    lookup = {}
    for role in selection:
        lookup.setdefault((role["color"], role["seed"]), set()).add(role["feature"])

    for path in sorted((p4_root / "formal").glob("*.json")):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.stem],
                f"Formal record hash mismatch: {path.name}")
        rec = read(path)
        group = rec["group"]
        target = group["concept"]
        objs = group["scenes"][0]["objects"]
        side = group["edited_side"]
        original = objs[side]["color"]
        require(path.stem == group["group_id"] and original != target,
                f"Group metadata mismatch in {path.name}")

        def unique(kind):
            matches = [c for c in rec["conditions"] if c["kind"] == kind]
            require(len(matches) == 1, f"Expected unique {kind} in {path.name}")
            return summarize_condition(matches[0], target, original, path.stem)

        before = unique("baseline")
        after = unique("semantic_reference")
        require(before["answers"][0] == original and after["answers"][0] == target,
                f"Baseline/recolor answer mismatch in {path.name}")
        require(before["answers"][1:] == after["answers"][1:] == [
            objs[1 - side]["color"], objs[side]["shape"]
        ], f"Off-target answer mismatch in {path.name}")
        after["effect"] = after["margin"] - before["margin"]
        pix_changes += int(after["answers"][0] != before["answers"][0])
        inputs.append(before)
        pixels.append(after)
        seen = set()
        for cond in rec["conditions"]:
            if cond["kind"] != "main":
                continue
            key = (cond["seed"], cond["feature"])
            require(key not in seen, f"Duplicate main condition {key} in {path.name}")
            seen.add(key)
            row = summarize_condition(cond, target, original, path.stem)
            row["effect"] = row["margin"] - before["margin"]
            row["higher"] = row["share"] > before["share"]
            row["seed"], row["feature"] = key
            require(abs(row["effect"] - cond["effect"][0]) < 1e-7,
                    f"Stored effect mismatch in {path.name}")
            for j, (a, b) in enumerate(zip(row["answers"], before["answers"], strict=True)):
                changes[j] += int(a != b)
            require(row["answers"] == before["answers"], f"Unexpected answer flip in {path.name}")
            rows.append(row)
        require(seen == {(s, f) for s in range(1, 7) for f in lookup[target, s]},
                f"Main condition inventory mismatch in {path.name}")

    require(len(inputs) == len(pixels) == len(hashes) == 120, "Expected 120 P4 scenes")
    require(Counter(x["target"] for x in inputs) == {k: 20 for k in {x["target"] for x in inputs}},
            "Expected 20 scenes per color")
    require(len(selection) == 720 and sum(map(len, lookup.values())) == 86,
            "Expected 720 roles and 86 distinct candidates")
    unique_edits = {(x["scene"], x["seed"], x["feature"]) for x in rows}
    require(len(rows) == 1720 and len(unique_edits) == 1720,
            "Expected 1,720 unique main edits")
    require(sum(r["higher"] for r in rows) == 1703, "Expected 1,703 positive edits")
    require(all(r["effect"] != 0 for r in rows), "Unexpected zero effect")

    example = max(rows, key=lambda x: x["share"])
    require(example == max(rows, key=lambda x: x["lead_over_best_other"]),
            "Top share example differs from top lead example")
    require((example["scene"], example["seed"], example["feature"])
            == ("p4_formal_yellow_009", 5, 1613),
            "Worked example identity mismatch")
    original_row = next(q for q in inputs if q["scene"] == example["scene"])
    pixel_row = next(q for q in pixels if q["scene"] == example["scene"])
    require(original_row["original"] == "orange" and original_row["target"] == "yellow",
            "Worked example color mismatch")
    for row, displayed in [(original_row, [99.23, 0.67, 0.10]), (example, [97.33, 2.59, 0.08])]:
        shares = [row[k] for k in ("original_color_share", "share", "other_four_share")]
        require(
            [round(100 * v, 2) for v in shares] == displayed,
            "Figure 1 displayed shares mismatch",
        )
        require(math.isclose(sum(displayed), 100.0, abs_tol=1e-12), "Displayed shares sum mismatch")
        require(row["answers"][0] == "orange", "Figure 1 answer mismatch")
    require(
        round(100 * (example["share"] - original_row["share"]), 3) == 1.925,
        "Share delta mismatch",
    )
    require(round(example["target_probability"], 5) == 0.00431, "Target prob mismatch")
    require(round(example["six_color_probability"], 5) == 0.16620, "Six-color prob mismatch")
    require(round(100 * pixel_row["share"], 2) == 99.91, "Recolor share mismatch")
    require(round(example["effect"], 2) == 1.38 and round(pixel_row["effect"], 2) == 12.03,
            "Example/recolor gain mismatch")
    require(round(min(q["share"] for q in pixels) * 100, 2) == 97.60, "Min recolor share mismatch")

    roles = {(r["method"], r["panel"]): r["feature"] for r in selection
             if r["color"] == "yellow" and r["seed"] == 5}
    require([roles["A", f"V{i}"] for i in range(1, 5)] == [1613, 752, 1613, 1613],
            "Rule A yellow seed-5 roles mismatch")
    require([roles["C", f"V{i}"] for i in range(1, 5)] == [1613] * 4,
            "Rule C yellow seed-5 roles mismatch")
    yellow = {(r["scene"], r["feature"]): r for r in rows
              if r["target"] == "yellow" and r["seed"] == 5}
    other = yellow[example["scene"], 752]
    require([round(100 * other[k], 2) for k in
             ("original_color_share", "share", "other_four_share")] == [98.49, 1.40, 0.10],
            "Feature 752 shares mismatch")
    require(other["answers"][0] == "orange" and round(other["effect"], 2) == 0.75,
            "Feature 752 effect mismatch")
    require(round(example["effect"] - other["effect"], 2) == 0.63, "Feature gap mismatch")
    scenes = {key[0] for key in yellow}
    require(len(scenes) == 20, "Expected 20 yellow scenes")
    require(
        all(yellow[s, 1613]["effect"] > yellow[s, 752]["effect"] > 0 for s in scenes),
        "Feature 1613 did not beat 752 on all 20 yellow scenes",
    )

    ratios = [math.exp(-q["lead_over_best_other"]) for q in rows]
    require(round(min(ratios)) == 38 and round(median(ratios), -2) == 13400,
            "Probability ratio summary mismatch")
    require([round(x, 2) for x in describe([r["effect"] for r in rows])]
            == [-0.19, 0.31, 0.56, 1.00, 4.38], "Internal edit five-number summary mismatch")
    require([round(x, 2) for x in describe([r["effect"] for r in pixels])]
            == [11.80, 16.30, 17.28, 18.69, 20.77], "Recolor five-number summary mismatch")

    return {
        "scene_count": len(inputs),
        "distinct_feature_edits": len(rows),
        "higher_target_share": sum(q["higher"] for q in rows),
        "answers_changed_by_internal_edit": changes,
        "target_answers_changed_by_recolor": pix_changes,
        "highest_edited_share_pct": 100 * example["share"],
        "lowest_recolored_share_pct": 100 * min(x["share"] for x in pixels),
        "leader_over_target_after_edit_min": min(ratios),
        "leader_over_target_after_edit_median": median(ratios),
        "internal_five_number": describe([x["effect"] for x in rows]),
        "recolor_five_number": describe([x["effect"] for x in pixels]),
        "example": [original_row, example, pixel_row],
        "second_selection": other,
        "larger_gain_with_first_feature_out_of_20": len(scenes),
    }


def check_yellow_ranking(snapshot_root):
    import numpy as np

    p4_root = Path(snapshot_root) / "SAE-Final/04_Replay"
    hashes = read(p4_root / "lock.json")["files"]
    out = {}
    for panel in ("V1", "V2"):
        name = f"{panel}/seed5.npz"
        path = p4_root / "validation" / name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name],
                f"Validation cache hash mismatch: {name}")
        with np.load(path, allow_pickle=False) as arr:
            yellow = arr["colors"] == "yellow"
            codes = arr["codes"].astype(float)
            groups = sorted(set(arr["groups"]))
            n = sum(int(arr[g + "_n_tokens"].item()) for g in groups)
            count = sum(arr[g + "_frequency_count"].astype("int64") for g in groups)
        require(
            len(groups) == 40 and codes.shape == (480, 4096),
            f"Validation schema error: {name}",
        )
        results = {}
        for feature in (1613, 752):
            require(0.01 <= count[feature] / n <= 0.50, f"Feature {feature} failed frequency gate")
            yes, no = codes[yellow, feature], codes[~yellow, feature]
            differences = yes[:, None] - no[None, :]
            misses = int((differences < 0).sum())
            ties = int((differences == 0).sum())
            require(1 - (misses + 0.5 * ties) / differences.size >= 0.80,
                    f"Feature {feature} failed AUROC gate")
            results[feature] = {
                "misses": misses,
                "ties": ties,
                "contrast": float(yes.mean() - no.mean()),
            }
        require(results[1613]["contrast"] > results[752]["contrast"],
                f"Contrast ordering failed on {panel}")
        out[panel] = {
            "yellow": len(yes),
            "other": len(no),
            "pairs": differences.size,
            "features": results,
        }
    v2 = out["V2"]
    require(
        (v2["yellow"], v2["other"], v2["pairs"]) == (72, 408, 29376),
        "V2 yellow pair count mismatch",
    )
    require([(v2["features"][f]["misses"], v2["features"][f]["ties"]) for f in (1613, 752)]
            == [(1, 0), (0, 0)], "V2 reversal counts mismatch")
    require(out["V1"]["features"][1613]["misses"] == 0 and out["V1"]["features"][1613]["ties"] == 0,
            "V1 feature 1613 ranking mismatch")
    return out


def check_candidates_full(snapshot_root):
    snapshot_root = Path(snapshot_root)
    match = read(snapshot_root / "research/baseline/frozen/matching.json")["per_seed"]
    data = read(snapshot_root / "replay/p1_p2/data.json")
    pair = match["2"]["colors"]["red"]
    ids = [pair["feature"], pair["runner_up"]]
    require(ids == [719, 2380] and pair["auroc"] == pair["runner_up_auroc"] == 1,
            "Seed-2 red feature tie mismatch")
    groups = {(int(r["feature"]), r["group"]): r
              for r in read_csv(snapshot_root / "docs/report/red_responses.csv")}
    require(len(groups) == 4, "Expected 4 rows in red_responses.csv")

    trials = [g for g in data["P1"] if g["color"] == "red"]
    require(len(trials) == 40 and all(g["rank_features"][1] == ids for g in trials),
            "P1 red trial inventory mismatch")
    comparison = []
    for idx, feature in enumerate(ids):
        red, other = groups[feature, "red"], groups[feature, "other"]
        require((int(red["count"]), int(other["count"])) == (50, 430), "Red object count mismatch")
        require(float(red["minimum"]) > float(other["maximum"]), "Red/other separation failed")
        contrast = float(red["sum"]) / 50 - float(other["sum"]) / 430
        increase = mean(g["first_two"][1][idx] for g in trials)
        require(round(contrast, 2) == [4.74, 2.06][idx], "Red contrast mismatch")
        require(round(increase, 2) == [1.54, 0.27][idx], "Red score gain mismatch")
        comparison.append({"feature": feature, "contrast": contrast, "score_change": increase})

    switches = selections = 0
    for color, draws in data["selection"].items():
        for seed, choices in enumerate(draws, 1):
            top = match[str(seed)]["colors"][color]["feature"]
            switches += sum(choice != top for choice in choices)
            selections += len(choices)
    require((switches, selections) == (3516, 18000), "P1 selection switch count mismatch")

    require(set(Counter(g["color"] for g in data["P1"]).values()) == {40},
            "Expected 40 scenes per color in P1")
    candidates, runs = [], []
    for scene in data["P1"]:
        scores = scene["first_two"]
        candidates.append(mean(abs(x - y) for x, y in scores))
        runs.append(mean(abs(x[0] - y[0]) for x, y in combinations(scores, 2)))
    require(round(mean(candidates), 3) == 0.744, "Forced replacement mean mismatch")
    require(round(mean(runs), 3) == 0.561, "Across-runs mean mismatch")
    return {
        "red_example": comparison,
        "switches": switches,
        "selections": selections,
        "forced_replacement": mean(candidates),
        "across_runs": mean(runs),
    }


def check_full(snapshot_root=ROOT):
    snapshot_root = Path(snapshot_root)
    return {
        "mode": "full",
        "P4": compute_full_p4(snapshot_root / "SAE-Final/04_Replay"),
        "yellow_ranking": check_yellow_ranking(snapshot_root),
        "P1": check_candidates_full(snapshot_root),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--summary-only",
        action="store_true",
        help="Run 0-download check on the worked example and published summaries (default).",
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help="Run full 120-scene P4, V1/V2 seed5 ranking, and P1 checks against a snapshot.",
    )
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="Repository or verified archive snapshot root.")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Print a concise PASS summary instead of the full JSON output.")
    args = parser.parse_args(argv)

    if args.full:
        result = check_full(args.root)
        if args.quiet:
            p4 = result["P4"]
            v2 = result["yellow_ranking"]["V2"]
            p1 = result["P1"]
            print(
                f"PASS revised report (full): {p4['scene_count']} scenes, "
                f"{p4['distinct_feature_edits']:,} edits ({p4['higher_target_share']:,} positive, "
                f"0 answer flips), {v2['pairs']:,} V2 yellow pairs, "
                f"{p1['selections']:,} P1 selections",
                flush=True,
            )
        else:
            print(json.dumps(result, indent=2))
    else:
        result = check_summary_only(args.root)
        if args.quiet:
            print(
                "PASS revised report (summary-only): worked example (0.67% -> 2.59% / 1.40%), "
                f"red pair (4.74 / 2.06), {result['five_rules']} rules, "
                f"{result['six_seeds']} seeds, {result['subsets']} subsets",
                flush=True,
            )
        else:
            print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
