"""Frozen P3 Insert statistics from audited formal records. No model/cloud imports."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import platform
import numpy as np
from check_insert_record import validate_record

HERE = Path(__file__).resolve().parent
COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
METHODS = list("ABCDE")
PANELS = ["V1", "V2", "V3", "V4"]
PLAN_SHA = "dd3834c9b29b747fdc0387ac5fbbc5cdf167e0d20be3a61df1050fb59c7cbc08"
FORMAL_SHA = "86c1146edf819211b31349afd50cef7c1b3209a756cffee7cd8765005f056000"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap_indices():
    rng = np.random.Generator(np.random.PCG64(2026121719))
    return rng.integers(40, size=(10000, 6, 40), dtype=np.int64)


def indices_sha(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes(order="C")).hexdigest()


def metrics(effects):
    """Effects have color, scene, validation-panel, dictionary, rule axes."""
    require(effects.ndim == 5 and effects.shape[0] == 6, "Effect axes")
    npanel, nseed = effects.shape[2:4]
    require(npanel >= 2 and nseed >= 2, "Need paired panels and dictionaries")
    panel_differences = np.stack([np.abs(effects[:, :, a] - effects[:, :, b])
                                 for a, b in itertools.combinations(range(npanel), 2)])
    seed_differences = np.stack([np.abs(effects[:, :, :, a] - effects[:, :, :, b])
                                for a, b in itertools.combinations(range(nseed), 2)])
    return {"W": panel_differences.mean(axis=(0, 3)),
            "B": seed_differences.mean(axis=(0, 3)),
            "mean_effect": effects.mean(axis=(2, 3)),
            "W_by_dictionary": panel_differences.mean(axis=0),
            "B_by_panel": seed_differences.mean(axis=0)}


def scene_summary(values, indices, colors=None):
    require(values.shape[:2] == (6, 40), "Scene values must have six colors and forty groups")
    require(indices.shape == (10000, 6, 40), "Bootstrap index dimensions")
    used = list(range(6)) if colors is None else list(colors)
    sampled = values[np.arange(6)[None, :, None], indices].mean(axis=2)
    overall = sampled[:, used].mean(axis=1)
    interval = np.percentile(overall, [1.25, 98.75], axis=0, method="linear")
    color_interval = np.percentile(sampled, [1.25, 98.75], axis=0, method="linear")
    return {"point": np.asarray(values[used].mean(axis=(0, 1))).tolist(),
            "interval_97_5": interval.tolist(), "color_points": values.mean(axis=1).tolist(),
            "color_intervals_97_5": color_interval.tolist(), "color_indices_used": used}


def target_flags(base_predictions, predictions, target):
    require(len(base_predictions) == len(predictions) == 3, "Three predictions")
    flips = [int(a != b) for a, b in zip(base_predictions, predictions)]
    eligible = int(base_predictions[0] != target)
    return flips + [int(eligible and predictions[0] == target), eligible]


def validate_roles(roles):
    require(len(roles) == 360, "360 roles required")
    keys = [(r["panel"], r["seed"], r["color"], r["method"]) for r in roles]
    expected = set(itertools.product(PANELS, (1, 2, 3), COLORS, METHODS))
    require(len(set(keys)) == len(keys) and set(keys) == expected, "Missing/duplicate/wrong role")
    require(all(isinstance(r["feature"], int) for r in roles), "Missing feature cannot be imputed")
    return {(r["panel"], r["seed"], r["color"], r["method"]): r for r in roles}


def verify_inventory(expected_ids, observed_ids, completion, qa):
    require(len(expected_ids) == len(set(expected_ids)) == 240, "Formal manifest inventory")
    require(len(observed_ids) == len(set(observed_ids)) == 240 and set(observed_ids) == set(expected_ids), "Formal files missing/duplicate")
    require(completion["status"] == "complete" and completion["groups"] == 240 and completion["binding"]["panel"] == "formal", "Wrong/incomplete completion stage")
    rows = completion["progress"]
    require(len(rows) == 240 and len({r["group_id"] for r in rows}) == 240, "Duplicate/missing completion groups")
    hashes = {r["group_id"]: r["sha256"] for r in rows}
    require(set(hashes) == set(expected_ids), "Completion group IDs")
    require(qa["status"] == "engineering_passed" and qa["panel"] == "formal" and qa["groups"] == 240, "Formal QA required")
    require(qa["stored_conditions"] == 4640 and qa["extra_unhook_conditions"] == 6 and qa["question_readouts_including_unhook"] == 13938, "Formal QA condition inventory")
    require(qa["group_sha256"] == hashes, "QA hashes differ from completion")
    return hashes


def materialize(input_root, completion, qa, plan, manifest):
    roles = validate_roles(plan["roles"])
    groups = manifest["groups"]
    files = list(input_root.glob("*.json"))
    hashes = verify_inventory([g["group_id"] for g in groups], [p.stem for p in files], completion, qa)
    require(completion["binding"]["manifest_sha256"] == FORMAL_SHA and completion["binding"]["plan_sha256"] == PLAN_SHA, "Formal input binding")
    require(completion["binding"]["implementation_sha256"] == "326705fce45db5b906ca441ae77e351f7e626b1e0da26c9f80e19cf9127fa1e2", "Wrong inference implementation")
    require(completion["binding"]["audit_sha256"] == "42efc504ccc6a2ffe51a3c9cb7a223ac4464d9cf03fb90614e74a84395ef2713", "Wrong record auditor")
    control = {(r["color"], r["seed"], r["feature"]): r["nontarget"] for r in plan["controls"]}
    require(len(control) == 40 and all(v is not None for v in control.values()), "All forty matched controls required")
    effects = np.empty((6, 40, 4, 3, 5, 3))
    nontarget = np.empty_like(effects)
    flags = np.empty((6, 40, 4, 3, 5, 5), dtype=np.int64)
    random = np.empty((6, 40, 3, 3))
    semantic = np.empty((6, 40, 3))
    semantic_flags = np.empty((6, 40, 5), dtype=np.int64)
    candidate_data, condition_rows, role_rows = {}, [], []
    ordered_ids = []
    stored_count = 0
    for ci, color in enumerate(COLORS):
        selected_groups = sorted([g for g in groups if g["concept"] == color], key=lambda g: g["group_id"])
        require(len(selected_groups) == 40, "Color scene quota")
        ordered_ids.append([g["group_id"] for g in selected_groups])
        for gi, group in enumerate(selected_groups):
            path = input_root / (group["group_id"] + ".json")
            require(sha(path) == hashes[group["group_id"]], "Record SHA " + group["group_id"])
            record = json.loads(path.read_text(encoding="utf-8"))
            validate_record(record, plan, group, completion["binding"])
            lookup = {r["condition"]: r for r in record["conditions"]}
            stored_count += len(lookup)
            base = [r["prediction"] for r in lookup["baseline"]["scores"]]
            for j in range(3):
                random[ci, gi, j] = lookup[f"random{j}"]["effect"]
            semantic[ci, gi] = lookup["target_recolor"]["effect"]
            semantic_flags[ci, gi] = target_flags(base, [r["prediction"] for r in lookup["target_recolor"]["scores"]], color)
            for name, row in lookup.items():
                predictions = [r["prediction"] for r in row["scores"]]
                fields = {"manifest_sha256": FORMAL_SHA, "group_id": group["group_id"], "color": color,
                          "condition": name, "kind": row["kind"], "seed": row.get("seed"), "feature": row.get("feature"),
                          "r_insert": record["r_insert"], "source_sha256": hashes[group["group_id"]]}
                for qi in range(3):
                    fields[f"effect_q{qi}"] = row["effect"][qi]
                    fields[f"prediction_q{qi}"] = predictions[qi]
                    fields[f"baseline_prediction_q{qi}"] = base[qi]
                condition_rows.append(fields)
                if row["kind"] == "main":
                    key = (color, row["seed"], row["feature"])
                    nt = control[key]
                    ntrow = lookup[f"nontarget_s{row['seed']}_f{nt}"]
                    candidate_data.setdefault(key, {"effects": [], "nontarget_effects": [], "flags": [], "nontarget_flags": [], "dose": record["r_insert"], "nontarget": nt})
                    candidate_data[key]["effects"].append(row["effect"])
                    candidate_data[key]["nontarget_effects"].append(ntrow["effect"])
                    candidate_data[key]["nontarget_flags"].append(target_flags(base, [r["prediction"] for r in ntrow["scores"]], color))
                    candidate_data[key]["flags"].append(target_flags(base, predictions, color))
            for pi, panel in enumerate(PANELS):
                for si, seed in enumerate((1, 2, 3)):
                    for mi, method in enumerate(METHODS):
                        role = roles[(panel, seed, color, method)]
                        feature = role["feature"]
                        row = lookup[f"main_s{seed}_f{feature}"]
                        nt = control[(color, seed, feature)]
                        ntrow = lookup[f"nontarget_s{seed}_f{nt}"]
                        pred = [s["prediction"] for s in row["scores"]]
                        f = target_flags(base, pred, color)
                        effects[ci, gi, pi, si, mi] = row["effect"]
                        nontarget[ci, gi, pi, si, mi] = ntrow["effect"]
                        flags[ci, gi, pi, si, mi] = f
                        role_rows.append({"manifest_sha256": FORMAL_SHA, "group_id": group["group_id"], "color": color,
                                          "validation_panel": panel, "dictionary": seed, "method": method, "feature": feature,
                                          "nontarget": nt, "X": row["effect"][0], "NT_X": ntrow["effect"][0],
                                          "other_color_abs_effect": abs(row["effect"][1]), "own_shape_abs_effect": abs(row["effect"][2]),
                                          "target_prediction_changed": f[0], "other_prediction_changed": f[1], "shape_prediction_changed": f[2],
                                          "toward_target": f[3], "baseline_can_transition": f[4]})
    require(stored_count == 4640 and len(role_rows) == 14400, "Stored/weighted role counts")
    require(len(candidate_data) == 40 and sum(len(v["effects"]) for v in candidate_data.values()) == 1600, "Actual primary measurements")
    for key, value in candidate_data.items():
        require(len(value["effects"]) == len(value["flags"]) == 40, "Candidate must cover forty scenes")
    require(np.isfinite(effects).all() and np.isfinite(nontarget).all(), "Finite materialized effects")
    return effects, nontarget, flags, random, semantic, semantic_flags, candidate_data, condition_rows, role_rows, ordered_ids


def id_gap_decomposition(effects, plan):
    lookup = validate_roles(plan["roles"])
    result = {}
    for mi, method in enumerate(METHODS):
        distances, changed = [], []
        for ci, color in enumerate(COLORS):
            for seed in (1, 2, 3):
                for a, b in itertools.combinations(range(4), 2):
                    different = lookup[(PANELS[a], seed, color, method)]["feature"] != lookup[(PANELS[b], seed, color, method)]["feature"]
                    values = np.abs(effects[ci, :, a, seed - 1, mi] - effects[ci, :, b, seed - 1, mi])
                    if not different:
                        require(np.all(values == 0), "Same ID must share exact measured effects")
                    distances.append(values.mean())
                    changed.append(different)
        p = float(np.mean(changed))
        conditional = float(np.mean(np.asarray(distances)[changed])) if any(changed) else None
        w = float(np.mean(distances))
        require(abs(w - p * (conditional or 0)) <= 1e-12, "W ID decomposition")
        color_details = {}
        for ci, color in enumerate(COLORS):
            dd = np.asarray(distances[ci * 18:(ci + 1) * 18])
            cc = changed[ci * 18:(ci + 1) * 18]
            color_details[color] = {"different_ID_fraction": float(np.mean(cc)), "W": float(dd.mean()),
                                    "conditional_mean_gap": float(dd[cc].mean()) if any(cc) else None}
        result[method] = {"by_color": color_details, "different_ID_comparisons": sum(changed), "all_comparisons": 108,
                          "different_ID_fraction": p, "conditional_mean_gap": conditional, "W": w}
    return result


def candidate_table(candidate_data, plan):
    rows = []
    for (color, seed, feature), values in sorted(candidate_data.items()):
        e = np.asarray(values["effects"])
        nt = np.asarray(values["nontarget_effects"])
        f = np.asarray(values["flags"])
        nf = np.asarray(values["nontarget_flags"])
        roles = [r for r in plan["roles"] if r["color"] == color and r["seed"] == seed and r["feature"] == feature]
        rows.append({"color": color, "dictionary": seed, "feature": feature, "nontarget": values["nontarget"],
                     "r_insert": values["dose"], "scenes": 40, "mean_target_effect": float(e[:, 0].mean()),
                     "toward_target_count": int(f[:, 3].sum()), "baseline_can_transition_count": int(f[:, 4].sum()),
                     "target_prediction_changes": int(f[:, 0].sum()),
                     "other_color_abs_effect": float(np.abs(e[:, 1]).mean()), "own_shape_abs_effect": float(np.abs(e[:, 2]).mean()),
                     "nontarget_mean_target_effect": float(nt[:, 0].mean()),
                     "nontarget_toward_target_count": int(nf[:, 3].sum()),
                     "nontarget_target_prediction_changes": int(nf[:, 0].sum()),
                     "nontarget_other_color_abs_effect": float(np.abs(nt[:, 1]).mean()),
                     "nontarget_own_shape_abs_effect": float(np.abs(nt[:, 2]).mean()),
                     **{f"uses_{m}": sum(r["method"] == m for r in roles) for m in METHODS}})
    return rows


def analyze(effects3, nt3, flags, random, semantic, semantic_flags, candidates, plan, indices):
    e, nt = effects3[..., 0], nt3[..., 0]
    main = metrics(e)
    control = metrics(nt)
    result = {"methods": METHODS, "main": {k: scene_summary(v, indices) for k, v in main.items()},
              "nontarget": {k: scene_summary(v, indices) for k, v in control.items()},
              "mean_effect_by_panel": scene_summary(e.mean(axis=3), indices),
              "mean_effect_by_dictionary": scene_summary(e.mean(axis=2), indices),
              "method_minus_A": {}, "main_minus_nontarget": {},
              "primary_C_minus_A_W": scene_summary(main["W"][..., 2] - main["W"][..., 0], indices),
              "other_color_abs_effect": scene_summary(np.abs(effects3[..., 1]).mean(axis=(2, 3)), indices),
              "own_shape_abs_effect": scene_summary(np.abs(effects3[..., 2]).mean(axis=(2, 3)), indices),
              "random_direction_mean_effects": scene_summary(random.mean(axis=2), indices),
              "three_random_directions_separately": [scene_summary(random[:, :, j], indices) for j in range(3)],
              "true_pixel_recolor_effects": scene_summary(semantic, indices),
              "true_recolor_abs_sideeffects": scene_summary(np.abs(semantic[..., 1:]), indices),
              "random_abs_sideeffects": scene_summary(np.abs(random[..., 1:]).mean(axis=2), indices),
              "nontarget_abs_sideeffects": scene_summary(np.abs(nt3[..., 1:]).mean(axis=(2, 3)), indices),
              "weighted_role_prediction_counts": {}, "true_recolor_prediction_counts": {},
              "leave_one_panel_out": {}, "leave_one_dictionary_out": {}, "leave_one_color_out": {},
              "W_ID_decomposition_posthoc": id_gap_decomposition(e, plan)}
    result["C_minus_A_color_contributions_to_equal_color_mean"] = [v / 6 for v in result["primary_C_minus_A_W"]["color_points"]]
    for name in ("W", "B", "mean_effect"):
        result["method_minus_A"][name] = scene_summary(main[name] - main[name][..., :1], indices)
        result["main_minus_nontarget"][name] = scene_summary(main[name] - control[name], indices)
    for mi, method in enumerate(METHODS):
        f = flags[..., mi, :]
        result["weighted_role_prediction_counts"][method] = {"role_images": 2880,
            "question_prediction_changes": f[..., :3].sum(axis=(0, 1, 2, 3)).tolist(),
            "any_question_change": int(np.any(f[..., :3] > 0, axis=-1).sum()),
            "toward_target": int(f[..., 3].sum()), "baseline_can_transition": int(f[..., 4].sum()),
            "toward_target_rate_all_roles": float(f[..., 3].mean()),
            "toward_target_rate_eligible": float(f[..., 3].sum() / f[..., 4].sum()) if f[..., 4].sum() else None}
    result["true_recolor_prediction_counts"] = {"scenes": 240, "question_prediction_changes": semantic_flags[..., :3].sum(axis=(0, 1)).tolist(),
                                               "toward_target": int(semantic_flags[..., 3].sum()), "baseline_can_transition": int(semantic_flags[..., 4].sum())}
    for pi, panel in enumerate(PANELS):
        reduced = metrics(np.delete(e, pi, axis=2))["W"]
        result["leave_one_panel_out"][panel] = scene_summary(reduced[..., 2] - reduced[..., 0], indices)
    for si in range(3):
        reduced = metrics(np.delete(e, si, axis=3))["W"]
        result["leave_one_dictionary_out"][str(si + 1)] = scene_summary(reduced[..., 2] - reduced[..., 0], indices)
    for ci, color in enumerate(COLORS):
        result["leave_one_color_out"][color] = scene_summary(main["W"][..., 2] - main["W"][..., 0], indices, [c for c in range(6) if c != ci])
    role_map = validate_roles(plan["roles"])
    mask = np.array([[[role_map[(p, s, c, "A")]["feature"] != role_map[(p, s, c, "C")]["feature"]
                       for s in (1, 2, 3)] for p in PANELS] for c in COLORS])
    n = int(mask.sum())
    values = ((e[..., 2] - e[..., 0]) * mask[:, None]).sum(axis=(2, 3))
    draws = values[np.arange(6)[None, :, None], indices].mean(axis=2).sum(axis=1)
    result["strength_difference_only_different_A_C_IDs_posthoc"] = {"role_pairs": n, "role_image_pairs": n * 40,
        "point": float(values.mean(axis=1).sum() / n) if n else None,
        "interval_97_5": np.percentile(draws / n, [1.25, 98.75], method="linear").tolist() if n else None,
        "color_role_pair_counts": mask.sum(axis=(1, 2)).tolist(), "weighting": "Equal eligible role pair, not equal-color after conditioning"}
    left, right = candidates[("red", 2, 719)], candidates[("red", 2, 3364)]
    le, re = np.asarray(left["effects"]), np.asarray(right["effects"])
    differences = le - re
    case_draws = differences[indices[:, 0]].mean(axis=1)
    result["red_dictionary2_719_minus_3364_prespecified_explanation"] = {
        "scenes": 40, "feature_order": [719, 3364], "mean_effects_three_questions": [le.mean(axis=0).tolist(), re.mean(axis=0).tolist()],
        "paired_difference_three_questions": differences.mean(axis=0).tolist(),
        "paired_intervals_97_5": np.percentile(case_draws, [1.25, 98.75], axis=0, method="linear").tolist(),
        "prediction_flags_counts": [np.asarray(left["flags"]).sum(axis=0).tolist(), np.asarray(right["flags"]).sum(axis=0).tolist()],
        "two_abs_side_effects": [np.abs(le[:, 1:]).mean(axis=0).tolist(), np.abs(re[:, 1:]).mean(axis=0).tolist()],
        "scope": "Explanatory case chosen before P3 effects were read, motivated by historical P1"}
    return result, main


def csv_text(rows):
    buffer = io.StringIO(newline="")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(buffer, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "formal_retrieved/formal")
    parser.add_argument("--completion", type=Path, default=HERE / "insert_formal_completion.json")
    parser.add_argument("--completion-sha", required=True)
    parser.add_argument("--qa", type=Path, default=HERE / "formal_engineering_qa.json")
    parser.add_argument("--qa-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Analysis output exists")
    require(sha(args.completion) == args.completion_sha and sha(args.qa) == args.qa_sha, "Completion/QA SHA")
    require(sha(HERE / "check_insert_record.py") == "42efc504ccc6a2ffe51a3c9cb7a223ac4464d9cf03fb90614e74a84395ef2713", "Frozen engineering auditor SHA")
    planpath = HERE / "selection_out/summary/candidate_plan.json"
    manifestpath = HERE / "data/formal/manifest.json"
    require(sha(planpath) == PLAN_SHA and sha(manifestpath) == FORMAL_SHA, "Plan/manifest SHA")
    completion = json.loads(args.completion.read_text(encoding="utf-8"))
    qa = json.loads(args.qa.read_text(encoding="utf-8"))
    require(qa["completion_sha256"] == args.completion_sha, "QA completion linkage")
    plan = json.loads(planpath.read_text(encoding="utf-8"))
    manifest = json.loads(manifestpath.read_text(encoding="utf-8"))
    e, nt, flags, random, semantic, sf, candidates, condition_rows, role_rows, gids = materialize(args.input, completion, qa, plan, manifest)
    indices = bootstrap_indices()
    result, values = analyze(e, nt, flags, random, semantic, sf, candidates, plan, indices)
    result.update(schema="sae-p3-effects-v1", bootstrap_seed=2026121719, bootstrap_indices_sha256=indices_sha(indices),
                  bootstrap_shape=list(indices.shape), percentile_method="linear", interval=.975,
                  python=platform.python_version(), numpy=np.__version__, script_sha256=sha(Path(__file__)),
                  group_order=gids, actual_primary_edits=1600, weighted_role_images=14400,
                  source_sha256={"completion": args.completion_sha, "QA": args.qa_sha, "plan": PLAN_SHA,
                                 "formal_manifest": FORMAL_SHA, "groups": qa["group_sha256"]},
                  limitations="Conditional on four validation panels, fixed choices and three dictionaries. Scene intervals do not quantify training or validation-panel population uncertainty. ID rates do not receive scene intervals.")
    candidate_rows = candidate_table(candidates, plan)
    group_rows = []
    for ci, color in enumerate(COLORS):
        for gi, gid in enumerate(gids[ci]):
            for mi, method in enumerate(METHODS):
                group_rows.append({"manifest_sha256": FORMAL_SHA, "group_id": gid, "color": color, "method": method,
                                   "W": values["W"][ci, gi, mi], "B": values["B"][ci, gi, mi],
                                   "mean_target_effect": values["mean_effect"][ci, gi, mi]})
    documents = {"results.json": json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False),
                 "candidates.csv": csv_text(candidate_rows), "conditions.csv": csv_text(condition_rows),
                 "roles.csv": csv_text(role_rows), "groups.csv": csv_text(group_rows)}
    json.loads(documents["results.json"])
    buffer = io.BytesIO()
    np.savez_compressed(buffer, indices=indices)
    args.output.mkdir(parents=True)
    for name, text in documents.items():
        with (args.output / name).open("x", encoding="utf-8", newline="") as stream:
            stream.write(text)
    with (args.output / "bootstrap_indices.npz").open("xb") as stream:
        stream.write(buffer.getvalue())
    print("Completed", sha(args.output / "results.json"))


if __name__ == "__main__":
    main()
