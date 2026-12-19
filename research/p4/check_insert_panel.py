"""P4b pilot/formal engineering-only panel QA. Does not aggregate intervention effects."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from check_insert_record import validate_record
from insert_runner import candidate_specs

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("pilot", "formal"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--completion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(HERE):
        raise ValueError("QA output exists")
    completion = json.loads(args.completion.read_text(encoding="utf-8"))
    manifest_path = HERE / "data" / args.panel / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_count = completion["binding"]["group_limit"]
    if expected_count not in ((12,) if args.panel == "pilot" else (60, 120)):
        raise ValueError("Stage size")
    manifest["groups"] = manifest["groups"][:expected_count]
    if [g["group_id"] for g in manifest["groups"]] != completion["binding"]["group_ids"]:
        raise ValueError("Frozen group order")
    matching = json.loads((HERE / "matching.json").read_text(encoding="utf-8"))
    if sha(HERE / "matching.json") != completion["binding"]["matching_sha256"]:
        raise ValueError("Matching SHA")
    plan_path = HERE / "selection_out/candidate_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if sha(manifest_path) != completion["binding"]["manifest_sha256"] or sha(plan_path) != completion["binding"]["plan_sha256"]:
        raise ValueError("QA input bindings")
    rows = completion["progress"]
    hashes = {r["group_id"]: r["sha256"] for r in rows}
    expected = {g["group_id"] for g in manifest["groups"]}
    files = {x.stem: x for x in args.input.glob("*.json")}
    if set(files) != expected or len(rows) != len(hashes) or set(hashes) != expected:
        raise ValueError("Complete group inventory")
    total_conditions = 0
    unhook_checks = 0
    identity_checks = 0
    requested_errors = []
    ratios = []
    all_hook_ratios = []
    hook_calls = 0
    question_hook_counts = np.zeros(3, dtype=np.int64)
    max_outside = 0
    norms = []
    group_times = []
    candidate_keys = {}
    for group in manifest["groups"]:
        path = files[group["group_id"]]
        if sha(path) != hashes[group["group_id"]]:
            raise ValueError("Group SHA " + group["group_id"])
        record = json.loads(path.read_text(encoding="utf-8"))
        validate_record(record, plan, group, completion["binding"])
        expected_r = matching["summary"][group["concept"]]["matched_norm_r"]["insert"]
        if record["r_insert"] != expected_r:
            raise ValueError("Original per-color Insert dose")
        expected_conditions = 6 + len(candidate_specs(plan, group["concept"]))
        if len(record["conditions"]) != expected_conditions:
            raise ValueError("Candidate count")
        total_conditions += expected_conditions
        identity_checks += 1
        unhook_checks += record["post_baseline"] is not None
        group_times.append(float(record["seconds"]))
        norms.append(float(record["peak_gib"]))
        for condition in record["conditions"]:
            for qi, score in enumerate(condition["scores"]):
                key = json.dumps([score["candidates"], score["token_ids"]])
                if qi in candidate_keys and candidate_keys[qi] != key:
                    raise ValueError("Candidate tokens differ across groups")
                candidate_keys[qi] = key
            if condition["condition"] in ("baseline", "target_recolor"):
                continue
            edit = condition["edit"]
            hook_calls += edit["hook_calls"]
            question_hook_counts += np.asarray(edit["hook_calls_by_question"])
            max_outside = max(max_outside, edit["actual_outside_support_nonzero_max"])
            if condition["condition"] == "identity":
                continue
            support = record["positions"]
            request = np.asarray(edit["requested_norm"])[support]
            actual = np.asarray(edit["bf16_norm"])[support]
            dose = record["r_insert"]
            requested_errors.extend(np.abs(request - dose).tolist())
            ratios.extend((actual / dose).tolist())
            all_hook_ratios.extend([edit["all_hook_actual_norm_min"] / dose, edit["all_hook_actual_norm_max"] / dose])
    elapsed = completion["seconds"]
    processing = sum(group_times)
    per_condition = processing / (total_conditions + unhook_checks)
    cold_start = max(0., elapsed - processing)
    estimates = {}
    for size in [60, 120]:
        formal_conditions = plan["budget_cases"][str(size)]["conditions_including_six_unhook_checks"]
        formal_base = cold_start + per_condition * formal_conditions
        estimates[str(size)] = {"conditions_with_QA": formal_conditions, "seconds_base": formal_base,
            "seconds_with_20_percent_margin": formal_base * 1.2,
            "seconds_with_30_percent_margin": formal_base * 1.3,
            "usd_with_20_percent_margin": formal_base * 1.2 * .00032944,
            "usd_with_30_percent_margin": formal_base * 1.3 * .00032944}
    result = {"status": "engineering_passed", "panel": args.panel, "groups": len(expected),
              "stored_conditions": total_conditions, "extra_unhook_conditions": int(unhook_checks),
              "conditions_including_unhook": total_conditions + int(unhook_checks),
              "question_readouts_including_unhook": 3 * (total_conditions + int(unhook_checks)),
              "identity_checks": identity_checks, "unhook_exact_matches": int(unhook_checks),
              "all_condition_labels_and_log_probs_audited": True, "group_sha256": hashes,
              "requested_norm_max_abs_error": max(requested_errors),
              "first_hook_BF16_norm_ratio_range": [min(ratios), max(ratios)],
              "all_hook_BF16_norm_ratio_range": [min(all_hook_ratios), max(all_hook_ratios)],
              "actual_outside_support_nonzero_max": max_outside,
              "hook_calls": hook_calls, "hook_calls_by_question": question_hook_counts.tolist(),
              "seconds_total": elapsed, "seconds_group_processing": processing,
              "cold_start_and_fixed_overhead_seconds": cold_start, "seconds_per_condition_estimate": per_condition,
              "gpu": completion["gpu"], "peak_gib": max([completion["peak_gib"], *norms]),
              "base_cost_estimate_usd": elapsed * .00032944,
              "formal_estimates_not_sample_size_decision": estimates,
              "completion_sha256": sha(args.completion), "plan_sha256": sha(plan_path),
              "no_main_effect_summary_or_screening": True}
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    json.loads(text)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(text)
    print(json.dumps({k: v for k, v in result.items() if k != "group_sha256"}, ensure_ascii=False))
    print("QA SHA", sha(args.output))


if __name__ == "__main__":
    main()
