"""Summarize frozen P3 validation choices and measurement budget, no effects input."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from selection import weighted_auc_numerators
from select_panels import agreement, COLORS, METHODS

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_statistics(data, color, feature):
    labels = data["colors"]
    positive = labels == color
    scores = data["codes"][:, feature].astype(float)
    groups = sorted(set(data["groups"].tolist()))
    fire = sum(int(data[g + "_frequency_count"][feature]) for g in groups)
    total = sum(int(data[g + "_n_tokens"]) for g in groups)
    active_sum = sum(float(data[g + "_" + color + "_sum"][feature]) for g in groups)
    active_count = sum(int(data[g + "_" + color + "_count"][feature]) for g in groups)
    numerator = int(weighted_auc_numerators(scores[:, None], positive, np.ones(len(scores), dtype=np.int64))[0])
    denominator = 2 * int(positive.sum()) * int((~positive).sum())
    return {"frequency_count": fire, "object_token_count": total, "frequency": fire / total,
            "AUROC_numerator_twice_U": numerator, "AUROC_denominator": denominator,
            "AUROC": numerator / denominator, "positive_active_sum": active_sum,
            "positive_active_count": active_count, "mu": active_sum / active_count if active_count else 0,
            "delta": float(scores[positive].mean() - scores[~positive].mean())}


def summarize_cells(cells):
    result = {}
    for method in METHODS:
        records = []
        for cell in cells:
            sequence = cell["bootstrap"]["selected"][method]
            full, draws = sequence[0], sequence[1:]
            require(len(draws) == 1000, "Bootstrap count")
            h = cell["halves"]["selected"][method]
            require(len(h) == 1000, "Split count")
            pairs = [(h[i], h[i + 1]) for i in range(0, 1000, 2)]
            valid = [(a, b) for a, b in pairs if a is not None and b is not None]
            counts = Counter(f for f in draws if f is not None)
            records.append({"panel": cell["panel"], "seed": cell["seed"], "color": cell["color"],
                            "full_feature": full, "bootstrap_valid": sum(counts.values()),
                            "bootstrap_retention_all_1000": draws.count(full) / 1000 if full is not None else None,
                            "bootstrap_same_id_probability_all_1000": sum((n / 1000) ** 2 for n in counts.values()),
                            "halves_valid_pairs": len(valid), "halves_pairs": 500,
                            "halves_same_id_pairs": sum(a == b for a, b in valid),
                            "halves_same_id_fraction_valid": sum(a == b for a, b in valid) / len(valid) if valid else None})
        require(len(records) == 72, "Method cell count")
        result[method] = {"cells": records,
                          "mean_bootstrap_retention": float(np.mean([r["bootstrap_retention_all_1000"] for r in records])) if all(r["bootstrap_retention_all_1000"] is not None for r in records) else None,
                          "mean_bootstrap_same_id_probability": float(np.mean([r["bootstrap_same_id_probability_all_1000"] for r in records])),
                          "halves_same_id_pairs": sum(r["halves_same_id_pairs"] for r in records),
                          "halves_valid_pairs": sum(r["halves_valid_pairs"] for r in records),
                          "halves_total_pairs": 36000}
    return result


def condition_budget(roles, controls):
    main = {(r["color"], r["seed"], r["feature"]) for r in roles if r["feature"] is not None}
    nt = {(r["color"], r["seed"], r["nontarget"]) for r in controls if r["nontarget"] is not None}
    by_color = {}
    for c in COLORS:
        m = sum(key[0] == c for key in main)
        n = sum(key[0] == c for key in nt)
        by_color[c] = {"main": m, "nontarget": n, "S": m + n,
                       "formal_conditions": 40 * (6 + m + n), "pilot_conditions": 2 * (6 + m + n)}
    s = len(main) + len(nt)
    formal = 1446 + 40 * s
    pilot = 84 + 2 * s
    formal_seconds = 120 + .88 * formal
    pilot_seconds = 120 + .88 * pilot
    return {"per_color": by_color, "S": s, "primary_roles": len(roles),
            "unique_main": len(main), "unique_nontarget": len(nt),
            "formal_conditions_with_six_unhook_checks": formal,
            "pilot_conditions_with_twelve_unhook_checks": pilot,
            "formal_three_question_readouts": 3 * formal, "pilot_three_question_readouts": 3 * pilot,
            "formal_seconds_estimate": formal_seconds, "pilot_seconds_estimate": pilot_seconds,
            "formal_usd_estimate": formal_seconds * .00032944,
            "pilot_usd_estimate": pilot_seconds * .00032944,
            "p3_total_estimate_with_validation_base": .3004302382108571 + (formal_seconds + pilot_seconds) * .00032944,
            "formal_within_10000_seconds": formal_seconds <= 10000,
            "fixed_baselines_per_group": "unedited, identity, three random directions, target_recolor reference",
            "additional_unhook_checks": "formal first group per color, all pilot groups",
            "limits": "Forecast only, measure pilot throughput. No new GPU authorization implied. Startup/storage/over-request charges can differ."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Output directory exists")
    require(sha(args.selection) == args.selection_sha, "Selection SHA")
    selected = json.loads(args.selection.read_text(encoding="utf-8"))
    roles = selected["roles"]
    require(len(roles) == 360, "Role count")
    completion = json.loads((HERE / "validation_completion.json").read_text(encoding="utf-8"))
    files = {(r["panel"], r["seed"]): r["sha256"] for r in completion["statistics"]}
    datasets = {}
    for key, digest in files.items():
        panel, seed = key
        path = HERE / "validation" / panel / f"seed{seed}.npz"
        require(sha(path) == digest, "Statistics SHA")
        with np.load(path, allow_pickle=False) as z:
            datasets[key] = {k: z[k] for k in z.files}
    old = json.loads((HERE / "archive/rank_rules/summary.json").read_text(encoding="utf-8"))
    old_winners = {(r["seed"], r["color"], m): r["methods"][m]["full_sample_feature"] for r in old["cells"] for m in METHODS}
    enriched = []
    controls = {(r["color"], r["seed"], r["feature"]): r["nontarget"] for r in selected["controls"]}
    for index, role in enumerate(roles):
        row = {"role_index": index, **role}
        feature = role["feature"]
        if feature is not None:
            row.update(feature_statistics(datasets[(role["panel"], role["seed"])], role["color"], feature))
            row["nontarget"] = controls[(role["color"], role["seed"], feature)]
        else:
            row["nontarget"] = None
        previous = old_winners[(role["seed"], role["color"], role["method"])]
        row["old_panel_winner"] = previous
        row["same_as_old_panel"] = feature == previous if feature is not None else None
        row["old_winner_new_panel_AUROC"] = feature_statistics(datasets[(role["panel"], role["seed"])], role["color"], previous)["AUROC"] if previous is not None else None
        enriched.append(row)
    cross = {m: selected["same_id_agreement"][m] for m in METHODS}
    for m in METHODS:
        require(cross[m]["pairs"] == 108, "Cross-panel pair denominator")
    by_color = {c: agreement([r for r in roles if r["color"] == c]) for c in COLORS}
    by_seed = {str(s): agreement([r for r in roles if r["seed"] == s]) for s in (1, 2, 3)}
    transfer = {}
    relative = {}
    for m in METHODS:
        ids = {i for i, r in enumerate(roles) if r["method"] == m}
        values = [r["AUROC"] for r in selected["cross_panel_transfer"] if r["role_index"] in ids]
        rows = [r for r in enriched if r["method"] == m]
        transfer[m] = {"evaluations": len(values), "mean_AUROC": float(np.mean(values)) if values else None,
                       "min_AUROC": min(values) if values else None,
                       "same_old_winner_count": sum(r["same_as_old_panel"] is True for r in rows),
                       "old_comparison_roles": len(rows),
                       "old_winner_new_panel_AUROC_mean": float(np.mean([r["old_winner_new_panel_AUROC"] for r in rows]))}
        changed = 0
        valid = 0
        for r in rows:
            a = next(x for x in roles if x["panel"] == r["panel"] and x["seed"] == r["seed"] and x["color"] == r["color"] and x["method"] == "A")
            if r["feature"] is not None and a["feature"] is not None:
                valid += 1
                changed += r["feature"] != a["feature"]
        relative[m] = {"different_from_A": changed, "valid_roles": valid}
    pooled = {}
    for seed in (1, 2, 3):
        arrays = {}
        for panel in ("V1", "V2", "V3", "V4"):
            arrays.update({k: v for k, v in datasets[(panel, seed)].items() if k not in ("codes", "colors", "groups")})
        for name in ("codes", "colors", "groups"):
            arrays[name] = np.concatenate([datasets[(panel, seed)][name] for panel in ("V1", "V2", "V3", "V4")])
        pooled[seed] = arrays
    enriched_controls = []
    for row in selected["controls"]:
        record = dict(row)
        data = pooled[row["seed"]]
        main_stats = feature_statistics(data, row["color"], row["feature"])
        record["main_pooled_frequency_count"] = main_stats["frequency_count"]
        record["pooled_object_token_count"] = main_stats["object_token_count"]
        record["main_pooled_frequency"] = main_stats["frequency"]
        if row["nontarget"] is not None:
            nt_stats = {c: feature_statistics(data, c, row["nontarget"]) for c in COLORS}
            require(all(r["AUROC"] < .60 for r in nt_stats.values()), "Non-target exceeds color AUROC limit")
            nt_frequency = nt_stats[row["color"]]["frequency_count"]
            require(5 * abs(nt_frequency - main_stats["frequency_count"]) <= main_stats["frequency_count"], "Non-target frequency tolerance")
            record["nontarget_pooled_frequency_count"] = nt_frequency
            record["nontarget_pooled_frequency"] = nt_stats[row["color"]]["frequency"]
            record["nontarget_six_color_AUROC"] = {c: r["AUROC"] for c, r in nt_stats.items()}
        enriched_controls.append(record)
    budget = condition_budget(roles, enriched_controls)
    result = {"selection_sha256": args.selection_sha, "roles": 360,
              "full_sample_unmatched": sum(r["feature"] is None for r in roles),
              "cross_panel_agreement": cross, "by_color_agreement": by_color, "by_seed_agreement": by_seed,
              "leave_one_panel_out": selected["leave_one_panel_out_agreement"],
              "resampling": summarize_cells(selected["cells"]), "transfer": transfer,
              "difference_from_A": relative, "D_implementation_differences": selected["D_group_accumulation_disagreements"],
              "bootstrap_status_counts": dict(Counter(s for cell in selected["cells"] for s in cell["bootstrap"]["statuses"][1:])),
              "half_status_counts": dict(Counter(s for cell in selected["cells"] for s in cell["halves"]["statuses"])),
              "budget": budget, "enriched_roles": enriched,
              "limitations": "Fixed four validation panels and three dictionaries. Panel pairs overlap. Resampling and split rates are internal validation descriptions. No intervention effects read."}
    plan = {"selection_sha256": args.selection_sha, "freeze_sha256": completion["binding"]["freeze_sha256"],
            "manifests": completion["binding"]["manifests"], "roles": roles,
            "candidates": selected["candidate_role_counts"], "controls": enriched_controls, "budget": budget,
            "group_key": "(manifest_sha256, group_id)", "effects_not_read": True}
    serialized = {"summary.json": json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                  "candidate_plan.json": json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False)}
    for text in serialized.values():
        json.loads(text)
    args.output.mkdir(parents=True)
    for name, text in serialized.items():
        with (args.output / name).open("x", encoding="utf-8") as f:
            f.write(text)
    with (args.output / "roles.csv").open("x", encoding="utf-8-sig", newline="") as f:
        fields = list(dict.fromkeys(k for row in enriched for k in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(enriched)
    lines = ["# P3 独立验证面板选择概览", "", "尚未读取干预效果。各法108对面板比较共享四个面板和三个字典，不能视为独立样本。", "", "|规则|跨面板同ID|1000重抽平均保留率|500互补分半同ID|其他面板AUROC|", "|---|---:|---:|---:|---:|"]
    for m in METHODS:
        r = result["resampling"][m]
        lines.append(f"|{m}|{cross[m]['same_id_pairs']}/{cross[m]['valid_pairs']}|{r['mean_bootstrap_retention']:.4f}|{r['halves_same_id_pairs']}/{r['halves_valid_pairs']}|{transfer[m]['mean_AUROC']:.6f}|")
    lines.extend(["", "## 预算门控", "", f"去重主要候选{budget['unique_main']}项，去重非目标{budget['unique_nontarget']}项，S={budget['S']}。正式含QA预计{budget['formal_conditions_with_six_unhook_checks']}条件，{budget['formal_seconds_estimate']:.1f}秒，基准{budget['formal_usd_estimate']:.3f}美元。预实验含QA预计{budget['pilot_conditions_with_twelve_unhook_checks']}条件。", "", "本表是验证选择与资源预测，后续仍须按预实验吞吐审查。固定160组仅用于对照，未追加合并赢家。"])
    with (args.output / "summary_zh.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps({"summary_sha256": sha(args.output / "summary.json"), "candidate_plan_sha256": sha(args.output / "candidate_plan.json"), "budget": budget}))


if __name__ == "__main__":
    main()
