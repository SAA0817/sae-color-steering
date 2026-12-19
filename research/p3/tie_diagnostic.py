"""P3 validation-only exact rank-tie explanation. No intervention inputs."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import time
import numpy as np
from selection import weighted_auc_numerators, frozen_rules

HERE = Path(__file__).resolve().parent
COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Output exists")
    start = time.perf_counter()
    locked = {"selection_out/main/selection.json": "6a434e067eb39acd43a4982658635232af81323e784669af09ee3175c18eb0ba",
              "selection_out/summary/summary.json": "f6f7de1622331f0b88ceac82d1d2d36bc8bfdc48abca0a3f91a13cb98eb9ed7e",
              "validation_completion.json": "ae6c4ceee01159ba3065a68aae46a46980283e9148825e91812d8a2e9d892b30"}
    for name, expected in locked.items():
        require(sha(HERE / name) == expected, "Input changed " + name)
    selected = json.loads((HERE / "selection_out/main/selection.json").read_text(encoding="utf-8"))
    completion = json.loads((HERE / "validation_completion.json").read_text(encoding="utf-8"))
    paths = {(r["panel"], r["seed"]): r["sha256"] for r in completion["statistics"]}
    roles = {(r["panel"], r["seed"], r["color"], r["method"]): r["feature"] for r in selected["roles"]}
    require(len(roles) == 360, "Roles")
    rows = []
    rules = frozen_rules()
    for panel in ("V1", "V2", "V3", "V4"):
        for seed in (1, 2, 3):
            path = HERE / "validation" / panel / f"seed{seed}.npz"
            require(sha(path) == paths[(panel, seed)], "Statistics SHA")
            locked[str(path.relative_to(HERE))] = paths[(panel, seed)]
            with np.load(path, allow_pickle=False) as d:
                scores = d["codes"].astype(float)
                groups = sorted(set(d["groups"].tolist()))
                index = np.array([groups.index(g) for g in d["groups"]])
                fire = np.stack([d[g + "_frequency_count"] for g in groups]).sum(axis=0)
                token_count = sum(int(d[g + "_n_tokens"]) for g in groups)
                freq_ok = (100 * fire >= token_count) & (2 * fire <= token_count)
                for color in COLORS:
                    positive = d["colors"] == color
                    npos, nneg = int(positive.sum()), int((~positive).sum())
                    denominator = 2 * npos * nneg
                    numerator = weighted_auc_numerators(scores, positive, np.ones(len(scores), dtype=np.int64))
                    eligible = freq_ok & (5 * numerator >= 4 * denominator)
                    ids = np.flatnonzero(eligible)
                    require(len(ids) > 0, "No match")
                    highest = int(numerator[ids].max())
                    top = ids[numerator[ids] == highest]
                    near = ids[1000 * (highest - numerator[ids]) <= denominator]
                    winners = {m: roles[(panel, seed, color, m)] for m in "ABCDE"}
                    require(all(eligible[f] for f in winners.values()), "Selected winner ineligible")
                    require(all(numerator[winners[m]] == highest for m in "AB"), "A/B not at exact AUROC maximum")
                    row = {"panel": panel, "seed": seed, "color": color,
                           "frequency_qualified_count": int(freq_ok.sum()), "eligible_count": len(ids),
                           "top_AUROC": highest / denominator, "top_twice_U": highest,
                           "AUROC_denominator": denominator, "top_set_size": len(top),
                           "E_near_set_size": len(near), "E_near_set_expands": len(near) > len(top),
                           "A_to_B_changed": winners["A"] != winners["B"],
                           "B_to_C_changed": winners["B"] != winners["C"],
                           "A_to_C_changed": winners["A"] != winners["C"],
                           "B_minus_C_AUROC": int(numerator[winners["B"]] - numerator[winners["C"]]) / denominator}
                    for method, feature in winners.items():
                        active_sum = np.stack([d[g + "_" + color + "_sum"][feature] for g in groups]).sum()
                        active_count = sum(int(d[g + "_" + color + "_count"][feature]) for g in groups)
                        # Preserve the archived object-to-group accumulation order for Delta.
                        ps = rules.group_sums(scores[positive, feature:feature + 1], index[positive])
                        ns = rules.group_sums(scores[~positive, feature:feature + 1], index[~positive])
                        delta = float((np.ones(40) @ ps)[0] / npos - (np.ones(40) @ ns)[0] / nneg)
                        row.update({method + "_feature": feature, method + "_twice_U": int(numerator[feature]),
                                    method + "_AUROC": int(numerator[feature]) / denominator,
                                    method + "_frequency": int(fire[feature]) / token_count,
                                    method + "_mu": float(active_sum / active_count) if active_count else 0.,
                                    method + "_delta": delta})
                    rows.append(row)
    eligible = np.array([r["eligible_count"] for r in rows])
    top_sizes = np.array([r["top_set_size"] for r in rows])
    bc = [r for r in rows if r["B_to_C_changed"]]
    summary = {"cells": len(rows), "eligible_count_range": [int(eligible.min()), int(eligible.max())],
               "eligible_count_median": float(np.median(eligible)),
               "top_AUROC_exactly_one": sum(r["top_twice_U"] == r["AUROC_denominator"] for r in rows),
               "exact_tied_top_cells": int((top_sizes > 1).sum()),
               "top_set_size_range": [int(top_sizes.min()), int(top_sizes.max())],
               "top_set_size_median": float(np.median(top_sizes)),
               "E_near_expansion_cells": sum(r["E_near_set_expands"] for r in rows),
               "A_to_B_changes": sum(r["A_to_B_changed"] for r in rows),
               "A_to_B_all_changes_exact_ties": all(r["A_twice_U"] == r["B_twice_U"] for r in rows if r["A_to_B_changed"]),
               "B_to_C_changes": len(bc), "B_to_C_all_changed_C_AUROC_lower": all(r["B_minus_C_AUROC"] > 0 for r in bc),
               "B_to_C_AUROC_loss_median": float(np.median([r["B_minus_C_AUROC"] for r in bc])),
               "B_to_C_AUROC_loss_max": max(r["B_minus_C_AUROC"] for r in bc),
               "A_to_C_changes": sum(r["A_to_C_changed"] for r in rows)}
    require(len(rows) == 72 and summary["eligible_count_range"] == [13, 25] and summary["eligible_count_median"] == 19, "Independent eligibility check differs")
    require(summary["top_AUROC_exactly_one"] == 64 and summary["exact_tied_top_cells"] == 48, "Independent exact-tie check differs")
    require(summary["top_set_size_range"] == [1, 6] and summary["top_set_size_median"] == 3 and summary["E_near_expansion_cells"] == 62, "Independent near-tie check differs")
    require(summary["A_to_B_changes"] == 12 and summary["A_to_B_all_changes_exact_ties"] and len(bc) == 10 and summary["B_to_C_all_changed_C_AUROC_lower"] and summary["A_to_C_changes"] == 22, "Independent rule-transition check differs")
    case = next(r for r in rows if r["panel"] == "V1" and r["seed"] == 2 and r["color"] == "red")
    result = {"schema": "sae-p3-validation-ties-v1", "summary": summary, "V1_red_seed2": case,
              "cells": rows, "input_sha256": locked, "script_sha256": sha(Path(__file__)),
              "python": platform.python_version(), "numpy": np.__version__, "seconds": time.perf_counter() - start,
              "scope": "Validation-only mechanism explanation. Exact integer twice-U ties. Rules and candidates unchanged, no intervention data read."}
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    json.loads(text)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    args.output.mkdir(parents=True)
    with (args.output / "ties.json").open("x", encoding="utf-8") as f:
        f.write(text)
    with (args.output / "cells.csv").open("x", encoding="utf-8", newline="") as f:
        f.write(buffer.getvalue())
    print(json.dumps({"summary": summary, "seconds": result["seconds"], "sha256": sha(args.output / "ties.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
