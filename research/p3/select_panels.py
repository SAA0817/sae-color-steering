"""P3 CPU selection preparation. Explicit output required, no model/cloud imports."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
from selection import frozen_rules, select, weighted_auc_numerators

HERE = Path(__file__).resolve().parent
COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
METHODS = list("ABCDE")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resampling_weights(panel_index):
    rng = np.random.default_rng(np.random.SeedSequence([20261217, 3, 400 + panel_index]))
    draws = rng.integers(40, size=(1000, 40))
    bootstrap = np.stack([np.bincount(row, minlength=40) for row in draws])
    rng = np.random.default_rng(np.random.SeedSequence([20261217, 3, 500 + panel_index]))
    permutations = np.stack([rng.permutation(40) for _ in range(500)])
    halves = np.zeros((1000, 40), dtype=np.int64)
    for b, permutation in enumerate(permutations):
        halves[2 * b, permutation[:20]] = 1
        halves[2 * b + 1, permutation[20:]] = 1
    return bootstrap, halves


def rank_color(scores, positive, group_index, groups, data, weights, color):
    """Original probe group accumulation, exact per-draw upper bound, all-column gate."""
    rules = frozen_rules()
    fires = np.stack([data[g + "_frequency_count"] for g in groups])
    tokens = np.array([int(data[g + "_n_tokens"]) for g in groups])
    frequency = (weights @ fires) / (weights @ tokens)[:, None]
    frequency_gate = (frequency >= .01) & (frequency <= .5)
    npg = np.bincount(group_index[positive], minlength=40)
    nng = np.bincount(group_index[~positive], minlength=40)
    npos, nneg = weights @ npg, weights @ nng
    active = rules.group_sums((scores[positive] > 0).astype(float), group_index[positive])
    possible = 5 * (weights @ active) >= 3 * npos[:, None]
    ids = np.flatnonzero(np.any(frequency_gate & possible, axis=0))
    sequences = {m: [] for m in METHODS}
    if len(ids) == 0:
        return {"selected": {m: [None] * len(weights) for m in METHODS},
                "statuses": ["invalid" if a == 0 or b == 0 else "unmatched" for a, b in zip(npos, nneg)], "possible_union_count": 0}
    ss = scores[:, ids]
    numerator = rules.quadratic_counts(weights, rules.pair_counts(ss, positive, group_index))
    denominator = 2 * npos * nneg
    # np.add.at in group_sums preserves the archived object's accumulation order.
    with np.errstate(divide="ignore", invalid="ignore"):
        pm = np.divide(weights @ rules.group_sums(ss[positive], group_index[positive]), npos[:, None],
                       out=np.zeros((len(weights), len(ids))), where=npos[:, None] > 0)
        nm = np.divide(weights @ rules.group_sums(ss[~positive], group_index[~positive]), nneg[:, None],
                       out=np.zeros((len(weights), len(ids))), where=nneg[:, None] > 0)
        ps = np.divide(weights @ rules.group_sums(ss[positive] ** 2, group_index[positive]), npos[:, None],
                       out=np.zeros_like(pm), where=npos[:, None] > 0)
        ns = np.divide(weights @ rules.group_sums(ss[~positive] ** 2, group_index[~positive]), nneg[:, None],
                       out=np.zeros_like(nm), where=nneg[:, None] > 0)
    delta = pm - nm
    standardized, _ = rules.standardized_delta(delta, ps, ns, pm, nm)
    sums = weights @ np.stack([data[g + "_" + color + "_sum"][ids] for g in groups])
    counts = weights @ np.stack([data[g + "_" + color + "_count"][ids] for g in groups])
    mu = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    statuses = []
    for b in range(len(weights)):
        winners, status = rules.pick(ids, numerator[b], int(denominator[b]), mu[b], delta[b],
                                     standardized[b], frequency_gate[b, ids] & possible[b, ids])
        statuses.append(status)
        for method in METHODS:
            sequences[method].append(winners[method])
    return {"selected": sequences, "statuses": statuses, "possible_union_count": len(ids)}


def matched_nontarget(target, fire_counts, safe):
    """Common pooled-token denominator cancels. Closest frequency is integer distance."""
    count = int(fire_counts[target])
    candidates = np.flatnonzero(safe & (5 * np.abs(fire_counts - count) <= count))
    candidates = candidates[candidates != target]
    if not len(candidates):
        return None
    distances = np.abs(fire_counts[candidates] - count)
    order = np.lexsort((candidates, distances))
    return int(candidates[order[0]])


def agreement(roles, omit_panel=None):
    output = {}
    for method in METHODS:
        cells = []
        for color in COLORS:
            for seed in (1, 2, 3):
                rows = [r for r in roles if r["method"] == method and r["color"] == color
                        and r["seed"] == seed and r["panel"] != omit_panel]
                for left, right in itertools.combinations(rows, 2):
                    cells.append(None if left["feature"] is None or right["feature"] is None
                                 else left["feature"] == right["feature"])
        valid = [v for v in cells if v is not None]
        output[method] = {"pairs": len(cells), "valid_pairs": len(valid),
                          "same_id_pairs": sum(valid),
                          "same_id_fraction_valid": float(np.mean(valid)) if valid else None}
    return output


def run(input_root, completion):
    require(completion["groups"] == 160 and completion["images"] == 960, "Extraction incomplete")
    require(sha(HERE / "FREEZE.json") == "5c1a9706959d3e833f85829814e0c75f38035fcfcd2f844f29a0ed71c4dca5e7", "Freeze changed")
    require(sha(HERE / "GENERATION_QA.json") == "7d58874b4fead3d9b0f22dbcb30def40cd24da6d06272c64cd726b807ce7f3b0", "Generation QA changed")
    require(completion["binding"]["implementation_sha256"] == "429cc14e18d128749aa339172ba901d5b1dc39bfc24120cdfbf712e113194f44", "Extraction implementation")
    required = {(r["panel"], r["seed"]): r["sha256"] for r in completion["statistics"]}
    roles, cells, weights_record, comparisons = [], [], {}, []
    panel_arrays = {}
    for pi, panel in enumerate(("V1", "V2", "V3", "V4")):
        bootstrap, halves = resampling_weights(pi)
        # Separate original-kernel calls retain the same array dimensions as the archived probe/halves.
        bw = np.vstack([np.ones(40, dtype=np.int64), bootstrap])
        weights_record[panel] = {"bootstrap": bootstrap.tolist(), "halves": halves.tolist()}
        manifest_path = HERE / "data" / panel / "manifest.json"
        manifest_sha = sha(manifest_path)
        require(manifest_sha == completion["binding"]["manifests"][panel], "Manifest changed")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for seed in (1, 2, 3):
            path = input_root / panel / f"seed{seed}.npz"
            require(sha(path) == required[(panel, seed)], "Statistics SHA")
            with np.load(path, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
            panel_arrays[(panel, seed)] = data
            scores = data["codes"].astype(float)
            labels = data["colors"]
            groups = sorted(set(data["groups"].tolist()))
            require(len(groups) == 40 and scores.shape == (480, 4096), "Panel schema")
            index = np.array([groups.index(g) for g in data["groups"]])
            for color in COLORS:
                primary = rank_color(scores, labels == color, index, groups, data, bw, color)
                split = rank_color(scores, labels == color, index, groups, data, halves, color)
                adapter = select(scores, labels == color, index, np.ones(40, dtype=np.int64),
                                 np.stack([data[g + "_frequency_count"] for g in groups]),
                                 np.array([data[g + "_n_tokens"] for g in groups]),
                                 np.stack([data[g + "_" + color + "_sum"] for g in groups]),
                                 np.stack([data[g + "_" + color + "_count"] for g in groups]))
                for method in METHODS:
                    winner = primary["selected"][method][0]
                    comparisons.append({"panel": panel, "seed": seed, "color": color, "method": method,
                                        "archived_group_accumulation_feature": winner,
                                        "adapter_feature": adapter["chosen"][method],
                                        "same": winner == adapter["chosen"][method]})
                    roles.append({"panel": panel, "manifest_sha256": manifest_sha,
                                  "dataset_id": manifest["dataset_id"], "seed": seed, "color": color,
                                  "method": method, "feature": winner})
                cells.append({"panel": panel, "seed": seed, "color": color,
                              "group_order": groups, "bootstrap": primary, "halves": split})
    require(len(roles) == 360, "Missing primary roles")
    differences = [r for r in comparisons if not r["same"]]
    require(not any(r["method"] != "D" for r in differences), "Non-D implementation disagreement")
    # Original group-accumulation definitions are authoritative for floating near-ties in D.
    unique = {}
    for ri, role in enumerate(roles):
        if role["feature"] is not None:
            key = (role["color"], role["seed"], role["feature"])
            unique.setdefault(key, []).append(ri)
    controls, transfers = [], []
    for seed in (1, 2, 3):
        all_scores = np.concatenate([panel_arrays[(panel, seed)]["codes"].astype(float) for panel in ("V1", "V2", "V3", "V4")])
        all_labels = np.concatenate([panel_arrays[(panel, seed)]["colors"] for panel in ("V1", "V2", "V3", "V4")])
        fire = np.zeros(4096, dtype=np.int64)
        for panel in ("V1", "V2", "V3", "V4"):
            data = panel_arrays[(panel, seed)]
            for gid in sorted(set(data["groups"].tolist())):
                fire += data[gid + "_frequency_count"]
        safe = np.ones(4096, dtype=bool)
        for color in COLORS:
            pos = all_labels == color
            num = weighted_auc_numerators(all_scores, pos, np.ones(len(all_scores), dtype=np.int64))
            den = 2 * int(pos.sum()) * int((~pos).sum())
            safe &= 5 * num < 3 * den
        for (color, ss, feature), role_ids in sorted(unique.items()):
            if ss == seed:
                controls.append({"color": color, "seed": seed, "feature": feature,
                                 "nontarget": matched_nontarget(feature, fire, safe), "role_indices": role_ids})
        for panel in ("V1", "V2", "V3", "V4"):
            data = panel_arrays[(panel, seed)]
            for color in COLORS:
                rows = [(i, r) for i, r in enumerate(roles) if r["seed"] == seed and r["color"] == color and r["feature"] is not None and r["panel"] != panel]
                ids = sorted({r["feature"] for _, r in rows})
                pos = data["colors"] == color
                numbers = weighted_auc_numerators(data["codes"][:, ids], pos, np.ones(len(pos), dtype=np.int64))
                denominator = 2 * int(pos.sum()) * int((~pos).sum())
                lookup = dict(zip(ids, (numbers / denominator).tolist()))
                transfers.extend({"role_index": i, "evaluation_panel": panel,
                                  "evaluation_manifest_sha256": completion["binding"]["manifests"][panel],
                                  "AUROC": lookup[r["feature"]]} for i, r in rows)
    return {"status": "selected_before_intervention", "roles": roles, "cells": cells,
            "resampling_weights": weights_record, "implementation_comparison": comparisons,
            "D_group_accumulation_disagreements": differences, "controls": controls,
            "unique_primary_candidates": len(unique),
            "candidate_role_counts": [{"color": k[0], "seed": k[1], "feature": k[2], "roles": len(v),
                                       "method_counts": dict(Counter(roles[i]["method"] for i in v))}
                                      for k, v in sorted(unique.items())],
            "unique_candidates_by_color": {c: sum(k[0] == c for k in unique) for c in COLORS},
            "missing_nontarget_count": sum(r["nontarget"] is None for r in controls),
            "cross_panel_transfer": transfers,
            "same_id_agreement": agreement(roles),
            "leave_one_panel_out_agreement": {p: agreement(roles, p) for p in ("V1", "V2", "V3", "V4")},
            "completion_binding": completion["binding"], "effects_not_read": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "validation")
    parser.add_argument("--completion", type=Path, default=HERE / "validation_completion.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Output exists")
    start = time.perf_counter()
    result = run(args.input, json.loads(args.completion.read_text(encoding="utf-8")))
    result["seconds"] = time.perf_counter() - start
    result["script_sha256"] = sha(Path(__file__))
    text = json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False)
    json.loads(text)
    args.output.mkdir(parents=True)
    with (args.output / "selection.json").open("x", encoding="utf-8") as stream:
        stream.write(text)
    print("Completed", sha(args.output / "selection.json"))


if __name__ == "__main__":
    main()
