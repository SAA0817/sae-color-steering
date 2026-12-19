"""Independent P4b per-group engineering audit. No network or model imports."""
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def log_margin(values, target):
    alternatives = np.array([v for k, v in values.items() if k != target], dtype=float)
    maximum = float(alternatives.max())
    return float(values[target] - maximum - np.log(np.exp(alternatives - maximum).sum()))


def validate_record(record, plan, group, expected_binding):
    from insert_runner import candidate_specs
    require(record["binding"] == expected_binding and record["group"] == group, "Group binding")
    require(np.isfinite(record["r_insert"]) and record["r_insert"] > 0, "Positive finite dose")
    require(np.isfinite(record["seconds"]) and record["seconds"] >= 0 and np.isfinite(record["peak_gib"]), "Timing/memory finite")
    expected = {"baseline", "identity", "random0", "random1", "random2", "target_recolor"}
    expected.update(r["name"] for r in candidate_specs(plan, group["concept"]))
    rows = record["conditions"]
    names = [r["condition"] for r in rows]
    require(len(names) == len(set(names)) and set(names) == expected, "Condition inventory")
    lookup = {r["condition"]: r for r in rows}
    baseline = lookup["baseline"]["scores"]
    require(lookup["identity"]["scores"] == baseline, "Identity scores")
    if expected_binding["panel"] == "pilot" or group["group_id"].endswith("_000"):
        require(record["post_baseline"] is not None, "Required unhooked QA missing")
    if record["post_baseline"] is not None:
        require(record["post_baseline"] == baseline, "Unhooked scores")
    coverage = np.asarray(record["coverage"])
    require(coverage.shape == (2, 256) and np.isfinite(coverage).all() and np.all((coverage >= 0) & (coverage <= 1)), "Coverage")
    mask = coverage[group["edited_side"]] >= .5
    positions = np.flatnonzero(mask).tolist()
    require(mask.any() and positions == record["positions"], "Object support")
    require(record["grid"] == [1, 32, 32] and record["merge"] == 2, "Grid")
    scene = next(r for r in group["scenes"] if r["variant"] == "base")
    recolor = next(r for r in group["scenes"] if r["variant"] == "target_recolor")
    require(record["image_sha256"] == scene["image_sha256"] and record["target_recolor_sha256"] == recolor["image_sha256"], "Image bindings")
    side = group["edited_side"]
    targets = [group["concept"], scene["objects"][1 - side]["color"], scene["objects"][side]["shape"]]
    specs = {r["name"]: r for r in candidate_specs(plan, group["concept"])}
    for row in rows:
        if row["condition"] in specs:
            spec = specs[row["condition"]]
            require(all(row[k] == spec[k] for k in ("kind", "seed", "feature")), "Candidate metadata")
        require(len(row["scores"]) == len(row["effect"]) == 3, "Three readouts")
        require(np.isfinite(row["effect"]).all(), "Finite effects")
        for qi, (score, target) in enumerate(zip(row["scores"], targets)):
            lp = score["log_probs"]
            require(len(lp) == 6 and target in lp and all(np.isfinite(v) for v in lp.values()), "Candidate scores")
            valid_candidates = ["red", "blue", "green", "yellow", "purple", "orange"] if qi < 2 else ["circle", "square", "triangle", "pentagon", "hexagon", "star"]
            require(score["candidates"] == valid_candidates and set(score["candidates"]) == set(lp) and len(score["token_ids"]) == 6, "Candidate token mapping")
            require(all(isinstance(ids, list) and len(ids) > 0 and all(isinstance(t, int) and t >= 0 for t in ids) for ids in score["token_ids"]), "Candidate token sequences")
            require(np.isfinite(score["margin"]), "Finite margin")
            require(score["token_ids"] == baseline[qi]["token_ids"] and score["candidates"] == baseline[qi]["candidates"], "Question candidates changed")
            prediction = max(score["candidates"], key=lambda c: lp[c])
            require(prediction == score["prediction"], "Prediction")
            margin = log_margin(lp, target)
            require(abs(margin - score["margin"]) <= 1e-12, "Margin")
            require(abs(row["effect"][qi] - (margin - baseline[qi]["margin"])) <= 1e-12, "Effect")
        if row["condition"] in ("baseline", "target_recolor"):
            continue
        edit = row["edit"]
        require(edit["positions"] == positions and edit["hook_calls"] >= 3, "Hook support/calls")
        require(len(edit["hook_calls_by_question"]) == 3 and all(n > 0 for n in edit["hook_calls_by_question"]), "Three-question hooks")
        require(sum(edit["hook_calls_by_question"]) == edit["hook_calls"], "Hook call sum")
        require(np.isfinite(edit["all_hook_actual_norm_min"]) and np.isfinite(edit["all_hook_actual_norm_max"]) and 0 <= edit["all_hook_actual_norm_min"] <= edit["all_hook_actual_norm_max"], "All-hook actual norm range")
        require(edit["actual_outside_support_nonzero_max"] == 0 and edit["all_actual_finite"], "Actual tensor support/finite")
        requested = np.asarray(edit["requested_norm"])
        actual = np.asarray(edit["bf16_norm"])
        require(requested.shape == actual.shape == (256,) and np.isfinite(requested).all() and np.isfinite(actual).all(), "Per-token norm arrays")
        require(np.all(requested[~mask] == 0) and np.all(actual[~mask] == 0), "Norm outside support")
        if row["condition"] == "identity":
            require(np.all(requested == 0) and np.all(actual == 0) and edit["all_hook_actual_norm_max"] == 0, "Identity tensor")
        else:
            require(np.allclose(requested[mask], record["r_insert"], atol=1e-4, rtol=1e-4), "Requested per-token dose")
        require(np.isfinite(edit["requested_block_norm"]) and np.isfinite(edit["bf16_block_norm"]), "Finite block norms")
        require(abs(float(np.linalg.norm(requested)) - edit["requested_block_norm"]) <= 1e-3, "Requested block norm")
        require(abs(float(np.linalg.norm(actual)) - edit["bf16_block_norm"]) <= 1e-3, "Actual block norm")
    return True
