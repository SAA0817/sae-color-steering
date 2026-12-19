"""Independent P3 numerical review. Standard library and NumPy only."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
METHODS = list("ABCDE")
PANELS = ["V1", "V2", "V3", "V4"]
ALLOWED = {"recalculate.py", "README_zh.md", "ranking.json", "conditions.csv", "expected.json", "candidates.csv", "summary_zh.md", "summary_en.md", "overview.svg"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(root):
    manifest = json.loads((root / "SHA256SUMS.json").read_text(encoding="utf-8"))
    require(manifest["schema"] == "sae-p3-offline-v1" and set(manifest["files"]) == ALLOWED, "Invalid fixed checksum inventory")
    for name in sorted(ALLOWED):
        path = root / name
        require(path.is_file() and not path.is_symlink() and path.parent.resolve() == root.resolve(), "Unsafe or absent file")
        require(digest(path) == manifest["files"][name], "Checksum mismatch " + name)
    return manifest


def paired_metrics(x):
    # Shape is color, scene, validation panel, dictionary, method.
    w = np.mean([np.abs(x[:, :, a] - x[:, :, b]) for a, b in itertools.combinations(range(4), 2)], axis=0).mean(axis=2)
    b = np.mean([np.abs(x[:, :, :, a] - x[:, :, :, b]) for a, b in itertools.combinations(range(3), 2)], axis=0).mean(axis=2)
    return {"W": w, "B": b, "mean_effect": x.mean(axis=(2, 3))}


def interval(v, indices):
    draws_by_color = v[np.arange(6)[None, :, None], indices].mean(axis=2)
    return {"point": np.asarray(v.mean(axis=(0, 1))).tolist(),
            "interval_97_5": np.percentile(draws_by_color.mean(axis=1), [1.25, 98.75], axis=0, method="linear").tolist(),
            "color_points": v.mean(axis=1).tolist(),
            "color_intervals_97_5": np.percentile(draws_by_color, [1.25, 98.75], axis=0, method="linear").tolist()}


def ranking_statistics(data):
    roles = data["roles"]
    keys = [(r["panel"], r["seed"], r["color"], r["method"]) for r in roles]
    require(len(roles) == len(set(keys)) == 360, "Duplicate/missing ranking role")
    require(set(keys) == set(itertools.product(PANELS, (1, 2, 3), COLORS, METHODS)), "Role axes")
    cell_keys = [(c["panel"], c["seed"], c["color"]) for c in data["cells"]]
    require(len(set(cell_keys)) == len(cell_keys) == 72 and set(cell_keys) == set(itertools.product(PANELS, (1, 2, 3), COLORS)), "Ranking cell mapping")
    transfer_keys = [(r["role_index"], r["evaluation_panel"]) for r in data["cross_panel_transfer"]]
    expected_transfer = {(i, p) for i, role in enumerate(roles) for p in PANELS if p != role["panel"]}
    require(len(transfer_keys) == len(set(transfer_keys)) == 1080 and set(transfer_keys) == expected_transfer, "Transfer mapping")
    require(all(np.isfinite(r["AUROC"]) and 0 <= r["AUROC"] <= 1 for r in data["cross_panel_transfer"]), "Transfer AUROC")
    result = {}
    for method in METHODS:
        equal = []
        for color in COLORS:
            for seed in (1, 2, 3):
                features = [next(r["feature"] for r in roles if r["panel"] == panel and r["seed"] == seed and r["color"] == color and r["method"] == method) for panel in PANELS]
                equal.extend(a == b for a, b in itertools.combinations(features, 2))
        retention, half_same = [], 0
        cells = data["cells"]
        require(len(cells) == 72, "Ranking cell inventory")
        for cell in cells:
            picks = cell["bootstrap"]["selected"][method]
            halves = cell["halves"]["selected"][method]
            full = next(r["feature"] for r in roles if r["panel"] == cell["panel"] and r["seed"] == cell["seed"] and r["color"] == cell["color"] and r["method"] == method)
            require(picks[0] == full, "Full ranking choice linkage")
            require(len(picks) == 1001 and len(halves) == 1000 and all(v is not None for v in picks + halves), "Unmatched/invalid provided choice")
            retention.append(sum(v == picks[0] for v in picks[1:]) / 1000)
            half_same += sum(halves[i] == halves[i + 1] for i in range(0, 1000, 2))
        role_indices = {i for i, r in enumerate(roles) if r["method"] == method}
        transfer = [r["AUROC"] for r in data["cross_panel_transfer"] if r["role_index"] in role_indices]
        require(len(equal) == 108 and len(transfer) == 216, "Ranking comparison denominators")
        result[method] = {"same_ID_pairs": sum(equal), "pairs": 108,
                          "bootstrap_retention": float(np.mean(retention)),
                          "half_same_ID_pairs": half_same, "half_pairs": 36000,
                          "transfer_mean_AUROC": float(np.mean(transfer))}
    return result


def effects_from_csv(rows, ranking):
    require(len(rows) == 4640, "Physical stored condition count")
    table = {}
    for row in rows:
        key = (row["color"], row["group_id"], row["condition"])
        require(key not in table and row["color"] in COLORS, "Duplicate/invalid physical condition")
        values = np.array([float(row[f"effect_q{q}"]) for q in range(3)])
        require(np.isfinite(values).all(), "Nonfinite saved effect")
        table[key] = (values, row)
    roles = {(r["panel"], r["seed"], r["color"], r["method"]): r["feature"] for r in ranking["roles"]}
    controls = {(r["color"], r["seed"], r["feature"]): r["nontarget"] for r in ranking["controls"]}
    e = np.empty((6, 40, 4, 3, 5, 3))
    nt = np.empty_like(e)
    flips = np.zeros((5, 3), dtype=np.int64)
    toward = np.zeros(5, dtype=np.int64)
    eligible = np.zeros(5, dtype=np.int64)
    any_change = np.zeros(5, dtype=np.int64)
    random = np.empty((6, 40, 3, 3))
    semantic = np.empty((6, 40, 3))
    candidate_rows = []
    for ci, color in enumerate(COLORS):
        gids = sorted({r["group_id"] for r in rows if r["color"] == color})
        require(len(gids) == 40, "Color scene count")
        mains = {(r["seed"], r["feature"]) for r in ranking["roles"] if r["color"] == color}
        nts = {(r["seed"], r["nontarget"]) for r in ranking["controls"] if r["color"] == color}
        expected = {"baseline", "identity", "target_recolor", "random0", "random1", "random2"}
        expected.update(f"main_s{s}_f{f}" for s, f in mains)
        expected.update(f"nontarget_s{s}_f{f}" for s, f in nts)
        for gi, gid in enumerate(gids):
            require({name for c, g, name in table if c == color and g == gid} == expected, "Physical condition inventory")
            for j in range(3):
                random[ci, gi, j] = table[(color, gid, f"random{j}")][0]
            semantic[ci, gi] = table[(color, gid, "target_recolor")][0]
            for pi, panel in enumerate(PANELS):
                for si, seed in enumerate((1, 2, 3)):
                    for mi, method in enumerate(METHODS):
                        f = roles[(panel, seed, color, method)]
                        values, row = table[(color, gid, f"main_s{seed}_f{f}")]
                        e[ci, gi, pi, si, mi] = values
                        nt[ci, gi, pi, si, mi] = table[(color, gid, f"nontarget_s{seed}_f{controls[(color, seed, f)]}")][0]
                        changes = [row[f"prediction_q{q}"] != row[f"baseline_prediction_q{q}"] for q in range(3)]
                        flips[mi] += changes
                        any_change[mi] += any(changes)
                        can = row["baseline_prediction_q0"] != color
                        eligible[mi] += can
                        toward[mi] += can and row["prediction_q0"] == color
    predictions = {m: {"role_images": 2880, "question_prediction_changes": flips[i].tolist(),
                        "any_question_change": int(any_change[i]), "toward_target": int(toward[i]),
                        "baseline_can_transition": int(eligible[i])} for i, m in enumerate(METHODS)}
    return e, nt, predictions, random, semantic


def candidate_statistics(rows, ranking):
    lookup = {(r["color"], r["group_id"], r["condition"]): r for r in rows}
    controls = {(r["color"], r["seed"], r["feature"]): r["nontarget"] for r in ranking["controls"]}
    result = {}
    for (color, seed, feature), nt in sorted(controls.items()):
        chosen = sorted([r for r in rows if r["color"] == color and r["condition"] == f"main_s{seed}_f{feature}"], key=lambda r: r["group_id"])
        require(len(chosen) == 40, "Candidate scene inventory")
        paired = [lookup[(color, r["group_id"], f"nontarget_s{seed}_f{nt}")] for r in chosen]
        require(len({r["r_insert"] for r in chosen + paired}) == 1, "Candidate dose changed")
        e = np.array([[float(r[f"effect_q{q}"]) for q in range(3)] for r in chosen])
        n = np.array([[float(r[f"effect_q{q}"]) for q in range(3)] for r in paired])
        can = [r["baseline_prediction_q0"] != color for r in chosen]
        roles = [r for r in ranking["roles"] if r["color"] == color and r["seed"] == seed and r["feature"] == feature]
        result[f"{color}|{seed}|{feature}"] = {"color": color, "dictionary": seed, "feature": feature, "nontarget": nt,
            "r_insert": float(chosen[0]["r_insert"]), "scenes": 40, "mean_target_effect": float(e[:, 0].mean()),
            "toward_target_count": sum(c and r["prediction_q0"] == color for c, r in zip(can, chosen)),
            "baseline_can_transition_count": sum(can),
            "target_prediction_changes": sum(r["prediction_q0"] != r["baseline_prediction_q0"] for r in chosen),
            "other_color_abs_effect": float(np.abs(e[:, 1]).mean()), "own_shape_abs_effect": float(np.abs(e[:, 2]).mean()),
            "nontarget_mean_target_effect": float(n[:, 0].mean()),
            "nontarget_toward_target_count": sum(r["baseline_prediction_q0"] != color and r["prediction_q0"] == color for r in paired),
            "nontarget_target_prediction_changes": sum(r["prediction_q0"] != r["baseline_prediction_q0"] for r in paired),
            "nontarget_other_color_abs_effect": float(np.abs(n[:, 1]).mean()),
            "nontarget_own_shape_abs_effect": float(np.abs(n[:, 2]).mean()),
            **{f"uses_{m}": sum(r["method"] == m for r in roles) for m in METHODS}}
    return result


def compare(expected, actual, path="result"):
    if isinstance(expected, dict):
        require(isinstance(actual, dict), "Wrong mapping at " + path)
        for key, value in expected.items():
            require(key in actual, "Missing key " + path + "." + key)
            compare(value, actual[key], path + "." + key)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(expected) == len(actual), "List shape at " + path)
        for i, (a, b) in enumerate(zip(expected, actual)):
            compare(a, b, path + f"[{i}]")
    elif isinstance(expected, (int, float)):
        require(np.isfinite(actual) and abs(expected - actual) <= 1e-10, "Numeric mismatch " + path)
    else:
        require(expected == actual, "Value mismatch " + path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Output already exists")
    root = Path(__file__).resolve().parent
    verify_files(root)
    ranking = json.loads((root / "ranking.json").read_text(encoding="utf-8"))
    with (root / "conditions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    e, nt, predictions, random, semantic = effects_from_csv(rows, ranking)
    rng = np.random.Generator(np.random.PCG64(2026121719))
    indices = rng.integers(40, size=(10000, 6, 40), dtype=np.int64)
    measures = paired_metrics(e[..., 0])
    control = paired_metrics(nt[..., 0])
    actual = {"ranking": ranking_statistics(ranking),
              "main": {k: interval(v, indices) for k, v in measures.items()},
              "nontarget": {k: interval(v, indices) for k, v in control.items()},
              "primary_C_minus_A_W": interval(measures["W"][..., 2] - measures["W"][..., 0], indices),
              "other_color_abs_effect": interval(np.abs(e[..., 1]).mean(axis=(2, 3)), indices),
              "own_shape_abs_effect": interval(np.abs(e[..., 2]).mean(axis=(2, 3)), indices),
              "random_direction_mean_effects": interval(random.mean(axis=2), indices),
              "true_pixel_recolor_effects": interval(semantic, indices),
              "weighted_role_prediction_counts": predictions,
              "bootstrap_indices_sha256": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()}
    expected = json.loads((root / "expected.json").read_text(encoding="utf-8"))
    with (root / "candidates.csv").open(encoding="utf-8", newline="") as stream:
        candidate_rows = list(csv.DictReader(stream))
    require(len(candidate_rows) == 40, "Forty candidate rows")
    candidate_expected = {f"{r['color']}|{int(r['dictionary'])}|{int(r['feature'])}": {k: v if k == "color" else float(v) for k, v in r.items()} for r in candidate_rows}
    actual["candidates"] = candidate_statistics(rows, ranking)
    require(set(candidate_expected) == set(actual["candidates"]), "Candidate mapping")
    compare(candidate_expected, actual["candidates"], "candidates")
    compare(expected, actual)
    text = json.dumps(actual, ensure_ascii=False, indent=2, allow_nan=False)
    json.loads(text)
    args.output.mkdir(parents=True)
    with (args.output / "recalculated.json").open("x", encoding="utf-8") as stream:
        stream.write(text)
    lines = ["# P3 numerical recheck", "", "All supplied reference numbers matched within 1e-10.", "", "|Method|W|B|Mean target effect|", "|---|---:|---:|---:|"]
    for i, m in enumerate(METHODS):
        lines.append(f"|{m}|{actual['main']['W']['point'][i]:.6f}|{actual['main']['B']['point'][i]:.6f}|{actual['main']['mean_effect']['point'][i]:.6f}|")
    with (args.output / "summary.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print("P3 offline numerical verification passed")


if __name__ == "__main__":
    main()
