"""Independent complete-panel P3 selection replay. Python and NumPy only."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np

COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
PANELS = ["V1", "V2", "V3", "V4"]
METHODS = list("ABCDE")
FILES = {"replay.py", "README_zh.md", "reference.json"} | {f"data/{p}/seed{s}.npz" for p in PANELS for s in (1, 2, 3)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    manifest = json.loads((root / "SHA256SUMS.json").read_text(encoding="utf-8"))
    require(manifest["schema"] == "sae-p3-validation-replay-v1" and set(manifest["files"]) == FILES, "Fixed file inventory")
    for name in sorted(FILES):
        path = root / name
        require(path.is_file() and not path.is_symlink() and root.resolve() in path.resolve().parents, "Unsafe/missing file")
        require(sha(path) == manifest["files"][name], "File SHA " + name)


def exact_auc_all(scores, labels):
    """Twice Mann-Whitney U for every color and column, using exact integer tie ranks.

    Scores already contain original coverage-weighted object means. All object
    observations have unit weight in this complete-panel replay.
    """
    require(scores.ndim == 2 and scores.shape[1] == 4096 and np.isfinite(scores).all() and (scores >= 0).all(), "Score schema")
    y = np.array([COLORS.index(str(c)) for c in labels], dtype=np.int64)
    counts = np.bincount(y, minlength=6)
    require(np.all((counts > 0) & (counts < len(y))), "Missing class")
    output = np.empty((6, scores.shape[1]), dtype=np.int64)
    for feature in range(scores.shape[1]):
        order = np.argsort(scores[:, feature], kind="stable")
        values = scores[order, feature]
        starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
        ends = np.r_[starts[1:], len(values)]
        rank_twice = np.repeat(starts + ends + 1, ends - starts)
        sums = np.bincount(y[order], weights=rank_twice, minlength=6)
        require(np.array_equal(sums, sums.astype(np.int64)), "Noninteger tied ranks")
        output[:, feature] = sums.astype(np.int64) - counts * (counts + 1)
    denominator = 2 * counts * (len(y) - counts)
    return output, denominator


def grouped_sum(values, indices, n_groups):
    output = np.zeros((n_groups, values.shape[1]), dtype=np.float64)
    np.add.at(output, indices, values)
    return output


def select_panel(data, u, den):
    groups = sorted(set(data["groups"].tolist()))
    require(len(groups) == 40 and data["codes"].shape == (480, 4096), "Panel dimensions")
    index = np.array([groups.index(g) for g in data["groups"]])
    fire = np.stack([data[g + "_frequency_count"] for g in groups]).sum(axis=0)
    tokens = sum(int(data[g + "_n_tokens"]) for g in groups)
    frequency_ok = (100 * fire >= tokens) & (2 * fire <= tokens)
    scores = data["codes"].astype(float)
    result, diagnostic = {}, []
    for ci, color in enumerate(COLORS):
        ids = np.flatnonzero(frequency_ok & (5 * u[ci] >= 4 * den[ci]))
        require(len(ids) > 0, "No qualified candidate")
        pos = data["colors"] == color
        ss = scores[:, ids]
        weights = np.ones((1, 40), dtype=np.int64)
        pm = (weights @ grouped_sum(ss[pos], index[pos], 40))[0] / int(pos.sum())
        nm = (weights @ grouped_sum(ss[~pos], index[~pos], 40))[0] / int((~pos).sum())
        delta = pm - nm
        vp = (weights @ grouped_sum(ss[pos] ** 2, index[pos], 40))[0] / int(pos.sum()) - pm ** 2
        vn = (weights @ grouped_sum(ss[~pos] ** 2, index[~pos], 40))[0] / int((~pos).sum()) - nm ** 2
        require(vp.min() >= -1e-9 and vn.min() >= -1e-9, "Negative population variance")
        sd = np.sqrt((np.maximum(vp, 0) + np.maximum(vn, 0)) / 2)
        standardized = np.divide(delta, sd, out=np.zeros_like(delta), where=sd > 0)
        standardized[(sd == 0) & (delta > 0)] = np.inf
        standardized[(sd == 0) & (delta < 0)] = -np.inf
        sums = (weights @ np.stack([data[g + "_" + color + "_sum"][ids] for g in groups]))[0]
        counts = (weights @ np.stack([data[g + "_" + color + "_count"][ids] for g in groups]))[0]
        mu = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        num = u[ci, ids]
        top = int(num.max())
        near = np.flatnonzero(1000 * (top - num) <= den[ci])
        def winner(primary, secondary=None, subset=None):
            subset = np.arange(len(ids)) if subset is None else subset
            keys = (ids[subset], -primary[subset]) if secondary is None else (ids[subset], -secondary[subset], -primary[subset])
            return int(ids[subset[np.lexsort(keys)[0]]])
        result[color] = {"A": winner(num, mu), "B": winner(num, delta), "C": winner(delta),
                         "D": winner(standardized), "E": winner(mu, subset=near)}
        diagnostic.append({"color": color, "eligible_count": len(ids), "top_one": top == den[ci],
                           "top_set_size": int((num == top).sum()), "near_expands": len(near) > int((num == top).sum())})
    return result, diagnostic, fire, tokens


def run(root):
    verify(root)
    reference = json.loads((root / "reference.json").read_text(encoding="utf-8"))
    roles = reference["roles"]
    require(len(roles) == 360 and len({(r["panel"], r["seed"], r["color"], r["method"]) for r in roles}) == 360, "Role inventory")
    data_by_key, auc_by_key, den_by_key = {}, {}, {}
    choices, diagnostics = {}, []
    for panel in PANELS:
        for seed in (1, 2, 3):
            with np.load(root / f"data/{panel}/seed{seed}.npz", allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
            data_by_key[(panel, seed)] = data
            u, den = exact_auc_all(data["codes"], data["colors"])
            auc_by_key[(panel, seed)] = u
            den_by_key[(panel, seed)] = den
            selected, details, _, _ = select_panel(data, u, den)
            diagnostics.extend({"panel": panel, "seed": seed, **row} for row in details)
            for color in COLORS:
                for method in METHODS:
                    choices[(panel, seed, color, method)] = selected[color][method]
    differences = [r for r in roles if choices[(r["panel"], r["seed"], r["color"], r["method"])] != r["feature"]]
    require(not differences, "Full-sample winner mismatch " + repr(differences[:3]))
    agreement = {}
    for method in METHODS:
        pairs = [choices[(a, s, c, method)] == choices[(b, s, c, method)] for c in COLORS for s in (1, 2, 3) for a, b in itertools.combinations(PANELS, 2)]
        agreement[method] = {"same_ID_pairs": sum(pairs), "pairs": len(pairs)}
    transfer_errors = []
    for row in reference["transfer"]:
        role = roles[row["role_index"]]
        ci = COLORS.index(role["color"])
        key = (row["evaluation_panel"], role["seed"])
        observed = auc_by_key[key][ci, role["feature"]] / den_by_key[key][ci]
        transfer_errors.append(abs(observed - row["AUROC"]))
    require(len(transfer_errors) == 1080 and max(transfer_errors) <= 1e-15, "Transfer AUROC mismatch")
    controls = []
    for seed in (1, 2, 3):
        scores = np.concatenate([data_by_key[(p, seed)]["codes"] for p in PANELS])
        labels = np.concatenate([data_by_key[(p, seed)]["colors"] for p in PANELS])
        u, den = exact_auc_all(scores, labels)
        safe = np.all(5 * u < 3 * den[:, None], axis=0)
        fire = np.zeros(4096, dtype=np.int64)
        for panel in PANELS:
            d = data_by_key[(panel, seed)]
            for g in sorted(set(d["groups"].tolist())):
                fire += d[g + "_frequency_count"]
        for row in reference["controls"]:
            if row["seed"] != seed:
                continue
            target = row["feature"]
            candidates = np.flatnonzero(safe & (5 * np.abs(fire - fire[target]) <= fire[target]))
            candidates = candidates[candidates != target]
            require(len(candidates) > 0, "No non-target")
            order = np.lexsort((candidates, np.abs(fire[candidates] - fire[target])))
            nt = int(candidates[order[0]])
            require(nt == row["nontarget"], "Matched non-target mismatch")
            controls.append({**row, "replayed_nontarget": nt})
    require(len(controls) == 40, "Forty control matches")
    counts = np.array([r["eligible_count"] for r in diagnostics])
    sizes = np.array([r["top_set_size"] for r in diagnostics])
    tie = {"eligible_count_range": [int(counts.min()), int(counts.max())], "eligible_count_median": float(np.median(counts)),
           "top_AUROC_exactly_one": sum(r["top_one"] for r in diagnostics), "exact_tied_top_cells": int((sizes > 1).sum()),
           "top_set_size_range": [int(sizes.min()), int(sizes.max())], "top_set_size_median": float(np.median(sizes)),
           "E_near_expansion_cells": sum(r["near_expands"] for r in diagnostics)}
    for key, value in tie.items():
        require(value == reference["tie_summary"][key], "Tie diagnostic differs " + key)
    text = ",".join(str(choices[(p, s, c, m)]) for p in PANELS for s in (1, 2, 3) for c in COLORS for m in METHODS)
    return {"status": "all_complete_panel_choices_reproduced", "choices": 360, "choices_UTF8_SHA256": hashlib.sha256(text.encode()).hexdigest(),
            "cross_panel_agreement": agreement, "transfer_comparisons": 1080, "transfer_AUROC_max_abs_error": max(transfer_errors),
            "nontarget_matches": controls, "ties": tie, "scope": "No bootstrap or split reranking, no neural inference, no effects inputs."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Output already exists")
    start = time.perf_counter()
    result = run(Path(__file__).resolve().parent)
    result["seconds"] = time.perf_counter() - start
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=lambda x: x.item() if isinstance(x, np.generic) else x)
    json.loads(text)
    args.output.mkdir(parents=True)
    with (args.output / "replayed.json").open("x", encoding="utf-8") as stream:
        stream.write(text)
    with (args.output / "summary.md").open("x", encoding="utf-8") as stream:
        stream.write("# P3 validation replay\n\n360 winners, 1080 transfer AUROCs and 40 non-target matches reproduced. No model inference or effect analysis.\n")
    print(json.dumps({"status": result["status"], "seconds": result["seconds"], "choices_SHA256": result["choices_UTF8_SHA256"], "output_SHA256": sha(args.output / "replayed.json")}))


if __name__ == "__main__":
    main()
