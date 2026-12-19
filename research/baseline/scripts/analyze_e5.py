"""E6: analyze E5 shards and write results JSON plus a Markdown summary (protocol sections 8-9).

    python scripts/analyze_e5.py shards --out check-output/e5

Unit of analysis: the test image (effects of several edited objects in one image are averaged
first), resampled by scene group. Object-level numbers are reported as a sensitivity check.

Confirmatory, Holm across the six colors within each edit x magnitude:
  H1  all-seed expected-sign rate minus the product of per-seed rates (> 0)
  H3  three parts, each the minimum over seeds of a signed difference (> 0): target vs
      off-target readouts, vs random direction, vs non-target feature. H3 holds for a color
      only if all three parts do.
Descriptive with intervals: H2 dispersion at matched norm; H4 natural minus matched dispersion
(paired bootstrap); variance components; pooled over colors; per split.
Bootstrap p-values are share-of-replicates <= 0 with +1 smoothing; their floor is 1/(B+1), and
they are a resampling summary for a discrete statistic, not an exact test.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fpsae import analysis as A  # noqa: E402
from fpsae.matching import COLORS  # noqa: E402

KINDS, MAGNITUDES = ("remove", "insert"), ("natural", "matched")


def load(directory: Path):
    shards, controls = [], []
    for path in sorted(directory.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        (controls if path.name == "controls.json" else shards).append(data)
    if not shards:
        raise SystemExit(f"No shards under {directory}")
    return shards, controls


def boot(groups, fn, replicates):
    est, lo, hi, vals = A.bootstrap(groups, fn, replicates)
    return {"estimate": est, "ci95": [lo, hi], "p_one_sided": A.one_sided_p(vals)}, vals


def describe(t, r, n, sign, replicates, with_tests=True):
    """Statistics for one target cell (image level) with its random (r) and non-target (n) cells."""
    e = t["effects"]["target"]
    out = {"n_units": len(t["items"]), "mean_effect_per_seed": e.mean(0).tolist(),
           "sign_agreement": A.sign_agreement(e, sign), "variance_components": A.variance_components(e),
           "offtarget_mean_abs_per_seed": {ro: np.abs(t["effects"][ro]).mean(0).tolist()
                                           for ro in ("other_side", "shape")},
           "mean_edit_norm_per_seed": np.nanmean(t["edit_norm"], 0).tolist(),
           "mean_edited_tokens_per_seed": t["tokens"].mean(0).tolist()}
    if r is not None:
        out["random_mean_effect_per_seed"] = r["effects"]["target"].mean(0).tolist()
    if n is not None:
        out["nontarget_mean_effect_per_seed"] = n["effects"]["target"].mean(0).tolist()
    out["dispersion"], _ = boot(t["groups"], lambda i: A.dispersion(e[i]), replicates)
    if with_tests:
        out["h1_excess"], _ = boot(t["groups"], lambda i: A.sign_agreement(e[i], sign)["excess"], replicates)
        out["h3"] = {name: boot(t["groups"], fn, replicates)[0]
                     for name, fn in A.h3_parts(t, r, n, sign).items()}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shards", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports/e5_results"))
    parser.add_argument("--replicates", type=int, default=A.BOOTSTRAP_REPLICATES)
    args = parser.parse_args()
    B = args.replicates
    shards, controls = load(args.shards)
    cells = A.collect(shards)
    images = {k: A.image_level(v) for k, v in cells.items()}
    res = {"unit": "image (objects in one image averaged), resampled by scene group",
           "bootstrap": {"replicates": B, "seed": A.BOOTSTRAP_SEED, "p_floor": 1 / (B + 1)},
           "cells": {}, "h4": {}, "pooled": {}, "holm": {}, "holm_all24": {}, "controls": {}}
    pvals = {}
    for kind in KINDS:
        sign = A.EXPECTED_SIGN[kind]
        for mag in MAGNITUDES:
            pooled_t, pooled_r, pooled_n = [], [], []
            for color in COLORS:
                key = (color, kind, mag)
                t = images.get((*key, "target"))
                if t is None:
                    continue
                r, n = images.get((*key, "random")), images.get((*key, "nontarget"))
                rep = describe(t, r, n, sign, B)
                obj = cells[(*key, "target")]
                zero = (obj["tokens"] == 0)
                keep = ~zero.any(1)
                rep["object_level"] = {
                    "n_objects": len(obj["items"]),
                    "sign_agreement": A.sign_agreement(obj["effects"]["target"], sign),
                    "dispersion": A.dispersion(obj["effects"]["target"]),
                    "zero_token_edits_per_seed": zero.sum(0).tolist(),
                    "sign_agreement_without_zero_token": A.sign_agreement(obj["effects"]["target"][keep], sign)
                    if keep.any() else None}
                rep["by_split"] = {}
                for split in sorted(set(t["splits"])):
                    idx = np.array([s == split for s in t["splits"]])
                    sub = {k2: (np.asarray(v)[idx] if k2 in ("groups", "splits") else v) for k2, v in t.items()}
                    e = t["effects"]["target"][idx]
                    rep["by_split"][split] = {
                        "n_units": int(idx.sum()), "mean_effect_per_seed": e.mean(0).tolist(),
                        "sign_agreement": A.sign_agreement(e, sign),
                        "dispersion": boot(list(sub["groups"]), lambda i, e=e: A.dispersion(e[i]), B)[0]}
                res["cells"]["/".join(key)] = rep
                for part in ("h1_excess",):
                    pvals.setdefault(("H1", kind, mag), {})[color] = rep[part]["p_one_sided"]
                for part, v in rep["h3"].items():
                    pvals.setdefault((f"H3_{part}", kind, mag), {})[color] = v["p_one_sided"]
                pooled_t.append(t); pooled_r.append(r); pooled_n.append(n)
            if pooled_t:
                P = A.stack(pooled_t)
                R = A.stack(pooled_r) if all(x is not None for x in pooled_r) else None
                N = A.stack(pooled_n) if all(x is not None for x in pooled_n) else None
                res["pooled"][f"{kind}/{mag}"] = describe(P, R, N, sign, B)
        # H4: paired natural - matched dispersion per color
        for color in COLORS:
            a, b = images.get((color, kind, "natural", "target")), images.get((color, kind, "matched", "target"))
            if a is None or b is None or a["items"] != b["items"]:
                continue
            ea, eb = a["effects"]["target"], b["effects"]["target"]
            res["h4"][f"{color}/{kind}"] = boot(a["groups"], lambda i: A.dispersion(ea[i]) - A.dispersion(eb[i]), B)[0]
    for (hyp, kind, mag), ps in pvals.items():
        res["holm"].setdefault(f"{kind}/{mag}", {})[hyp] = A.holm(ps)
    for hyp in sorted({h for h, _, _ in pvals}):
        flat = {f"{c}/{k}/{m}": p for (h, k, m), ps in pvals.items() if h == hyp for c, p in ps.items()}
        res["holm_all24"][hyp] = A.holm(flat)
    for c in controls:
        for kind in ("identity", "recon"):
            vals = np.array([r["effect"][ro] for r in c["rows"] if r["kind"] == kind for ro in A.READOUTS])
            tgt = np.array([r["effect"]["target"] for r in c["rows"] if r["kind"] == kind])
            res["controls"][f"seed{c['seed']}/{kind}"] = {
                "n_objects": int(len(tgt)), "target_mean": float(tgt.mean()), "target_mean_abs": float(np.abs(tgt).mean()),
                "all_readouts_max_abs": float(np.abs(vals).max())}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (args.out / "summary.md").write_text(summary(res), encoding="utf-8")
    print(summary(res))


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def summary(res):
    f3 = lambda xs: " / ".join(f"{x:+.2f}" for x in xs)
    lines = [f"Unit: {res['unit']}. Bootstrap B = {res['bootstrap']['replicates']}; "
             f"p-values below 0.001 are at the bootstrap resolution.", ""]
    for mag in ("matched", "natural"):
        lines += [f"## Target effects, {mag} norm" + (" (H2)" if mag == "matched" else ""), "",
                  "| color/edit | n img | mean s1/s2/s3 | all-seed sign (indep.) | H1 Holm p | dispersion [95% CI] | var seed / image | random s1/s2/s3 | non-target s1/s2/s3 | edited tokens s1/s2/s3 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for name, r in res["cells"].items():
            color, kind, m = name.split("/")
            if m != mag:
                continue
            h = res["holm"][f"{kind}/{m}"]
            sa, d, vc = r["sign_agreement"], r["dispersion"], r["variance_components"]
            lines.append(f"| {color}/{kind} | {r['n_units']} | {f3(r['mean_effect_per_seed'])} | {sa['observed']:.2f} ({sa['independence']:.2f}) | "
                         f"{fmt_p(h['H1'][color])} | {d['estimate']:.2f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}] | "
                         f"{vc['seed']:.3f} / {vc['item']:.3f} | {f3(r.get('random_mean_effect_per_seed', []))} | "
                         f"{f3(r.get('nontarget_mean_effect_per_seed', []))} | "
                         f"{' / '.join(f'{x:.1f}' for x in r['mean_edited_tokens_per_seed'])} |")
        lines.append("")
    lines += ["## H3 (min over seeds of signed difference; Holm across colors within edit x magnitude)", "",
              "| color/edit/magnitude | vs off-target: est (Holm p) | vs random | vs non-target | H3 holds |", "| --- | --- | --- | --- | --- |"]
    for name, r in res["cells"].items():
        color, kind, m = name.split("/")
        h = res["holm"][f"{kind}/{m}"]
        cells, ok = [], True
        for part in ("offtarget", "random", "nontarget"):
            if part not in r["h3"]:
                cells.append("n/a"); ok = False; continue
            p = h[f"H3_{part}"][color]
            ok &= p < 0.05
            cells.append(f"{r['h3'][part]['estimate']:+.3f} ({fmt_p(p)})")
        lines.append(f"| {name} | {' | '.join(cells)} | {'yes' if ok else 'no'} |")
    lines += ["", "## H4: dispersion natural minus matched (paired bootstrap)", "", "| color/edit | difference [95% CI] |", "| --- | --- |"]
    for name, v in res["h4"].items():
        lines.append(f"| {name} | {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] |")
    lines += ["", "## Pooled over colors (image level)", "", "| edit/magnitude | n | mean s1/s2/s3 | all-seed sign (indep.) | dispersion [95% CI] | H3 off-target / random / non-target est |", "| --- | --- | --- | --- | --- | --- |"]
    for name, r in res["pooled"].items():
        sa, d = r["sign_agreement"], r["dispersion"]
        h3 = " / ".join(f"{r['h3'][p]['estimate']:+.3f}" for p in ("offtarget", "random", "nontarget") if p in r["h3"])
        lines.append(f"| {name} | {r['n_units']} | {f3(r['mean_effect_per_seed'])} | {sa['observed']:.2f} ({sa['independence']:.2f}) | "
                     f"{d['estimate']:.2f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}] | {h3} |")
    lines += ["", "## Controls", "", "| seed/control | n objects | target mean | target mean abs | max abs (all readouts) |", "| --- | --- | --- | --- | --- |"]
    for name, c in res["controls"].items():
        lines.append(f"| {name} | {c['n_objects']} | {c['target_mean']:+.4f} | {c['target_mean_abs']:.4f} | {c['all_readouts_max_abs']:.4f} |")
    lines += ["", "## Zero-token edits (Remove on objects where the seed's feature is inactive; object level)", "",
              "| color/edit/magnitude | zero-token s1/s2/s3 | all-seed sign with / without them |", "| --- | --- | --- |"]
    for name, r in res["cells"].items():
        o = r["object_level"]
        if any(o["zero_token_edits_per_seed"]):
            w = o["sign_agreement_without_zero_token"]
            lines.append(f"| {name} | {' / '.join(map(str, o['zero_token_edits_per_seed']))} | "
                         f"{o['sign_agreement']['observed']:.2f} / {w['observed']:.2f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
