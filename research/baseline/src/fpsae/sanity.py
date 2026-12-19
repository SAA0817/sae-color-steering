"""E3 intervention-pipeline sanity checks on the validation split (experiment plan E3).

Pure helpers here; modal_app.sanity runs them through the real model. Nothing reads test splits.

Checks, on the base image of every validation group, editing the group's edited side:
1. identity: residual-preserving identity edit (hook active, zero delta) reproduces the
   no-edit color margins up to BF16 tolerance;
2. reconstruction-only (SAE seed 1) differs from identity (the hook writes what it should);
3. raw-color positive control: add the unit raw color direction for an absent color c'
   (validation mean object vector for c' minus the mean for other colors) on the target
   object's tokens, at the matched Insert norm r_c' and at 4 r_c'. The target side's margin
   for c' should rise;
4. hook location: the same edit on the other object's tokens should move the target side's
   margin less than the edit on the target object.
"""
from __future__ import annotations

import numpy as np

from .matching import COLORS, object_codes

INSERT_COLOR_SEED = 20261202
POSITIVE_CONTROL_MULTIPLIERS = (1.0, 4.0)


def raw_color_directions(objects_vectors: list[tuple[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Unit vector per color: mean object vector of that color minus mean over other colors."""
    colors = np.array([c for c, _ in objects_vectors])
    vectors = np.stack([v for _, v in objects_vectors]).astype(np.float64)
    out = {}
    for color in COLORS:
        positive = colors == color
        if not positive.any() or positive.all():
            raise ValueError(f"Need objects with and without {color}")
        direction = vectors[positive].mean(0) - vectors[~positive].mean(0)
        out[color] = direction / np.linalg.norm(direction)
    return out


def object_vectors(tokens: np.ndarray, coverage: np.ndarray, objects: list[dict]) -> list[tuple[str, np.ndarray]]:
    """Coverage-weighted mean residual per object, tagged with its color."""
    means = object_codes(tokens, coverage)
    return [(obj["color"], means[side]) for side, obj in enumerate(objects)]


def absent_color(objects: list[dict], index: int) -> str:
    """Deterministic color shown by neither object, for the Insert-style positive control."""
    present = {obj["color"] for obj in objects}
    choices = [c for c in COLORS if c not in present]
    rng = np.random.default_rng([INSERT_COLOR_SEED, index])
    return choices[int(rng.integers(len(choices)))]


def summarize(rows: list[dict]) -> dict:
    """Aggregate per-image rows from modal_app.sanity."""
    def stats(values):
        values = np.asarray(values, dtype=np.float64)
        return {"n": int(len(values)), "mean": float(values.mean()), "median": float(np.median(values)),
                "frac_positive": float((values > 0).mean()), "min": float(values.min()), "max": float(values.max())}

    out = {"identity_max_abs_margin_diff": float(max(r["identity_max_abs_diff"] for r in rows)),
           "recon_mean_abs_margin_change": float(np.mean([abs(r["recon_delta"]) for r in rows]))}
    for multiplier in POSITIVE_CONTROL_MULTIPLIERS:
        key = f"x{multiplier:g}"
        target = [r["positive"][key]["target"] for r in rows]
        other = [r["positive"][key]["other_location"] for r in rows]
        out[f"positive_{key}"] = {
            "target_tokens": stats(target), "other_object_tokens": stats(other),
            "frac_target_gt_other": float(np.mean(np.asarray(target) > np.asarray(other))),
        }
    return out
