"""E5 core interventions on the test splits (protocol sections 6-8, amendment A1).

This module only plans edits; modal_app.interventions executes them through the real model.
It is the only code path that reads test groups, and it does so only from a matching.json
whose hash equals the frozen one (checked by the caller).

Per seed s and color c (matched in s):
  Remove  on every test object with color c                       (z_i -> 0)
  Insert  on a fixed sample of test objects without c, one per    (z_i -> mu_c,s)
          sampled image, as many as there are Remove objects for c
Each at two magnitudes (natural; matched norm r_c per edit type) and three directions
(target feature; random direction with the target edit's per-token norms; non-target
feature column with the same per-token norms). The Insert sample depends only on the test
manifest and color, so it is identical across seeds.

Readouts per edit: color question about the edited side (margin of c, primary), color
question about the other side (margin of its true color), shape question about the edited
side (margin of its true shape). Effect = margin(edit) - margin(no edit).
"""
from __future__ import annotations

import numpy as np

from .matching import COLORS, KNOWN_SPLITS, SCENES_PER_GROUP

TEST_SPLITS = ("test_iid", "test_composition")
EXPECTED_TEST_GROUPS = 40
INSERT_SAMPLE_SEED = 20261203
MAGNITUDES = ("natural", "matched")
DIRECTIONS = ("target", "random", "nontarget")


def test_scenes(manifest: dict, expected_groups: int = EXPECTED_TEST_GROUPS) -> list[tuple[dict, dict]]:
    """[(group, scene)] for the test splits, after checking the manifest."""
    unknown = {g["split"] for g in manifest["groups"]} - set(KNOWN_SPLITS)
    if unknown:
        raise ValueError(f"Manifest has unknown splits {sorted(unknown)}")
    groups = [g for g in manifest["groups"] if g["split"] in TEST_SPLITS]
    if len(groups) != expected_groups:
        raise ValueError(f"Expected {expected_groups} test groups, manifest has {len(groups)}")
    out = []
    for group in groups:
        variants = [scene["variant"] for scene in group["scenes"]]
        if len(variants) != SCENES_PER_GROUP or len(set(variants)) != SCENES_PER_GROUP:
            raise ValueError(f"Group {group['group_id']} has scenes {variants}")
        out.extend((group, scene) for scene in group["scenes"])
    return out


def edit_targets(scenes: list[tuple[dict, dict]], color: str) -> dict[str, list[tuple[str, int]]]:
    """Objects to edit for one color: {"remove": [(scene_id, side)], "insert": [(scene_id, side)]}."""
    remove = [(scene["scene_id"], side) for _, scene in scenes
              for side, obj in enumerate(scene["objects"]) if obj["color"] == color]
    # One candidate object per image: images where some object lacks c; pick the side at random.
    rng = np.random.default_rng([INSERT_SAMPLE_SEED, COLORS.index(color)])
    candidates = []
    for _, scene in scenes:
        sides = [side for side, obj in enumerate(scene["objects"]) if obj["color"] != color]
        if sides:
            candidates.append((scene["scene_id"], sides[int(rng.integers(len(sides)))]))
    chosen = rng.choice(len(candidates), size=min(len(remove), len(candidates)), replace=False)
    insert = [candidates[i] for i in sorted(chosen)]
    return {"remove": remove, "insert": insert}


def edit_conditions(matching: dict, seed: int, color: str) -> list[dict]:
    """The 12 (kind x magnitude x direction) conditions for one seed and color, or [] if unmatched.

    Each dict holds what EditSpec needs except the mask: kind, feature, value, norm,
    nontarget, and `random` (True for the random-direction control, which takes the target
    edit as its reference).
    """
    row = matching["per_seed"][str(seed)]["colors"][color]
    if not row["matched"]:
        return []
    r = matching["summary"][color]["matched_norm_r"]
    out = []
    for kind in ("remove", "insert"):
        for magnitude in MAGNITUDES:
            for direction in DIRECTIONS:
                if direction == "nontarget" and row.get("nontarget") is None:
                    continue
                out.append({
                    "kind": kind, "magnitude": magnitude, "direction": direction, "color": color,
                    "feature": row["feature"],
                    "value": row["mu_active"] if kind == "insert" else None,
                    "norm": r[kind] if magnitude == "matched" else None,
                    "nontarget": row["nontarget"] if direction == "nontarget" else None,
                    "random": direction == "random",
                })
    return out
