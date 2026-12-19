"""Concept-feature matching on the matching set (validation split only), protocol section 6.

For every object o in a matching-set image, the object code is the coverage-weighted mean
    z_bar_o = sum_t a_ot z_t / sum_t a_ot,
with a_ot the renderer's coverage of merged token t. For color c, feature i is scored by the
AUROC of z_bar_o[i] for objects with color c against all other objects, among features that
fire on 1-50% of object tokens (coverage >= 0.5). The top feature is matched if its AUROC is
at least 0.80. Ties: larger mean positive activation, then lower index.

Everything here reads only groups whose split is in MATCHING_SPLITS; `scenes_for_split`
raises if asked for anything else.
"""
from __future__ import annotations

import numpy as np

COLORS = ("red", "blue", "green", "yellow", "purple", "orange")
MATCHING_SPLITS = ("validation",)
AUROC_THRESHOLD = 0.80
FREQ_MIN, FREQ_MAX = 0.01, 0.50
TOKEN_COVERAGE = 0.5
NONTARGET_FREQ_TOLERANCE = 0.20
NONTARGET_MAX_AUROC = 0.60
RANDOM_DIRECTION_SEED = 20261201


KNOWN_SPLITS = ("train", "validation", "test_iid", "test_composition")
EXPECTED_MATCHING_GROUPS = 40      # 200 groups x 20% validation (protocol section 3)
SCENES_PER_GROUP = 6


def scenes_for_split(manifest: dict, splits=MATCHING_SPLITS, expected_groups: int = EXPECTED_MATCHING_GROUPS):
    """Return [(group, scene)] for the matching splits only, after checking the manifest.

    Raises if asked for any other split, if a group has an unknown split, if the number of
    matching groups differs from `expected_groups`, or if a matching group lacks scenes.
    """
    if tuple(splits) != MATCHING_SPLITS:
        raise ValueError(f"Matching may only read {MATCHING_SPLITS}, got {splits}")
    unknown = {g["split"] for g in manifest["groups"]} - set(KNOWN_SPLITS)
    if unknown:
        raise ValueError(f"Manifest has unknown splits {sorted(unknown)}")
    groups = [g for g in manifest["groups"] if g["split"] in splits]
    if len(groups) != expected_groups:
        raise ValueError(f"Expected {expected_groups} groups in {splits}, manifest has {len(groups)}")
    out = []
    for group in groups:
        variants = [scene["variant"] for scene in group["scenes"]]
        if len(variants) != SCENES_PER_GROUP or len(set(variants)) != SCENES_PER_GROUP:
            raise ValueError(f"Group {group['group_id']} has scenes {variants}")
        out.extend((group, scene) for scene in group["scenes"])
    return out


def load_matching_scene(load_scene, collection, group: dict, scene: dict, layer: int) -> dict:
    """Path-level guard: load one scene's activations only if its group is in a matching split."""
    if group["split"] not in MATCHING_SPLITS:
        raise PermissionError(f"Matching may not read {group['group_id']} (split {group['split']})")
    return load_scene(collection, group["group_id"], scene["variant"], layer)


def object_codes(z: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    """Coverage-weighted mean code per object: (2, width) from z (n_tokens, width), coverage (2, n_tokens)."""
    totals = coverage.sum(axis=1, keepdims=True)
    if not np.all(totals > 0):
        raise ValueError("Every object needs positive total coverage")
    weights = coverage / totals
    return weights @ z


def _average_ranks(scores: np.ndarray) -> np.ndarray:
    """Column-wise 1-based ranks with ties given their average rank (as scipy's rankdata)."""
    n = scores.shape[0]
    order = np.argsort(scores, axis=0, kind="stable")
    sorted_scores = np.take_along_axis(scores, order, axis=0)
    ranks = np.empty_like(scores, dtype=np.float64)
    for j in range(scores.shape[1]):
        col = sorted_scores[:, j]
        starts = np.flatnonzero(np.r_[True, col[1:] != col[:-1]])
        ends = np.r_[starts[1:], n]
        avg = (starts + ends + 1) / 2.0          # mean of 1-based ranks starts+1 .. ends
        ranks[order[:, j], j] = np.repeat(avg, ends - starts)
    return ranks


def auroc_columns(scores: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """AUROC of each column of scores (n_objects, width) for the boolean labels; ties averaged."""
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs both positive and negative objects")
    ranks = _average_ranks(np.asarray(scores, dtype=np.float64))
    return (ranks[positive].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


class Accumulator:
    """Collect per-object codes and token firing statistics scene by scene for one SAE."""

    def __init__(self, width: int):
        self.width = width
        self.codes, self.colors = [], []
        self.fire_counts = np.zeros(width, dtype=np.int64)
        self.n_object_tokens = 0
        self.pos_active_sum = {c: np.zeros(width) for c in COLORS}
        self.pos_active_count = {c: np.zeros(width, dtype=np.int64) for c in COLORS}

    def add(self, z: np.ndarray, coverage: np.ndarray, objects: list[dict]) -> None:
        self.codes.append(object_codes(z, coverage))
        for side, obj in enumerate(objects):
            tokens = z[coverage[side] >= TOKEN_COVERAGE]
            active = tokens > 0
            self.fire_counts += active.sum(axis=0)
            self.n_object_tokens += len(tokens)
            self.pos_active_sum[obj["color"]] += np.where(active, tokens, 0).sum(axis=0)
            self.pos_active_count[obj["color"]] += active.sum(axis=0)
            self.colors.append(obj["color"])

    def finish(self) -> dict:
        codes = np.concatenate(self.codes, axis=0)
        colors = np.array(self.colors)
        frequency = self.fire_counts / max(self.n_object_tokens, 1)
        aurocs = {c: auroc_columns(codes, colors == c) for c in COLORS}
        return {"codes": codes, "colors": colors, "frequency": frequency, "aurocs": aurocs,
                "pos_active_sum": self.pos_active_sum, "pos_active_count": self.pos_active_count}


def match_color(stats: dict, color: str) -> dict:
    """Apply the frozen matching rule for one color."""
    frequency, auroc = stats["frequency"], stats["aurocs"][color]
    eligible = (frequency >= FREQ_MIN) & (frequency <= FREQ_MAX)
    if not eligible.any():
        return {"color": color, "matched": False, "reason": "no feature in frequency range"}
    count = stats["pos_active_count"][color]
    mean_pos = np.divide(stats["pos_active_sum"][color], count, out=np.zeros_like(frequency), where=count > 0)
    candidates = np.flatnonzero(eligible)
    order = sorted(candidates, key=lambda i: (-auroc[i], -mean_pos[i], i))
    best = int(order[0])
    result = {"color": color, "feature": best, "auroc": float(auroc[best]),
              "frequency": float(frequency[best]), "mu_active": float(mean_pos[best]),
              "runner_up": int(order[1]) if len(order) > 1 else None,
              "runner_up_auroc": float(auroc[order[1]]) if len(order) > 1 else None}
    result["matched"] = result["auroc"] >= AUROC_THRESHOLD
    if not result["matched"]:
        result["reason"] = f"top AUROC {result['auroc']:.3f} < {AUROC_THRESHOLD}"
    return result


def nontarget_feature(stats: dict, target: int) -> int | None:
    """Feature with frequency within +-20% of the target's and AUROC < 0.6 for every color."""
    frequency = stats["frequency"]
    low, high = frequency[target] * (1 - NONTARGET_FREQ_TOLERANCE), frequency[target] * (1 + NONTARGET_FREQ_TOLERANCE)
    max_auroc = np.max(np.stack([stats["aurocs"][c] for c in COLORS]), axis=0)
    ok = (frequency >= low) & (frequency <= high) & (max_auroc < NONTARGET_MAX_AUROC)
    ok[target] = False
    if not ok.any():
        return None
    candidates = np.flatnonzero(ok)
    return int(min(candidates, key=lambda i: (abs(frequency[i] - frequency[target]), i)))


def natural_edit_norms(z: np.ndarray, coverage: np.ndarray, objects: list[dict], rows: dict,
                       scale: float, remove: dict, insert: dict) -> None:
    """Append one scene's natural per-token edit norms to `remove`/`insert` (lists per color).

    Remove (z_i -> 0): s * z_i on active tokens (coverage >= 0.5) of objects with color c.
    Insert (z_i -> mu_c): s * |mu_c - z_i| on tokens (coverage >= 0.5) of objects without c,
    where mu_c = rows[c]["mu_active"], the mean over active positive tokens. Unmatched colors
    are skipped.
    """
    for side, obj in enumerate(objects):
        on_object = coverage[side] >= TOKEN_COVERAGE
        for color, row in rows.items():
            if not row["matched"]:
                continue
            values = z[on_object, row["feature"]]
            if obj["color"] == color:
                remove[color].extend((scale * values[values > 0]).tolist())
            else:
                change = np.abs(row["mu_active"] - values)
                insert[color].extend((scale * change[change > 0]).tolist())


def random_direction(d: int, color: str) -> np.ndarray:
    """Unit vector shared by all seeds for this color's random-direction control."""
    rng = np.random.default_rng([RANDOM_DIRECTION_SEED, COLORS.index(color)])
    v = rng.standard_normal(d)
    return v / np.linalg.norm(v)


def decoder_cosines(columns: dict[int, np.ndarray]) -> dict[str, float]:
    """Pairwise cosines between matched decoder columns of different seeds (descriptive only)."""
    seeds = sorted(columns)
    out = {}
    for a in range(len(seeds)):
        for b in range(a + 1, len(seeds)):
            u, v = columns[seeds[a]], columns[seeds[b]]
            out[f"{seeds[a]}-{seeds[b]}"] = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    return out
