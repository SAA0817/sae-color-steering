"""E6 analysis of E5 shards (protocol sections 8-9). Pure numpy; no model needed.

An item is one edited object (scene_id, side) for one color, edit kind, magnitude and
direction. Each item has one effect per seed. Expected sign: -1 for Remove, +1 for Insert.
All intervals come from a percentile bootstrap over test scene groups (10,000 replicates).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

EXPECTED_SIGN = {"remove": -1.0, "insert": 1.0}
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261214
READOUTS = ("target", "other_side", "shape")


def collect(shards: list[dict], expected_seeds=(1, 2, 3)) -> dict:
    """Group shard rows into cells: (color, kind, magnitude, direction) ->
    {"items": [(scene_id, side)], "groups", "splits", "effects": {readout: (n, n_seeds)},
     "edit_norm", "tokens", "seeds"}.

    Checks: every expected seed has a shard for every color (a seed whose shard says the color
    is unmatched is dropped for that color and recorded), no duplicate rows, and every item
    present in all kept seeds (otherwise ValueError).
    """
    present = defaultdict(dict)                         # color -> seed -> matched
    by_cell = defaultdict(lambda: defaultdict(dict))   # cell -> item -> seed -> row
    for shard in shards:
        color, seed = shard["color"], shard["seed"]
        if seed in present[color]:
            raise ValueError(f"Duplicate shard for seed {seed}, color {color}")
        present[color][seed] = bool(shard.get("matched", True))
        if not present[color][seed]:
            continue
        for row in shard["rows"]:
            cell = (color, row["kind"], row["magnitude"], row["direction"])
            item = (row["scene_id"], row["side"])
            if seed in by_cell[cell][item]:
                raise ValueError(f"Duplicate row {cell} {item} seed {seed}")
            by_cell[cell][item][seed] = row
    for color, seeds in present.items():
        missing = set(expected_seeds) - set(seeds)
        if missing:
            raise ValueError(f"Color {color} has no shard for seeds {sorted(missing)}")
    cells = {}
    for cell, items in by_cell.items():
        seeds = sorted(s for s, matched in present[cell[0]].items() if matched)
        incomplete = [k for k, per_seed in items.items() if set(per_seed) != set(seeds)]
        if incomplete:
            raise ValueError(f"{cell}: {len(incomplete)} items missing a seed")
        keys = sorted(items)
        first = [items[k][seeds[0]] for k in keys]
        cells[cell] = {
            "seeds": seeds, "items": keys,
            "groups": [r["group_id"] for r in first], "splits": [r["split"] for r in first],
            "effects": {ro: np.array([[items[k][s]["effect"][ro] for s in seeds] for k in keys]) for ro in READOUTS},
            "edit_norm": np.array([[items[k][s].get("mean_norm", np.nan) for s in seeds] for k in keys]),
            "tokens": np.array([[items[k][s].get("tokens", -1) for s in seeds] for k in keys]),
        }
    return cells


def image_level(cell: dict) -> dict:
    """Average items that share an image (scene_id), so the unit is the image as in the protocol.

    Returns a cell-like dict with one row per image (effects averaged over its edited objects).
    """
    scenes = [scene_id for scene_id, _ in cell["items"]]
    order = sorted(set(scenes))
    index = {scene_id: i for i, scene_id in enumerate(order)}
    rows = np.array([index[s] for s in scenes])
    counts = np.bincount(rows, minlength=len(order))[:, None]

    def average(values):
        out = np.zeros((len(order), values.shape[1]))
        np.add.at(out, rows, values)
        return out / counts

    first = {scene_id: i for i, scene_id in reversed(list(enumerate(scenes)))}
    return {"seeds": cell["seeds"], "items": order, "objects_per_image": counts[:, 0].tolist(),
            "groups": [cell["groups"][first[s]] for s in order], "splits": [cell["splits"][first[s]] for s in order],
            "effects": {ro: average(v) for ro, v in cell["effects"].items()},
            "edit_norm": average(cell["edit_norm"]), "tokens": average(cell["tokens"])}


def stack(cells: list[dict]) -> dict:
    """Pool cells (e.g. the six colors) into one cell; groups keep clustering by scene group."""
    if len({tuple(c["seeds"]) for c in cells}) != 1:
        raise ValueError("Pooling needs the same seeds in every cell")
    return {"seeds": cells[0]["seeds"],
            "items": [i for c in cells for i in c["items"]],
            "groups": [g for c in cells for g in c["groups"]],
            "splits": [s for c in cells for s in c["splits"]],
            "effects": {ro: np.concatenate([c["effects"][ro] for c in cells]) for ro in READOUTS},
            "edit_norm": np.concatenate([c["edit_norm"] for c in cells]),
            "tokens": np.concatenate([c["tokens"] for c in cells])}


def h3_parts(target: dict, random: dict | None, nontarget: dict | None, sign: float):
    """The three H3 comparisons as functions of an index array, each the minimum over seeds of a
    signed per-seed mean difference (H3 needs every seed to pass):
      offtarget: sign*target - mean(|other_side|, |shape|)
      random:    sign*(target - random)
      nontarget: sign*(target - nontarget)
    Controls must cover the same items as the target."""
    t = target["effects"]["target"]
    off = (np.abs(target["effects"]["other_side"]) + np.abs(target["effects"]["shape"])) / 2
    parts = {"offtarget": lambda i: float(np.min(sign * t[i].mean(0) - off[i].mean(0)))}
    for name, control in (("random", random), ("nontarget", nontarget)):
        if control is None:
            continue
        if control["items"] != target["items"]:
            raise ValueError(f"{name} control does not cover the target's items")
        c = control["effects"]["target"]
        parts[name] = (lambda c: lambda i: float(np.min(sign * (t[i].mean(0) - c[i].mean(0)))))(c)
    return parts


def sign_agreement(effects: np.ndarray, sign: float) -> dict:
    """Fraction of items where all seeds have the expected sign, vs. the product of per-seed rates."""
    hits = np.sign(effects) == sign
    observed = float(hits.all(axis=1).mean())
    marginal = hits.mean(axis=0)
    baseline = float(np.prod(marginal))
    return {"observed": observed, "independence": baseline, "excess": observed - baseline,
            "per_seed_rate": marginal.tolist()}


def dispersion(effects: np.ndarray) -> float:
    """Between-seed SD of the item-mean effect divided by the absolute grand mean."""
    means = effects.mean(axis=0)
    grand = means.mean()
    return float(means.std(ddof=1) / abs(grand)) if grand != 0 and len(means) > 1 else float("nan")


def variance_components(effects: np.ndarray) -> dict:
    """Two-way additive model e = mu + alpha_seed + beta_item + eps without replication.
    Returns method-of-moments seed and item variance components (truncated at 0)."""
    n_items, n_seeds = effects.shape
    grand = effects.mean()
    seed_means, item_means = effects.mean(axis=0), effects.mean(axis=1)
    ms_seed = n_items * ((seed_means - grand) ** 2).sum() / (n_seeds - 1)
    ms_item = n_seeds * ((item_means - grand) ** 2).sum() / (n_items - 1)
    resid = effects - seed_means[None, :] - item_means[:, None] + grand
    ms_err = (resid ** 2).sum() / ((n_items - 1) * (n_seeds - 1))
    return {"seed": float(max(0.0, (ms_seed - ms_err) / n_items)),
            "item": float(max(0.0, (ms_item - ms_err) / n_seeds)), "residual": float(ms_err)}


def selectivity(target: dict, random: dict | None, sign: float) -> dict:
    """Per seed: signed target effect minus mean |off-target| effect, and target / random ratio."""
    t = sign * target["effects"]["target"].mean(axis=0)
    off = np.mean([np.abs(target["effects"][ro]).mean(axis=0) for ro in ("other_side", "shape")], axis=0)
    out = {"target_minus_offtarget": (t - off).tolist()}
    if random is not None:
        r = sign * random["effects"]["target"].mean(axis=0)
        out["target_over_random"] = (t / np.where(r == 0, np.nan, r)).tolist()
        out["target_minus_random"] = (t - r).tolist()
    return out


def bootstrap(groups: list[str], statistic, replicates: int = BOOTSTRAP_REPLICATES, seed: int = BOOTSTRAP_SEED):
    """Percentile bootstrap over groups. `statistic(index_array)` -> float, where index_array
    selects items (rows). Returns (estimate, low, high, replicate values)."""
    groups = np.asarray(groups)
    if len(groups) == 0:
        raise ValueError("bootstrap needs at least one item")
    unique = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    estimate = statistic(np.arange(len(groups)))
    values = np.empty(replicates)
    for b in range(replicates):
        draw = rng.choice(unique, size=len(unique), replace=True)
        values[b] = statistic(np.concatenate([members[g] for g in draw]))
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(estimate), float(low), float(high), values


def one_sided_p(values: np.ndarray) -> float:
    """Bootstrap p-value for H0: statistic <= 0 (share of replicates at or below 0, with +1 smoothing)."""
    values = values[np.isfinite(values)]
    return float((1 + (values <= 0).sum()) / (1 + len(values)))


def holm(pvalues: dict) -> dict:
    """Holm-adjusted p-values (monotone), keyed like the input."""
    order = sorted(pvalues, key=pvalues.get)
    m, running, out = len(order), 0.0, {}
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[key]))
        out[key] = running
    return out
