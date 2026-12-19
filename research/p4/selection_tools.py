"""Prepared pure-CPU ranking helpers copied from frozen P3 definitions.
No extraction, data generation, cloud import or effect lookup is performed here.
"""
import numpy as np
from selection import frozen_rules
METHODS=list("ABCDE")

def require(ok, message):
    if not ok:
        raise ValueError(message)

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
