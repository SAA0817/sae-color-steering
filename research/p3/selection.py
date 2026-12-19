"""Pure CPU adapter for frozen A-E rules. No data generation or cloud imports."""
import hashlib
import importlib.util
from pathlib import Path
import numpy as np

ARCHIVE_SHA = "b5ed4d7b6f0024ef72dcb10eb1633d60a49679555ab7562507f563716980260d"


def frozen_rules():
    path = Path(__file__).resolve().parents[1] / "rank_rules/probe.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Frozen ranking implementation changed")
    spec = importlib.util.spec_from_file_location("frozen_rank_rules", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def weighted_auc_numerators(scores, positive, object_weights):
    """Exact twice-U counts, with integer multiplicities and half-credit ties."""
    output = np.empty(scores.shape[1], dtype=np.int64)
    for feature in range(scores.shape[1]):
        order = np.argsort(scores[:, feature], kind="stable")
        values = scores[order, feature]
        boundaries = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
        p = np.add.reduceat(object_weights[order] * positive[order], boundaries)
        n = np.add.reduceat(object_weights[order] * ~positive[order], boundaries)
        prior = np.cumsum(n) - n
        output[feature] = np.sum(p * (2 * prior + n), dtype=np.int64)
    return output


def select(scores, positive, object_groups, group_weights, fire_counts,
           token_counts, positive_active_sum, positive_active_count):
    """Return five winners for one color and arbitrary group count.

    Object codes include zeros and use original coverage-weighted pooling.
    Token statistics use the original coverage >= .5 object region.
    All features enter this function without a full-sample eligibility filter.
    """
    rules = frozen_rules()
    scores = np.asarray(scores, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    groups = np.asarray(object_groups)
    weights = np.asarray(group_weights)
    fire = np.asarray(fire_counts)
    tokens = np.asarray(token_counts)
    active_sum = np.asarray(positive_active_sum, dtype=np.float64)
    active_count = np.asarray(positive_active_count)
    g = len(weights)
    if scores.ndim != 2 or len(scores) == 0:
        raise ValueError("Expected nonempty object-by-feature scores")
    f = scores.shape[1]
    if positive.shape != (len(scores),) or groups.shape != positive.shape:
        raise ValueError("Object labels and groups do not align")
    if weights.ndim != 1 or groups.dtype.kind not in "iu" or weights.dtype.kind not in "iu":
        raise ValueError("Group indices and multiplicities must be integers")
    if np.any(groups < 0) or np.any(groups >= g) or np.any(weights < 0):
        raise ValueError("Invalid group index or negative multiplicity")
    if fire.shape != (g, f) or tokens.shape != (g,) or active_sum.shape != (g, f) or active_count.shape != (g, f):
        raise ValueError("Token sufficient statistics do not align")
    arrays = [scores, fire, tokens, active_sum, active_count]
    if any(not np.isfinite(a).all() or np.any(a < 0) for a in arrays):
        raise ValueError("Statistics must be finite and nonnegative")
    if np.any(fire > tokens[:, None]):
        raise ValueError("Active token count exceeds support")
    ow = weights[groups]
    np_ = int(ow[positive].sum())
    nn = int(ow[~positive].sum())
    denominator = 2 * np_ * nn
    if denominator == 0 or int(weights @ tokens) == 0:
        return {"status": "invalid", "chosen": {m: None for m in rules.METHODS}}
    numerators = weighted_auc_numerators(scores, positive, ow)
    pmean = (ow[positive] @ scores[positive]) / np_
    nmean = (ow[~positive] @ scores[~positive]) / nn
    delta = pmean - nmean
    standardized, zero = rules.standardized_delta(
        delta, (ow[positive] @ (scores[positive] ** 2)) / np_,
        (ow[~positive] @ (scores[~positive] ** 2)) / nn, pmean, nmean)
    count = weights @ active_count
    mu = np.divide(weights @ active_sum, count, out=np.zeros(f), where=count > 0)
    total_tokens = weights @ tokens
    frequency = (weights @ fire) / total_tokens
    eligible = (frequency >= .01) & (frequency <= .50)
    chosen, status = rules.pick(np.arange(f), numerators, denominator,
                                mu, delta, standardized, eligible)
    return {"status": status, "chosen": chosen, "auc": numerators / denominator,
            "frequency": frequency, "mu": mu, "delta": delta,
            "zero_standardizing_denominator": zero}
