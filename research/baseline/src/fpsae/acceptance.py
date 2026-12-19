"""E2 acceptance rule for SAE checkpoints (protocol section 4, amendment A1).

Pure functions so the rule is unit-tested; modal_cpu.validate gathers the inputs.
A checkpoint passes only if every check is true. Malformed inputs fail the checkpoint
with a recorded reason instead of raising.
"""
from __future__ import annotations

import math

METRIC_KEYS = ("fvu", "mse_per_token", "cosine", "l0", "dead_fraction")
FVU_REL_TOLERANCE = 0.20          # val FVU within 20% of the median over seeds
DEAD_MAX = 0.10
L0_MIN_FRACTION = 0.99            # 0.99 k <= L0 <= k
RELOAD_RTOL, RELOAD_ATOL = 1e-3, 1e-6


def metrics_finite(metrics) -> bool:
    """All standard metrics present, numeric and finite."""
    if not isinstance(metrics, dict):
        return False
    for key in METRIC_KEYS:
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return False
    return True


def reload_close(recomputed: float, reported: float) -> bool:
    """Absolute plus relative tolerance, meaningful when the reported value is 0."""
    return abs(recomputed - reported) <= RELOAD_ATOL + RELOAD_RTOL * abs(reported)


def _number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _row_problem(r) -> str | None:
    """Reason a row cannot be judged, or None."""
    if not isinstance(r, dict):
        return "row is not a dict"
    if "error" in r:
        return str(r["error"])
    if not metrics_finite(r.get("val")):
        return "recomputed val metrics missing or non-finite"
    if not (isinstance(r.get("k"), int) and not isinstance(r.get("k"), bool) and r["k"] > 0):
        return "k missing or not a positive integer"
    if not (_number(r.get("scale")) and r["scale"] > 0):
        return "scale missing or not a positive finite number"
    if not isinstance(r.get("params_finite"), bool):
        return "params_finite missing"
    return None


def verdict(rows: dict) -> dict:
    """rows: name -> {val, train_reported, val_reported, k, scale, params_finite} or {error}.

    Returns name -> {"pass": bool, <check>: bool, ...}; a row with "error" or malformed
    metrics fails every check that depends on it.
    """
    problems = {n: _row_problem(r) for n, r in rows.items()}
    good = {n: r for n, r in rows.items() if problems[n] is None}
    median_fvu = None
    if good:
        fvus = sorted(r["val"]["fvu"] for r in good.values())
        mid = len(fvus) // 2
        median_fvu = fvus[mid] if len(fvus) % 2 else (fvus[mid - 1] + fvus[mid]) / 2
    scales = {round(float(r["scale"]), 6) for r in good.values()}
    out = {}
    for name, r in rows.items():
        if name not in good:
            out[name] = {"pass": False, "error": problems[name]}
            continue
        val, k = r["val"], r["k"]
        reported_ok = metrics_finite(r.get("val_reported")) and metrics_finite(r.get("train_reported"))
        checks = {
            "val_metrics_finite": True,
            "reported_metrics_finite": reported_ok,
            "params_finite": r["params_finite"],
            "fvu_within_20pct_of_median": abs(val["fvu"] - median_fvu) <= FVU_REL_TOLERANCE * median_fvu,
            "dead_fraction_below_10pct": val["dead_fraction"] < DEAD_MAX,
            "l0_equals_k": L0_MIN_FRACTION * k <= val["l0"] <= k + 1e-9,
            "reload_matches": reported_ok and all(reload_close(val[m], r["val_reported"][m])
                                                  for m in ("fvu", "l0")),
            "scale_identical_across_seeds": len(scales) == 1,
        }
        out[name] = {"pass": all(checks.values()), **checks}
    return out
