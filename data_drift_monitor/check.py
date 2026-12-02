"""Compare a new dataset against a reference dataset, feature by feature.

The verdict for one feature is the worst of its metric verdicts. The
overall verdict is the worst of the feature verdicts. Verdicts are
"stable", "watch" and "drift", in that order.
"""

from __future__ import annotations

import numpy as np

from .metrics import (
    category_psi,
    category_shares,
    jensen_shannon,
    ks_test,
    psi,
    wasserstein,
)

STABLE = "stable"
WATCH = "watch"
DRIFT = "drift"

# Default thresholds, calibrated on the sample data in this repo (see the
# README for the numbers). The textbook PSI bands (0.1 watch, 0.25 drift)
# assume thousands of rows. At a few hundred rows they fire on sampling
# noise: across 20 clean samples of 200 rows each, PSI reached 0.16 and
# the KS statistic reached 0.11 with no real drift at all. So the PSI
# watch band starts at 0.2 here, and a KS watch also needs a p-value
# below 0.05. If your samples are bigger, tighten these in the config.
DEFAULT_THRESHOLDS = {
    "psi_watch": 0.2,
    "psi_drift": 0.3,
    "ks_watch": 0.1,
    "ks_drift": 0.2,
    "ks_pvalue": 0.05,
    "js_watch": 0.05,
    "js_drift": 0.15,
}

_ORDER = {STABLE: 0, WATCH: 1, DRIFT: 2}


def _worst(*verdicts: str) -> str:
    return max(verdicts, key=lambda v: _ORDER[v])


def _psi_verdict(value: float, thresholds: dict) -> str:
    if value >= thresholds["psi_drift"]:
        return DRIFT
    if value >= thresholds["psi_watch"]:
        return WATCH
    return STABLE


def _ks_verdict(statistic: float, pvalue: float, thresholds: dict) -> str:
    if statistic >= thresholds["ks_drift"]:
        return DRIFT
    # A watch needs the shift to be statistically real, not just large.
    # With a few hundred rows a KS statistic of 0.1 can easily be noise.
    if statistic >= thresholds["ks_watch"] and pvalue < thresholds["ks_pvalue"]:
        return WATCH
    return STABLE


def _js_verdict(value: float, thresholds: dict) -> str:
    if value >= thresholds["js_drift"]:
        return DRIFT
    if value >= thresholds["js_watch"]:
        return WATCH
    return STABLE


def check_numeric(name: str, reference: np.ndarray, new: np.ndarray,
                  thresholds: dict | None = None) -> dict:
    """Check one numeric feature and return its result dict."""
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    reference = np.asarray(reference, dtype=float)
    new = np.asarray(new, dtype=float)
    reference = reference[np.isfinite(reference)]
    new = new[np.isfinite(new)]
    if len(reference) == 0 or len(new) == 0:
        raise ValueError(f"Feature {name!r} has an empty sample")

    psi_value = psi(reference, new)
    ks_stat, ks_p = ks_test(reference, new)
    wass = wasserstein(reference, new)
    ref_mean = float(np.mean(reference))
    new_mean = float(np.mean(new))
    mean_shift = (
        abs(new_mean - ref_mean) / abs(ref_mean) if ref_mean != 0 else abs(new_mean - ref_mean)
    )

    # The verdict comes from PSI and KS only. Mean shift is reported for
    # context but does not set the verdict: on a mixed feature (rates and
    # quantities that span several trades) a small change in the trade mix
    # moves the overall mean a long way, so it cries wolf on clean data.
    verdict = _worst(
        _psi_verdict(psi_value, thresholds),
        _ks_verdict(ks_stat, ks_p, thresholds),
    )
    return {
        "feature": name,
        "type": "numeric",
        "verdict": verdict,
        "psi": round(psi_value, 4),
        "ks_statistic": round(ks_stat, 4),
        "ks_pvalue": round(ks_p, 4),
        "wasserstein": round(wass, 4),
        "reference_mean": round(ref_mean, 4),
        "new_mean": round(new_mean, 4),
        "mean_shift_pct": round(mean_shift * 100, 2),
        "reference_std": round(float(np.std(reference)), 4),
        "new_std": round(float(np.std(new)), 4),
        "reference_n": int(len(reference)),
        "new_n": int(len(new)),
    }


def check_categorical(name: str, reference_values, new_values,
                      thresholds: dict | None = None) -> dict:
    """Check one categorical feature and return its result dict."""
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    psi_value, new_cats, missing_cats = category_psi(reference_values, new_values)
    ref_shares = category_shares(reference_values)
    new_shares = category_shares(new_values)
    categories = sorted(set(ref_shares) | set(new_shares))
    js_value = jensen_shannon(
        np.array([ref_shares.get(c, 0.0) for c in categories]),
        np.array([new_shares.get(c, 0.0) for c in categories]),
    )
    verdict = _worst(
        _psi_verdict(psi_value, thresholds),
        _js_verdict(js_value, thresholds),
        DRIFT if new_cats else STABLE,
    )
    return {
        "feature": name,
        "type": "categorical",
        "verdict": verdict,
        "psi": round(psi_value, 4),
        "jensen_shannon": round(float(js_value), 4),
        "reference_shares": {k: round(v, 4) for k, v in ref_shares.items()},
        "new_shares": {k: round(v, 4) for k, v in new_shares.items()},
        "new_categories": new_cats,
        "missing_categories": missing_cats,
        "reference_n": int(len(reference_values)),
        "new_n": int(len(new_values)),
    }


def detect_type(values) -> str:
    """Guess numeric or categorical from a column of values."""
    try:
        arr = np.asarray(values, dtype=float)
        if np.isfinite(arr).all():
            return "numeric"
    except (TypeError, ValueError):
        pass
    return "categorical"


def check_drift(reference_rows: list[dict], new_rows: list[dict],
               columns: list[str] | None = None,
               types: dict[str, str] | None = None,
               thresholds: dict | None = None) -> dict:
    """Check every shared column and return the full report dict.

    Rows are plain dicts, one per record. Columns present in only one
    dataset are reported as skipped, not silently ignored.
    """
    if not reference_rows or not new_rows:
        raise ValueError("Both datasets need at least one row")
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    types = types or {}
    ref_columns = set(reference_rows[0].keys())
    new_columns = set(new_rows[0].keys())
    if columns is None:
        columns = sorted(ref_columns & new_columns)
    skipped = sorted((ref_columns ^ new_columns))

    features = []
    for column in columns:
        ref_values = [row[column] for row in reference_rows]
        new_values = [row[column] for row in new_rows]
        kind = types.get(column) or detect_type(ref_values)
        if kind == "numeric":
            features.append(check_numeric(column, np.array(ref_values, dtype=float),
                                          np.array(new_values, dtype=float), thresholds))
        else:
            features.append(check_categorical(column, ref_values, new_values, thresholds))

    verdict = STABLE
    if features:
        verdict = _worst(*[f["verdict"] for f in features])
    drifted = [f["feature"] for f in features if f["verdict"] == DRIFT]
    watching = [f["feature"] for f in features if f["verdict"] == WATCH]
    return {
        "verdict": verdict,
        "features": features,
        "drifted_features": drifted,
        "watch_features": watching,
        "reference_rows": len(reference_rows),
        "new_rows": len(new_rows),
        "skipped_columns": skipped,
    }
