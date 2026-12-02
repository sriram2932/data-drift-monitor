"""Baseline snapshots: store a reference distribution once, check against
it later without keeping the full reference file around.

A baseline is a plain JSON file. For a numeric feature it stores the PSI
bin edges and the reference share in each bin, plus mean and standard
deviation. For a categorical feature it stores the share of each category.
That is enough to compute PSI, mean shift and category changes later. The
KS test needs the raw reference sample, so it is only available in a direct
two-file check, not against a baseline. The report says so plainly.
"""

from __future__ import annotations

import json

import numpy as np

from .check import (
    DEFAULT_THRESHOLDS,
    DRIFT,
    STABLE,
    WATCH,
    _js_verdict,
    _psi_verdict,
    _worst,
    detect_type,
)
from .metrics import category_shares, jensen_shannon, psi_from_bins

BINS = 10


def build_baseline(rows: list[dict], columns: list[str] | None = None,
                   types: dict[str, str] | None = None) -> dict:
    """Summarise a reference dataset into a baseline dict."""
    if not rows:
        raise ValueError("Baseline needs at least one row")
    types = types or {}
    if columns is None:
        columns = sorted(rows[0].keys())
    features = {}
    for column in columns:
        values = [row[column] for row in rows]
        kind = types.get(column) or detect_type(values)
        if kind == "numeric":
            arr = np.asarray(values, dtype=float)
            arr = arr[np.isfinite(arr)]
            if len(arr) == 0:
                raise ValueError(f"Feature {column!r} has no numeric values")
            quantiles = np.linspace(0, 100, BINS + 1)
            edges = np.unique(np.percentile(arr, quantiles))
            if len(edges) < 3:
                edges = np.array([arr.min(), np.median(arr), arr.max()])
                edges = np.unique(edges)
            counts, _ = np.histogram(arr, bins=np.concatenate(
                ([-np.inf], edges[1:-1], [np.inf])))
            features[column] = {
                "type": "numeric",
                "bin_edges": [float(e) for e in edges[1:-1]],
                "reference_shares": [round(float(c / counts.sum()), 6) for c in counts],
                "mean": round(float(np.mean(arr)), 4),
                "std": round(float(np.std(arr)), 4),
                "n": int(len(arr)),
            }
        else:
            features[column] = {
                "type": "categorical",
                "reference_shares": {k: round(v, 6) for k, v in category_shares(values).items()},
                "n": int(len(values)),
            }
    return {"version": 1, "features": features, "rows": len(rows)}


def save_baseline(baseline: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(baseline, handle, indent=2)


def load_baseline(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        baseline = json.load(handle)
    if baseline.get("version") != 1 or "features" not in baseline:
        raise ValueError(f"{path} is not a data-drift-monitor baseline file")
    return baseline


def check_against_baseline(baseline: dict, new_rows: list[dict],
                           thresholds: dict | None = None) -> dict:
    """Check new rows against a saved baseline and return the report dict."""
    if not new_rows:
        raise ValueError("Need at least one new row to check")
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    features = []
    for column, spec in sorted(baseline["features"].items()):
        values = [row[column] for row in new_rows if column in row]
        if not values:
            features.append({
                "feature": column, "type": spec["type"], "verdict": WATCH,
                "note": "Column missing from the new data",
            })
            continue
        if spec["type"] == "numeric":
            arr = np.asarray(values, dtype=float)
            arr = arr[np.isfinite(arr)]
            edges = np.array([-np.inf] + spec["bin_edges"] + [np.inf])
            counts, _ = np.histogram(arr, bins=edges)
            new_shares = counts / counts.sum()
            psi_value = psi_from_bins(
                np.array(spec["reference_shares"]), new_shares)
            ref_mean = spec["mean"]
            new_mean = float(np.mean(arr))
            mean_shift = (
                abs(new_mean - ref_mean) / abs(ref_mean)
                if ref_mean != 0 else abs(new_mean - ref_mean)
            )
            verdict = _worst(
                _psi_verdict(psi_value, thresholds),
            )  # Mean shift is reported, not verdict-setting: see check.py.
            features.append({
                "feature": column,
                "type": "numeric",
                "verdict": verdict,
                "psi": round(float(psi_value), 4),
                "reference_mean": ref_mean,
                "new_mean": round(new_mean, 4),
                "mean_shift_pct": round(float(mean_shift) * 100, 2),
                "reference_std": spec["std"],
                "new_std": round(float(np.std(arr)), 4),
                "reference_n": spec["n"],
                "new_n": int(len(arr)),
                "note": "KS test not available against a baseline",
            })
        else:
            new_shares = category_shares(values)
            categories = sorted(set(spec["reference_shares"]) | set(new_shares))
            ref_vec = np.array([spec["reference_shares"].get(c, 0.0) for c in categories])
            new_vec = np.array([new_shares.get(c, 0.0) for c in categories])
            psi_value = psi_from_bins(ref_vec, new_vec)
            js_value = jensen_shannon(ref_vec, new_vec)
            new_cats = [c for c in categories if c not in spec["reference_shares"]]
            missing_cats = [c for c in categories if c not in new_shares]
            verdict = _worst(
                _psi_verdict(psi_value, thresholds),
                _js_verdict(js_value, thresholds),
                DRIFT if new_cats else STABLE,
            )
            features.append({
                "feature": column,
                "type": "categorical",
                "verdict": verdict,
                "psi": round(float(psi_value), 4),
                "jensen_shannon": round(float(js_value), 4),
                "reference_shares": spec["reference_shares"],
                "new_shares": {k: round(v, 4) for k, v in new_shares.items()},
                "new_categories": new_cats,
                "missing_categories": missing_cats,
                "reference_n": spec["n"],
                "new_n": int(len(values)),
            })

    verdict = STABLE
    if features:
        verdict = _worst(*[f["verdict"] for f in features])
    return {
        "verdict": verdict,
        "features": features,
        "drifted_features": [f["feature"] for f in features if f["verdict"] == DRIFT],
        "watch_features": [f["feature"] for f in features if f["verdict"] == WATCH],
        "reference_rows": baseline.get("rows"),
        "new_rows": len(new_rows),
        "skipped_columns": [],
    }
