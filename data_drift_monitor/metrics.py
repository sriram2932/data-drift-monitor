"""Drift metrics for numeric and categorical features.

Every function here works on two samples: a reference sample (what the
model was trained on) and a new sample (what the model is seeing now).
The numbers are plain statistics, no model involved.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def psi(reference: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two numeric samples.

    Bins are cut from the reference sample so each bin holds roughly the
    same share of the reference data. Then the share of the new sample in
    each bin is compared to the reference share.

    The usual rule of thumb: below 0.1 means stable, 0.1 to 0.25 means
    watch it, above 0.25 means the distribution has moved. That rule is a
    rule of thumb, not a proof, so PSI is always reported next to the other
    metrics, never on its own.
    """
    reference = np.asarray(reference, dtype=float)
    new = np.asarray(new, dtype=float)
    reference = reference[np.isfinite(reference)]
    new = new[np.isfinite(new)]
    if len(reference) == 0 or len(new) == 0:
        raise ValueError("PSI needs non-empty samples")
    if np.all(reference == reference[0]) and np.all(new == new[0]):
        return 0.0 if reference[0] == new[0] else float("inf")

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(reference, quantiles))
    if len(edges) < 3:
        # Nearly constant reference: fall back to a single split at the
        # reference median so the comparison still means something.
        edges = np.array([reference.min(), np.median(reference), reference.max()])
        edges = np.unique(edges)
        if len(edges) < 2:
            return 0.0 if np.all(new == reference[0]) else float("inf")
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    new_counts, _ = np.histogram(new, bins=edges)
    ref_share = ref_counts / ref_counts.sum()
    new_share = new_counts / new_counts.sum()
    # Clip so a bin with zero new rows still gives a finite number.
    ref_share = np.clip(ref_share, 1e-4, None)
    new_share = np.clip(new_share, 1e-4, None)
    return float(np.sum((new_share - ref_share) * np.log(new_share / ref_share)))


def psi_from_bins(ref_share: np.ndarray, new_share: np.ndarray) -> float:
    """PSI from two share vectors that already line up on the same bins."""
    ref_share = np.clip(np.asarray(ref_share, dtype=float), 1e-4, None)
    new_share = np.clip(np.asarray(new_share, dtype=float), 1e-4, None)
    ref_share = ref_share / ref_share.sum()
    new_share = new_share / new_share.sum()
    return float(np.sum((new_share - ref_share) * np.log(new_share / ref_share)))


def ks_test(reference: np.ndarray, new: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and p-value."""
    reference = np.asarray(reference, dtype=float)
    new = np.asarray(new, dtype=float)
    reference = reference[np.isfinite(reference)]
    new = new[np.isfinite(new)]
    if len(reference) == 0 or len(new) == 0:
        raise ValueError("KS test needs non-empty samples")
    result = stats.ks_2samp(reference, new)
    return float(result.statistic), float(result.pvalue)


def wasserstein(reference: np.ndarray, new: np.ndarray) -> float:
    """Wasserstein (earth mover) distance between two numeric samples.

    Reported in the feature's own units, so a rate in SGD gives a distance
    in SGD. Useful next to PSI, which is unit free.
    """
    reference = np.asarray(reference, dtype=float)
    new = np.asarray(new, dtype=float)
    reference = reference[np.isfinite(reference)]
    new = new[np.isfinite(new)]
    if len(reference) == 0 or len(new) == 0:
        raise ValueError("Wasserstein distance needs non-empty samples")
    return float(stats.wasserstein_distance(reference, new))


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence between two share vectors, base 2.

    Returns a number between 0 (identical) and 1 (no overlap). Used for
    categorical features, where the shares are the share of each category.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def category_shares(values) -> dict:
    """Share of each category in a list of values, as a plain dict."""
    values = [str(v) for v in values]
    total = len(values)
    if total == 0:
        raise ValueError("category_shares needs non-empty values")
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return {key: count / total for key, count in sorted(counts.items())}


def category_psi(reference_values, new_values) -> tuple[float, list[str], list[str]]:
    """PSI over category shares, plus new and missing categories.

    Returns (psi, new_categories, missing_categories). New categories are
    ones in the new sample that never appeared in the reference. Missing
    ones appeared in the reference and not in the new sample.
    """
    ref_shares = category_shares(reference_values)
    new_shares = category_shares(new_values)
    categories = sorted(set(ref_shares) | set(new_shares))
    ref_vec = np.array([ref_shares.get(c, 0.0) for c in categories])
    new_vec = np.array([new_shares.get(c, 0.0) for c in categories])
    value = psi_from_bins(ref_vec, new_vec)
    new_cats = [c for c in categories if c not in ref_shares]
    missing_cats = [c for c in categories if c not in new_shares]
    return value, new_cats, missing_cats
