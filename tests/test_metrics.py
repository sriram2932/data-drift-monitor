"""Tests for the drift metrics themselves."""

import numpy as np
import pytest

from data_drift_monitor.metrics import (
    category_psi,
    category_shares,
    jensen_shannon,
    ks_test,
    psi,
    psi_from_bins,
    wasserstein,
)


def test_psi_identical_samples_is_zero():
    rng = np.random.default_rng(0)
    sample = rng.normal(0, 1, 500)
    assert psi(sample, sample) == pytest.approx(0.0, abs=1e-9)


def test_psi_shifted_samples_is_large():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 500)
    new = rng.normal(3, 1, 500)
    assert psi(reference, new) > 1.0


def test_psi_small_shift_is_small():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 2000)
    new = rng.normal(0.05, 1, 2000)
    assert psi(reference, new) < 0.05


def test_psi_rejects_empty_samples():
    with pytest.raises(ValueError):
        psi(np.array([]), np.array([1.0, 2.0]))


def test_psi_from_bins_matches_psi():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 500)
    new = rng.normal(1, 1, 500)
    edges = np.unique(np.percentile(reference, np.linspace(0, 100, 11)))
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    new_counts, _ = np.histogram(new, bins=edges)
    direct = psi(reference, new)
    from_bins = psi_from_bins(ref_counts / ref_counts.sum(),
                              new_counts / new_counts.sum())
    assert from_bins == pytest.approx(direct, abs=1e-6)


def test_ks_identical_samples():
    rng = np.random.default_rng(0)
    sample = rng.normal(0, 1, 300)
    stat, pvalue = ks_test(sample, sample)
    assert stat == pytest.approx(0.0)
    assert pvalue == pytest.approx(1.0)


def test_ks_shifted_samples_significant():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 500)
    new = rng.normal(1, 1, 500)
    stat, pvalue = ks_test(reference, new)
    assert stat > 0.2
    assert pvalue < 0.001


def test_ks_rejects_empty_samples():
    with pytest.raises(ValueError):
        ks_test(np.array([1.0]), np.array([]))


def test_wasserstein_identical_is_zero():
    rng = np.random.default_rng(0)
    sample = rng.normal(0, 1, 300)
    assert wasserstein(sample, sample) == pytest.approx(0.0)


def test_wasserstein_shifted_is_about_the_shift():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 2000)
    new = rng.normal(5, 1, 2000)
    assert wasserstein(reference, new) == pytest.approx(5.0, abs=0.2)


def test_jensen_shannon_identical_is_zero():
    p = np.array([0.5, 0.3, 0.2])
    assert jensen_shannon(p, p) == pytest.approx(0.0)


def test_jensen_shannon_no_overlap_is_one():
    p = np.array([1.0, 0.0, 0.0])
    q = np.array([0.0, 1.0, 0.0])
    assert jensen_shannon(p, q) == pytest.approx(1.0)


def test_jensen_shannon_partial_overlap_between_zero_and_one():
    p = np.array([0.6, 0.4])
    q = np.array([0.4, 0.6])
    value = jensen_shannon(p, q)
    assert 0.0 < value < 0.5


def test_category_shares_sum_to_one():
    shares = category_shares(["a", "b", "a", "c", "b", "a"])
    assert shares == pytest.approx({"a": 0.5, "b": 1 / 3, "c": 1 / 6})
    assert sum(shares.values()) == pytest.approx(1.0)


def test_category_psi_finds_new_and_missing_categories():
    reference = ["a"] * 80 + ["b"] * 20
    new = ["a"] * 50 + ["c"] * 50
    value, new_cats, missing_cats = category_psi(reference, new)
    assert value > 0.3
    assert new_cats == ["c"]
    assert missing_cats == ["b"]


def test_category_psi_identical_is_zero():
    values = ["a"] * 50 + ["b"] * 50
    value, new_cats, missing_cats = category_psi(values, values)
    assert value == pytest.approx(0.0, abs=1e-9)
    assert new_cats == []
    assert missing_cats == []
