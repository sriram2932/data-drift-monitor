"""Tests for the per-feature and overall drift checks."""

import numpy as np
import pytest

from data_drift_monitor.check import check_categorical, check_drift, check_numeric


def test_numeric_identical_is_stable():
    rng = np.random.default_rng(0)
    sample = rng.normal(100, 10, 500)
    result = check_numeric("rate", sample, sample)
    assert result["verdict"] == "stable"
    assert result["psi"] == pytest.approx(0.0, abs=1e-9)


def test_numeric_big_shift_is_drift(reference_rows, drifted_rows):
    ref = np.array([r["rate"] for r in reference_rows])
    new = np.array([r["rate"] for r in drifted_rows])
    result = check_numeric("rate", ref, new)
    assert result["verdict"] == "drift"
    assert result["ks_pvalue"] < 0.001
    assert result["mean_shift_pct"] > 25


def test_numeric_mean_shift_alone_does_not_set_verdict():
    # One extreme outlier moves the reference mean a long way, but the
    # distribution as a whole has barely changed: PSI and KS both stay
    # small. The verdict must stay stable, even though the mean shifted
    # by about 100 percent. Mean shift is reported, not verdict-setting.
    rng = np.random.default_rng(0)
    reference = np.concatenate([rng.normal(0, 1, 499), [10000.0]])
    new = rng.normal(0, 1, 500)
    result = check_numeric("mixed", reference, new)
    assert result["mean_shift_pct"] > 50
    assert result["psi"] < 0.2
    assert result["ks_statistic"] < 0.1
    assert result["verdict"] == "stable"


def test_numeric_empty_sample_rejected():
    with pytest.raises(ValueError):
        check_numeric("rate", np.array([1.0, 2.0]), np.array([]))


def test_categorical_identical_is_stable():
    values = ["m3"] * 100 + ["kg"] * 60 + ["m2"] * 40
    result = check_categorical("unit", values, values)
    assert result["verdict"] == "stable"
    assert result["new_categories"] == []
    assert result["missing_categories"] == []


def test_categorical_new_category_is_drift():
    reference = ["m3"] * 100 + ["kg"] * 100
    new = ["m3"] * 90 + ["kg"] * 90 + ["lot"] * 20
    result = check_categorical("unit", reference, new)
    assert result["verdict"] == "drift"
    assert result["new_categories"] == ["lot"]


def test_categorical_missing_category_is_not_drift_on_its_own():
    reference = ["m3"] * 100 + ["kg"] * 100 + ["nr"] * 4
    new = ["m3"] * 100 + ["kg"] * 100
    result = check_categorical("unit", reference, new)
    assert result["missing_categories"] == ["nr"]
    assert result["verdict"] in ("stable", "watch")


def test_overall_verdict_is_worst_feature(reference_rows, clean_rows, drifted_rows):
    clean = check_drift(reference_rows, clean_rows)
    assert clean["verdict"] == "stable"
    assert clean["drifted_features"] == []

    drifted = check_drift(reference_rows, drifted_rows)
    assert drifted["verdict"] == "drift"
    assert "rate" in drifted["drifted_features"]
    assert "unit" in drifted["drifted_features"]


def test_skipped_columns_reported_not_hidden(reference_rows):
    reference = [dict(r, extra_ref="x") for r in reference_rows]
    new = [dict(r, extra_new="y") for r in reference_rows[:50]]
    report = check_drift(reference, new)
    assert sorted(report["skipped_columns"]) == ["extra_new", "extra_ref"]


def test_explicit_column_subset(reference_rows, clean_rows):
    report = check_drift(reference_rows, clean_rows, columns=["rate"])
    assert [f["feature"] for f in report["features"]] == ["rate"]


def test_explicit_type_override(reference_rows, clean_rows):
    # Quantity read as categorical: shares over rounded values.
    report = check_drift(reference_rows, clean_rows, types={"quantity": "categorical"})
    feature = [f for f in report["features"] if f["feature"] == "quantity"][0]
    assert feature["type"] == "categorical"


def test_threshold_override_can_tighten(reference_rows, clean_rows):
    strict = {"psi_watch": 0.01, "psi_drift": 0.02}
    report = check_drift(reference_rows, clean_rows, thresholds=strict)
    assert report["verdict"] in ("watch", "drift")


def test_empty_dataset_rejected(reference_rows):
    with pytest.raises(ValueError):
        check_drift([], reference_rows)
    with pytest.raises(ValueError):
        check_drift(reference_rows, [])


def test_watch_verdict_from_moderate_shift():
    rng = np.random.default_rng(3)
    reference = rng.normal(0, 1, 2000)
    new = rng.normal(0.45, 1, 1000)
    result = check_numeric("x", reference, new)
    assert result["verdict"] == "watch"
    assert 0.2 <= result["psi"] < 0.3 or result["ks_statistic"] >= 0.1
