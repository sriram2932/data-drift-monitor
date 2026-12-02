"""Tests for baseline snapshots: save once, check later."""

import json

import pytest

from data_drift_monitor.baseline import (
    build_baseline,
    check_against_baseline,
    load_baseline,
    save_baseline,
)
from data_drift_monitor.check import check_drift


def test_baseline_psi_matches_direct_check(reference_rows, clean_rows, drifted_rows):
    baseline = build_baseline(reference_rows)
    direct = check_drift(reference_rows, clean_rows)
    via_baseline = check_against_baseline(baseline, clean_rows)
    direct_psi = {f["feature"]: f["psi"] for f in direct["features"]}
    base_psi = {f["feature"]: f["psi"] for f in via_baseline["features"]}
    assert base_psi == pytest.approx(direct_psi, abs=1e-3)
    assert via_baseline["verdict"] == direct["verdict"] == "stable"

    direct_drift = check_drift(reference_rows, drifted_rows)
    via_baseline_drift = check_against_baseline(baseline, drifted_rows)
    assert via_baseline_drift["verdict"] == direct_drift["verdict"] == "drift"


def test_baseline_round_trip_through_json(reference_rows, tmp_path):
    baseline = build_baseline(reference_rows)
    path = tmp_path / "baseline.json"
    save_baseline(baseline, str(path))
    loaded = load_baseline(str(path))
    assert loaded == baseline


def test_baseline_rejects_bad_file(tmp_path):
    path = tmp_path / "not-a-baseline.json"
    path.write_text(json.dumps({"hello": "world"}))
    with pytest.raises(ValueError):
        load_baseline(str(path))


def test_baseline_missing_column_is_watch(reference_rows):
    baseline = build_baseline(reference_rows)
    rows_without_unit = [{k: v for k, v in r.items() if k != "unit"}
                         for r in reference_rows[:50]]
    report = check_against_baseline(baseline, rows_without_unit)
    unit = [f for f in report["features"] if f["feature"] == "unit"][0]
    assert unit["verdict"] == "watch"
    assert "missing" in unit["note"].lower()


def test_baseline_new_category_is_drift(reference_rows):
    baseline = build_baseline(reference_rows)
    rows = [dict(r) for r in reference_rows[:50]]
    for row in rows[:10]:
        row["unit"] = "lot"
    report = check_against_baseline(baseline, rows)
    unit = [f for f in report["features"] if f["feature"] == "unit"][0]
    assert unit["verdict"] == "drift"
    assert unit["new_categories"] == ["lot"]


def test_baseline_rejects_empty_rows():
    with pytest.raises(ValueError):
        build_baseline([])
    with pytest.raises(ValueError):
        check_against_baseline({"version": 1, "features": {}, "rows": 0}, [])
