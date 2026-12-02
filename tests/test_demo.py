"""End-to-end tests: the shipped sample data and the demo script."""

import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))

from generate_data import _make_rows, DRIFTED_MIX, REFERENCE_MIX  # noqa: E402
from data_drift_monitor.check import check_drift  # noqa: E402
from data_drift_monitor.cli import read_csv  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")


def test_shipped_clean_file_is_stable():
    reference = read_csv(os.path.join(DATA_DIR, "reference.csv"))
    clean = read_csv(os.path.join(DATA_DIR, "new_clean.csv"))
    report = check_drift(reference, clean)
    assert report["verdict"] == "stable"


def test_shipped_drifted_file_is_drift():
    reference = read_csv(os.path.join(DATA_DIR, "reference.csv"))
    drifted = read_csv(os.path.join(DATA_DIR, "new_drifted.csv"))
    report = check_drift(reference, drifted)
    assert report["verdict"] == "drift"
    assert set(report["drifted_features"]) == {
        "description", "quantity", "rate", "trade", "unit"}


def test_thresholds_hold_across_clean_samples():
    # The calibration check behind the default thresholds: 20 fresh
    # samples from the same distribution must all read stable, or the
    # thresholds are firing on sampling noise.
    reference = _make_rows(np.random.default_rng(42), 600, REFERENCE_MIX)
    for seed in range(1, 21):
        clean = _make_rows(np.random.default_rng(seed), 200, REFERENCE_MIX)
        assert check_drift(reference, clean)["verdict"] == "stable"


def test_generate_data_is_deterministic(tmp_path):
    import generate_data
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    generate_data.DATA_DIR = str(first)
    generate_data.main()
    generate_data.DATA_DIR = str(second)
    generate_data.main()
    for name in ("reference.csv", "new_clean.csv", "new_drifted.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_demo_runs_and_reports_both_files():
    result = subprocess.run(
        [sys.executable, os.path.join(EXAMPLES_DIR, "demo.py")],
        capture_output=True, text=True, cwd=os.path.join(EXAMPLES_DIR, ".."))
    assert result.returncode == 0
    assert "new_clean.csv" in result.stdout
    assert "Overall verdict: STABLE" in result.stdout
    assert "new_drifted.csv" in result.stdout
    assert "Overall verdict: DRIFT" in result.stdout
