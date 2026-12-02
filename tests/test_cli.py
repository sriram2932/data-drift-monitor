"""Tests for the CLI: commands, exit codes and JSON output."""

import csv
import json

import pytest

from data_drift_monitor.cli import main


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def csv_files(tmp_path, reference_rows, clean_rows, drifted_rows):
    ref = tmp_path / "reference.csv"
    clean = tmp_path / "new_clean.csv"
    drifted = tmp_path / "new_drifted.csv"
    _write_csv(ref, reference_rows)
    _write_csv(clean, clean_rows)
    _write_csv(drifted, drifted_rows)
    return ref, clean, drifted


def test_check_clean_exits_zero(csv_files, capsys):
    ref, clean, _ = csv_files
    assert main(["check", str(ref), str(clean)]) == 0
    assert "STABLE" in capsys.readouterr().out


def test_check_drifted_exits_two(csv_files, capsys):
    ref, _, drifted = csv_files
    assert main(["check", str(ref), str(drifted)]) == 2
    assert "DRIFT" in capsys.readouterr().out


def test_check_writes_json_report(csv_files, tmp_path):
    ref, _, drifted = csv_files
    out = tmp_path / "report.json"
    assert main(["check", str(ref), str(drifted), "--json-out", str(out)]) == 2
    report = json.loads(out.read_text())
    assert report["verdict"] == "drift"
    assert "rate" in report["drifted_features"]


def test_baseline_and_check_baseline(csv_files, tmp_path, capsys):
    ref, clean, drifted = csv_files
    baseline_path = tmp_path / "baseline.json"
    assert main(["baseline", str(ref), "--out", str(baseline_path)]) == 0
    assert "Baseline saved" in capsys.readouterr().out
    assert main(["check-baseline", str(baseline_path), str(clean)]) == 0
    assert main(["check-baseline", str(baseline_path), str(drifted)]) == 2


def test_missing_file_exits_three(csv_files, tmp_path):
    ref, _, _ = csv_files
    assert main(["check", str(ref), str(tmp_path / "nope.csv")]) == 3


def test_empty_csv_exits_three(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("rate,quantity,unit\n")
    ref = tmp_path / "ref.csv"
    ref.write_text("rate,quantity,unit\n1,2,m3\n")
    assert main(["check", str(ref), str(empty)]) == 3


def test_config_file_overrides_thresholds(csv_files, tmp_path):
    ref, clean, _ = csv_files
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"thresholds": {"psi_watch": 0.01, "psi_drift": 0.02}}))
    assert main(["check", str(ref), str(clean), "--config", str(config)]) == 2
