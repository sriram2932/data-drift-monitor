"""Command line interface for data-drift-monitor.

Exit codes: 0 means stable, 1 means watch, 2 means drift. That way a
scheduled job or CI step can act on the result without parsing text.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

from .baseline import (
    build_baseline,
    check_against_baseline,
    load_baseline,
    save_baseline,
)
from .check import DRIFT, STABLE, WATCH, check_drift
from .report import render_text

EXIT_CODES = {STABLE: 0, WATCH: 1, DRIFT: 2}


def read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} has no data rows")
    return rows


def load_config(path: str | None) -> dict:
    if path is None:
        return {}
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("Config file must hold a JSON object")
    return config


def _emit(report: dict, json_out: str | None) -> int:
    print(render_text(report))
    if json_out:
        with open(json_out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"JSON report written to {json_out}")
    return EXIT_CODES[report["verdict"]]


def cmd_check(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    reference = read_csv(args.reference)
    new = read_csv(args.new)
    report = check_drift(
        reference,
        new,
        columns=config.get("columns"),
        types=config.get("types"),
        thresholds=config.get("thresholds"),
    )
    return _emit(report, args.json_out)


def cmd_baseline(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    rows = read_csv(args.reference)
    baseline = build_baseline(rows, columns=config.get("columns"),
                              types=config.get("types"))
    save_baseline(baseline, args.out)
    print(f"Baseline saved to {args.out} ({baseline['rows']} rows, "
          f"{len(baseline['features'])} features)")
    return 0


def cmd_check_baseline(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    baseline = load_baseline(args.baseline)
    new = read_csv(args.new)
    report = check_against_baseline(
        baseline, new, thresholds=config.get("thresholds"))
    return _emit(report, args.json_out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="data-drift-monitor",
        description="Check new data against a training distribution and flag drift.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="Compare two CSV files directly")
    check.add_argument("reference", help="CSV the model was trained on")
    check.add_argument("new", help="CSV of new data to check")
    check.add_argument("--config", help="JSON config: columns, types, thresholds")
    check.add_argument("--json-out", help="Write the full report as JSON here")
    check.set_defaults(func=cmd_check)

    baseline = sub.add_parser("baseline", help="Save a baseline snapshot from a CSV")
    baseline.add_argument("reference", help="CSV the model was trained on")
    baseline.add_argument("--out", required=True, help="Where to write baseline.json")
    baseline.add_argument("--config", help="JSON config: columns, types")
    baseline.set_defaults(func=cmd_baseline)

    check_base = sub.add_parser(
        "check-baseline", help="Check a CSV against a saved baseline")
    check_base.add_argument("baseline", help="baseline.json from the baseline command")
    check_base.add_argument("new", help="CSV of new data to check")
    check_base.add_argument("--config", help="JSON config: thresholds")
    check_base.add_argument("--json-out", help="Write the full report as JSON here")
    check_base.set_defaults(func=cmd_check_baseline)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
