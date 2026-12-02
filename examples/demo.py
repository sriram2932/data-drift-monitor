"""Demo: check the two sample new files against the reference data.

Run from the repo root: python examples/demo.py

The clean file should come back stable. The drifted file should come
back as drift, with the rate, the quantity and the unit all flagged.
Exit code is 0 for the clean check and 2 for the drifted check; the demo
prints both and exits 0 either way so it is easy to run.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from data_drift_monitor.cli import read_csv  # noqa: E402
from data_drift_monitor.check import check_drift  # noqa: E402
from data_drift_monitor.report import render_text  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")


def main() -> None:
    reference = read_csv(os.path.join(DATA_DIR, "reference.csv"))
    for name in ("new_clean.csv", "new_drifted.csv"):
        new = read_csv(os.path.join(DATA_DIR, name))
        print(f"=== {name} vs reference.csv ===")
        report = check_drift(reference, new)
        print(render_text(report))


if __name__ == "__main__":
    main()
