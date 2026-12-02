"""Run the CLI: python -m data_drift_monitor check ref.csv new.csv"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
