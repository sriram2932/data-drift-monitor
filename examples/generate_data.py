"""Generate the sample BOQ data this repo ships with.

Three files, all made up, all labelled as sample in the README:

- reference.csv: 600 priced BOQ items, the "training data" for the rate
  predictor in my boq-rate-predictor-v2 repo.
- new_clean.csv: 200 fresh items drawn from the same distribution, as if
  a normal month of new BOQs had arrived.
- new_drifted.csv: 200 items where the market has moved. Rates are about
  30 percent higher, quantities run larger, a new unit ("lot") appears,
  and the trade mix shifts towards Finishes.

Run it from the repo root: python examples/generate_data.py
It overwrites the three CSVs in data/. The seeds are fixed, so the files
come out the same every time.
"""

from __future__ import annotations

import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")

# Rate in SGD per unit, and a typical quantity range, per trade.
TRADES = {
    "Concrete": {"units": ["m3"], "rate": 165.0, "rate_sd": 12.0,
                 "qty": (20, 120), "items": ["Grade 25 concrete in foundations",
                                              "Grade 30 concrete in columns",
                                              "Grade 25 concrete in slabs"]},
    "Reinforcement": {"units": ["kg"], "rate": 1.85, "rate_sd": 0.15,
                      "qty": (500, 2500), "items": ["High tensile steel bars",
                                                     "Mild steel bars",
                                                     "Steel mesh reinforcement"]},
    "Formwork": {"units": ["m2"], "rate": 42.0, "rate_sd": 5.0,
                 "qty": (50, 400), "items": ["Formwork to columns",
                                             "Formwork to beams",
                                             "Formwork to slabs"]},
    "Masonry": {"units": ["m2"], "rate": 58.0, "rate_sd": 6.0,
                "qty": (40, 300), "items": ["Blockwork 100mm thick",
                                            "Blockwork 200mm thick",
                                            "Brickwork half brick"]},
    "Finishes": {"units": ["m2"], "rate": 36.0, "rate_sd": 4.0,
                 "qty": (60, 500), "items": ["Cement plaster 15mm thick",
                                             "Ceramic floor tiling",
                                             "Emulsion paint two coats"]},
}

REFERENCE_MIX = {"Concrete": 0.25, "Reinforcement": 0.25, "Formwork": 0.20,
                 "Masonry": 0.15, "Finishes": 0.15}
DRIFTED_MIX = {"Concrete": 0.15, "Reinforcement": 0.15, "Formwork": 0.15,
               "Masonry": 0.15, "Finishes": 0.40}


def _make_rows(rng: np.random.Generator, n: int, mix: dict,
               rate_mult: float = 1.0, qty_mult: float = 1.0,
               new_unit: str | None = None, new_unit_share: float = 0.0) -> list[dict]:
    trades = list(mix.keys())
    weights = np.array([mix[t] for t in trades])
    rows = []
    for _ in range(n):
        trade = trades[rng.choice(len(trades), p=weights / weights.sum())]
        spec = TRADES[trade]
        unit = spec["units"][0]
        if new_unit and rng.random() < new_unit_share:
            unit = new_unit
        rate = rng.normal(spec["rate"] * rate_mult, spec["rate_sd"] * rate_mult)
        rate = max(rate, 0.1)
        qty = rng.uniform(*spec["qty"]) * qty_mult
        rows.append({
            "description": str(rng.choice(spec["items"])),
            "trade": trade,
            "unit": unit,
            "quantity": round(float(qty), 2),
            "rate": round(float(rate), 2),
        })
    return rows


def _write(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["description", "trade", "unit", "quantity", "rate"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    reference = _make_rows(np.random.default_rng(42), 600, REFERENCE_MIX)
    clean = _make_rows(np.random.default_rng(7), 200, REFERENCE_MIX)
    drifted = _make_rows(np.random.default_rng(99), 200, DRIFTED_MIX,
                         rate_mult=1.30, qty_mult=1.5,
                         new_unit="lot", new_unit_share=0.15)
    _write(os.path.join(DATA_DIR, "reference.csv"), reference)
    _write(os.path.join(DATA_DIR, "new_clean.csv"), clean)
    _write(os.path.join(DATA_DIR, "new_drifted.csv"), drifted)
    print("Wrote reference.csv (600 rows), new_clean.csv (200 rows), "
          "new_drifted.csv (200 rows) into data/")


if __name__ == "__main__":
    main()
