"""Shared fixtures: small reference and new datasets for the tests."""

import numpy as np
import pytest


@pytest.fixture
def reference_rows():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(300):
        rows.append({
            "rate": round(float(rng.normal(100, 10)), 2),
            "quantity": round(float(rng.uniform(10, 100)), 2),
            "unit": str(rng.choice(["m3", "kg", "m2"], p=[0.5, 0.3, 0.2])),
        })
    return rows


@pytest.fixture
def clean_rows():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(150):
        rows.append({
            "rate": round(float(rng.normal(100, 10)), 2),
            "quantity": round(float(rng.uniform(10, 100)), 2),
            "unit": str(rng.choice(["m3", "kg", "m2"], p=[0.5, 0.3, 0.2])),
        })
    return rows


@pytest.fixture
def drifted_rows():
    rng = np.random.default_rng(2)
    rows = []
    for i in range(150):
        rows.append({
            "rate": round(float(rng.normal(140, 10)), 2),
            "quantity": round(float(rng.uniform(50, 150)), 2),
            "unit": str(rng.choice(["m3", "kg", "m2", "lot"], p=[0.4, 0.2, 0.2, 0.2])),
        })
    return rows
