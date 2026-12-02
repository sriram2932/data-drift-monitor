# Data Drift Monitor

I built a rate predictor for BOQ items in an earlier repo, and a model serving API around it. Both of them assume the data coming in looks like the data the model trained on. In real life it does not stay that way. Prices move, the mix of work changes, and one day a unit shows up that the model has never seen. The model keeps answering anyway, quietly getting worse.

So I built a small checker. Give it the reference data (what the model trained on) and a file of new data, and it tells you per feature whether the distribution has moved: stable, watch, or drift. It also works the other way round: save a baseline snapshot once, then check new files against that snapshot without keeping the full reference file around.

## What it checks

For a numeric feature it reports:

- **PSI (Population Stability Index).** Bins are cut from the reference data so each bin holds about the same share, then the new shares are compared to the reference shares.
- **Kolmogorov-Smirnov test.** How far apart the two cumulative curves get, with a p-value.
- **Wasserstein distance.** The same shift in the feature's own units, so a rate shift reads in SGD.
- **Mean and standard deviation**, before and after, with the percent shift.

For a categorical feature it reports:

- **PSI over the category shares**, and **Jensen-Shannon divergence** (0 means identical, 1 means no overlap).
- **New categories** that never appeared in the reference, and **missing categories** that disappeared.

The verdict for one feature is the worst of its metric verdicts. The overall verdict is the worst of the feature verdicts.

## The demo, with real numbers

The repo ships three sample files in `data/`. They are made up BOQ items, not real project data. `reference.csv` has 600 items. `new_clean.csv` has 200 fresh items from the same distribution. `new_drifted.csv` has 200 items where the market moved: rates up about 30 percent within each trade, quantities up, a new unit (`lot`), and the trade mix shifted towards Finishes.

```bash
pip install -r requirements.txt
python examples/demo.py
```

The clean file comes back stable:

| Feature | Type | Verdict | PSI | KS | Mean shift |
| --- | --- | --- | --- | --- | --- |
| description | categorical | stable | 0.0654 | | |
| quantity | numeric | stable | 0.1113 | 0.0817 (p=0.2628) | +11.72% |
| rate | numeric | stable | 0.0706 | 0.0667 (p=0.5074) | +11.85% |
| trade | categorical | stable | 0.0283 | | |
| unit | categorical | stable | 0.0165 | | |

The drifted file comes back as drift, on all five features:

| Feature | Type | Verdict | PSI | KS | Mean shift |
| --- | --- | --- | --- | --- | --- |
| description | categorical | drift | 0.5512 | | |
| quantity | numeric | drift | 0.9640 | 0.2633 (p=0.0) | +21.97% |
| rate | numeric | drift | 2.1575 | 0.3117 (p=0.0) | +6.88% |
| trade | categorical | drift | 0.4123 | | |
| unit | categorical | drift | 1.0032 | | new category `lot` |

Two things worth saying plainly. First, the rate mean only moved 6.88 percent in the drifted file, even though rates rose 30 percent inside every trade. The trade mix shifted towards Finishes, which is cheap work, and that pulled the overall mean back down. The mean hides the drift. PSI at 2.16 does not. Second, the quantity and rate means in the clean file moved about 12 percent each and still read stable. Both are mixed features that span several trades, so a small change in the trade mix moves the overall mean a long way. That is why mean shift is reported but never sets the verdict. A test in the suite proves it: one extreme outlier moves the mean by 100 percent while the verdict stays stable.

## Commands

Compare two CSV files directly:

```bash
python -m data_drift_monitor check data/reference.csv data/new_drifted.csv
python -m data_drift_monitor check data/reference.csv data/new_clean.csv --json-out report.json
```

Exit codes: 0 means stable, 1 means watch, 2 means drift, 3 means an error (missing file, empty file, bad config). That way a scheduled job or a CI step can act on the result without parsing text.

Save a baseline snapshot from the reference data, then check new files against it:

```bash
python -m data_drift_monitor baseline data/reference.csv --out baseline.json
python -m data_drift_monitor check-baseline baseline.json data/new_clean.csv
python -m data_drift_monitor check-baseline baseline.json data/new_drifted.csv
```

A baseline stores PSI bin edges and shares, plus mean and standard deviation, for each feature. The KS test needs the raw reference sample, so it is not available against a baseline. The report says so on the line itself. PSI from a baseline matches the direct check exactly: the test suite checks that.

You can also use it from Python:

```python
import csv
from data_drift_monitor import check_drift

with open("data/reference.csv", newline="") as handle:
    reference = list(csv.DictReader(handle))
with open("data/new_drifted.csv", newline="") as handle:
    new = list(csv.DictReader(handle))

report = check_drift(reference, new)
print(report["verdict"])            # drift
print(report["drifted_features"])   # ['description', 'quantity', 'rate', 'trade', 'unit']
```

## How the thresholds were set

The textbook PSI bands are 0.1 for watch and 0.25 for drift. They assume thousands of rows. At a few hundred rows they fire on sampling noise. I checked this directly: I drew 20 fresh clean samples of 200 rows each from the same distribution and ran the check on all of them. PSI reached 0.16 and the KS statistic reached 0.11 with no real drift at all. So the defaults in this repo are PSI watch at 0.2 and drift at 0.3, KS watch at 0.1 (only when the p-value is below 0.05) and drift at 0.2, and Jensen-Shannon watch at 0.05 and drift at 0.15. With those bands, all 20 clean samples read stable and the drifted sample reads drift on every feature. The test suite repeats that calibration check, so a future change to the thresholds has to pass it.

If your samples are bigger, tighten the bands. A JSON config file overrides them:

```json
{
  "thresholds": {"psi_watch": 0.1, "psi_drift": 0.25},
  "types": {"quantity": "categorical"},
  "columns": ["rate", "quantity", "trade", "unit"]
}
```

```bash
python -m data_drift_monitor check data/reference.csv data/new.csv --config config.json
```

`types` forces a column to be read as numeric or categorical instead of guessing. `columns` limits the check to the columns listed. Columns present in only one file are reported as skipped, not silently ignored.

## Project layout

```text
data-drift-monitor/
  data_drift_monitor/
    metrics.py    PSI, KS test, Wasserstein, Jensen-Shannon, category shares
    check.py      Per-feature checks, verdicts, thresholds
    baseline.py   Save and load baseline snapshots, check against one
    report.py     Plain text report rendering
    cli.py        The command line interface and exit codes
  examples/
    generate_data.py  Regenerates the three sample CSVs (fixed seeds)
    demo.py           Checks both sample files and prints both reports
  data/
    reference.csv     600 sample BOQ items (the "training data")
    new_clean.csv     200 fresh items, same distribution
    new_drifted.csv   200 items with rates, quantities, mix and a new unit moved
  config.example.json  Threshold, type and column overrides
  tests/          48 tests
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

48 tests, all passing. They cover every metric (including known values for PSI, KS, Wasserstein and Jensen-Shannon), the verdict rules (including that mean shift alone never sets a verdict), the baseline round trip, every CLI command and exit code, the demo end to end, and the 20-sample calibration check behind the default thresholds.

## Honest scope

This is a small local checker, not a monitoring platform. It reads two CSV files and prints a report. There is no server, no dashboard, no alerting, and no automatic retraining. If you need drift monitoring across a fleet of models with alerts, use Evidently, WhyLabs, or a feature store with built-in monitoring. This is for one person checking whether the data feeding their model still looks like the data it trained on, which is the problem I actually had.

The sample data is made up. The rates, quantities and trade mixes come from a generator script with fixed seeds, not from a real project. The drift in the drifted file is deliberate. Nothing here claims production use, a real client, or results from a real dataset.
