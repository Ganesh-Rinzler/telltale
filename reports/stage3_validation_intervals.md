# Stage 3: FD001 interval coverage, VALIDATION ONLY

- **validation only**: 100 frozen cuts of 20 validation engines; the official test set and the calibration engines' scores are not used here (calibration cuts only recompute the conformal quantiles, which must equal the config)
- date: 2026-12-24; git commit: 2864cc020071bc38ac2d029c310e42c9c2c06c20; git_dirty: false
- scikit-learn 1.10.0; points scored: 100
- configs/rul_intervals.json SHA-256: `18a058359a5157be4d210a06d6ec409362af5d180324b7f8322c4cf0e4c4f0b8`
- configs/rul_gbm.json SHA-256: `25c3a7798a40243e9a8f29d60f28704de0d780a10dd78289024a4066e6a82c05`
- configs/rul_baselines.json SHA-256: `bb390e9fd85048fc060deecec452587f4e1d03f1c4e73545da0aa027270d9eed`
- FD001 manifest SHA-256: `7aa5c8822417205ede1dea13e175bac8df8dfd350f3fa7e4103163317b6d52ab`; validation cuts: `52f0394163a2c68ba006d9d2518b5d6a3cea220b8db382c28aba98b508f87db5`; calibration cuts: `f7289feeaa626a436be6165e9c69b2f8f18b211199ed8c2b03aa535157d4d591`
- split q 57.15 cycles; CQR Q +19.88 cycles (from the config; recomputed in this run and equal)
- interval method chosen on validation, per the config: cqr
- nothing was chosen or changed in this run.
- every number below is computed in this run; none is read from MLflow
- MLflow cross-check (optional): ran
    - agrees: point model validation RMSE equals the selection-time value (run 450bedb6)
    - agrees: CQR coverage, width and interval score equal the logged validation runs (2f1f7803, b26fb548)

## Intervals: CQR (chosen)

| points | n | coverage | mean width | interval score | late misses | early misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 100 | 92.0% | 79.74 | 115.07 | 3 | 5 |
| true RUL 0 to 30 | 19 | 100.0% | 48.51 | 48.51 | 0 | 0 |
| true RUL 31 to 60 | 16 | 100.0% | 80.40 | 80.40 | 0 | 0 |
| true RUL 61 to 100 | 28 | 89.3% | 85.27 | 97.97 | 3 | 0 |
| true RUL over 100 | 37 | 86.5% | 91.31 | 177.19 | 0 | 5 |
| cycles observed 1 to 60 | 16 | 81.2% | 90.48 | 246.57 | 1 | 2 |
| cycles observed 61 to 100 | 23 | 82.6% | 86.74 | 125.36 | 2 | 2 |
| cycles observed 101 to 150 | 32 | 100.0% | 81.66 | 81.66 | 0 | 0 |
| cycles observed over 150 | 29 | 96.6% | 66.15 | 71.24 | 0 | 1 |

## Intervals: split conformal (reference)

| points | n | coverage | mean width | interval score | late misses | early misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 100 | 98.0% | 104.67 | 129.46 | 0 | 2 |
| true RUL 0 to 30 | 19 | 100.0% | 72.72 | 72.72 | 0 | 0 |
| true RUL 31 to 60 | 16 | 100.0% | 103.46 | 103.46 | 0 | 0 |
| true RUL 61 to 100 | 28 | 100.0% | 114.30 | 114.30 | 0 | 0 |
| true RUL over 100 | 37 | 94.6% | 114.30 | 181.30 | 0 | 2 |
| cycles observed 1 to 60 | 16 | 93.8% | 114.30 | 248.53 | 0 | 1 |
| cycles observed 61 to 100 | 23 | 95.7% | 114.30 | 128.71 | 0 | 1 |
| cycles observed 101 to 150 | 32 | 100.0% | 106.89 | 106.89 | 0 | 0 |
| cycles observed over 150 | 29 | 100.0% | 89.25 | 89.25 | 0 | 0 |

Target coverage 90%. Late miss: truth below the lower bound; early miss: truth above the upper bound. Interval score: lower is better. Scored against the uncapped true RUL.

These validation cuts chose the point model and the interval method, and the 100 points come from 20 engines and are correlated, so coverage here is probably flattered and is not a held-out result. The held-out counterpart is `reports/stage3_test_coverage.md` (second use of the test set); the two are not combined.
