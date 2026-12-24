# Stage 3: FD001 interval coverage (second use of the test set)

- scored: **the official test set, last cycle of each of 100 engines**
- **Second use of the test set**: its point metrics were reported in Stage 2. Rule A and the split conformal row were already implied by the Stage 2 report (the point model's error on every engine); only CQR and rule B are new.
- date: 2026-12-21; git commit: a0abc881e6e02eac8869392bbcb8ac6894a6d6ed
- scikit-learn 1.10.0; points scored: 100
- configs/rul_intervals.json SHA-256: `18a058359a5157be4d210a06d6ec409362af5d180324b7f8322c4cf0e4c4f0b8`
- configs/rul_gbm.json SHA-256: `25c3a7798a40243e9a8f29d60f28704de0d780a10dd78289024a4066e6a82c05`
- split q 57.15 cycles; CQR Q +19.88 cycles
- nothing was chosen or changed in this run.

## Checks passed before scoring
- frozen files and config hashes match; scikit-learn and model arguments match
- rul_intervals.json matches the hash logged by runs 2f1f7803, b26fb548
- point model validation RMSE equals the selection-time value (run 450bedb6)
- split_q and cqr_q reproduced on the calibration cuts
- CQR validation coverage, width and interval score reproduced

## Intervals: CQR (chosen)

| points | n | coverage | mean width | interval score | late misses | early misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 100 | 97.0% | 82.78 | 90.00 | 2 | 1 |
| true RUL 0 to 30 | 25 | 100.0% | 55.47 | 55.47 | 0 | 0 |
| true RUL 31 to 60 | 14 | 100.0% | 72.38 | 72.38 | 0 | 0 |
| true RUL 61 to 100 | 28 | 92.9% | 95.11 | 106.78 | 1 | 1 |
| true RUL over 100 | 33 | 97.0% | 97.42 | 109.40 | 1 | 0 |
| cycles observed 1 to 60 | 12 | 100.0% | 104.37 | 104.37 | 0 | 0 |
| cycles observed 61 to 100 | 18 | 88.9% | 93.27 | 123.28 | 2 | 0 |
| cycles observed 101 to 150 | 34 | 100.0% | 85.21 | 85.21 | 0 | 0 |
| cycles observed over 150 | 36 | 97.2% | 68.04 | 73.08 | 0 | 1 |

## Intervals: split conformal (reference)

| points | n | coverage | mean width | interval score | late misses | early misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 100 | 97.0% | 103.76 | 108.90 | 3 | 0 |
| true RUL 0 to 30 | 25 | 100.0% | 77.33 | 77.33 | 0 | 0 |
| true RUL 31 to 60 | 14 | 100.0% | 106.51 | 106.51 | 0 | 0 |
| true RUL 61 to 100 | 28 | 89.3% | 113.57 | 131.90 | 3 | 0 |
| true RUL over 100 | 33 | 100.0% | 114.30 | 114.30 | 0 | 0 |
| cycles observed 1 to 60 | 12 | 91.7% | 114.30 | 114.46 | 1 | 0 |
| cycles observed 61 to 100 | 18 | 88.9% | 114.30 | 142.71 | 2 | 0 |
| cycles observed 101 to 150 | 34 | 100.0% | 104.78 | 104.78 | 0 | 0 |
| cycles observed over 150 | 36 | 100.0% | 94.03 | 94.03 | 0 | 0 |

Target coverage 90%. Late miss: truth below the lower bound; early miss: truth above the upper bound. Interval score: lower is better. Scored against the uncapped true RUL.

# Secondary analysis: lower-bound decision rule (report only, no verdict)

## Errors

| points | rule | n | RMSE | NASA total | NASA mean | top point share of NASA total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all | A: point prediction | 100 | 21.76 | 3,582.9 | 35.83 | 48.5% |
| all | B: CQR lower bound | 100 | 30.79 | 1,669.6 | 16.70 | 12.4% |
| true RUL 0 to 30 | A: point prediction | 25 | 5.08 | 13.4 | 0.53 | 20.6% |
| true RUL 0 to 30 | B: CQR lower bound | 25 | 17.02 | 69.5 | 2.78 | 11.0% |
| true RUL 31 to 60 | A: point prediction | 14 | 10.48 | 27.9 | 1.99 | 53.1% |
| true RUL 31 to 60 | B: CQR lower bound | 14 | 23.38 | 74.5 | 5.32 | 18.3% |
| true RUL 61 to 100 | A: point prediction | 28 | 29.54 | 2,957.6 | 105.63 | 58.7% |
| true RUL 61 to 100 | B: CQR lower bound | 28 | 29.34 | 332.7 | 11.88 | 21.7% |
| true RUL over 100 | A: point prediction | 33 | 25.07 | 584.1 | 17.70 | 19.8% |
| true RUL over 100 | B: CQR lower bound | 33 | 41.13 | 1,193.0 | 36.15 | 17.3% |
| cycles observed 1 to 60 | A: point prediction | 12 | 30.55 | 524.4 | 43.70 | 58.2% |
| cycles observed 1 to 60 | B: CQR lower bound | 12 | 29.05 | 118.2 | 9.85 | 25.3% |
| cycles observed 61 to 100 | A: point prediction | 18 | 32.16 | 2,734.1 | 151.90 | 63.5% |
| cycles observed 61 to 100 | B: CQR lower bound | 18 | 35.28 | 405.0 | 22.50 | 28.8% |
| cycles observed 101 to 150 | A: point prediction | 34 | 18.07 | 230.1 | 6.77 | 18.5% |
| cycles observed 101 to 150 | B: CQR lower bound | 34 | 28.47 | 475.8 | 14.00 | 38.2% |
| cycles observed over 150 | A: point prediction | 36 | 13.39 | 94.2 | 2.62 | 38.2% |
| cycles observed over 150 | B: CQR lower bound | 36 | 31.06 | 670.5 | 18.63 | 30.8% |

## Late and early

| points | rule | late | mean late by | largest late by | early | mean wasted life |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all | A: point prediction | 71 | 17.4 | 74.6 | 29 | 10.4 |
| all | B: CQR lower bound | 2 | 13.5 | 19.8 | 98 | 27.3 |
| true RUL 0 to 30 | A: point prediction | 19 | 4.2 | 13.2 | 6 | 2.9 |
| true RUL 0 to 30 | B: CQR lower bound | 0 | - | - | 25 | 16.0 |
| true RUL 31 to 60 | A: point prediction | 7 | 11.9 | 27.6 | 7 | 4.4 |
| true RUL 31 to 60 | B: CQR lower bound | 0 | - | - | 14 | 22.3 |
| true RUL 61 to 100 | A: point prediction | 21 | 25.6 | 74.6 | 7 | 14.7 |
| true RUL 61 to 100 | B: CQR lower bound | 1 | 7.2 | 7.2 | 27 | 26.7 |
| true RUL over 100 | A: point prediction | 24 | 22.2 | 47.6 | 9 | 16.6 |
| true RUL over 100 | B: CQR lower bound | 1 | 19.8 | 19.8 | 32 | 38.8 |
| cycles observed 1 to 60 | A: point prediction | 12 | 26.9 | 57.2 | 0 | - |
| cycles observed 1 to 60 | B: CQR lower bound | 0 | - | - | 12 | 27.5 |
| cycles observed 61 to 100 | A: point prediction | 14 | 27.5 | 74.6 | 4 | 9.6 |
| cycles observed 61 to 100 | B: CQR lower bound | 2 | 13.5 | 19.8 | 16 | 33.4 |
| cycles observed 101 to 150 | A: point prediction | 25 | 16.0 | 37.7 | 9 | 8.4 |
| cycles observed 101 to 150 | B: CQR lower bound | 0 | - | - | 34 | 25.0 |
| cycles observed over 150 | A: point prediction | 20 | 6.3 | 21.7 | 16 | 11.7 |
| cycles observed over 150 | B: CQR lower bound | 0 | - | - | 36 | 26.6 |

Points where the lower bound is above the point prediction: 0.

Late: estimate above the true RUL. Early: estimate below it; wasted life is truth minus estimate, averaged over the early points only. Sizes are in cycles. Scored against the uncapped true RUL.

## Exit criterion

CQR coverage 97 of 100 = 0.97; PASS needs 0.80 <= coverage <= 0.97. Fixed before the run.

STAGE 3 EXIT: PASS
