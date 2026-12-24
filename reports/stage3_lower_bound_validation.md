# Stage 3: lower-bound decision rule, VALIDATION cuts

Validation figures, not held-out results: 100 frozen cuts of 20 validation engines. These cuts chose the point model and the interval method, so both rules are probably flattered. Calibration engines and the test set are not used.

- configs/rul_intervals.json SHA-256: `18a058359a5157be4d210a06d6ec409362af5d180324b7f8322c4cf0e4c4f0b8`
- configs/rul_gbm.json SHA-256: `25c3a7798a40243e9a8f29d60f28704de0d780a10dd78289024a4066e6a82c05`
- CQR correction Q: +19.88 cycles
- Rules fixed in advance; no tuning and no other quantile.

## Errors

| points | rule | n | RMSE | NASA total | NASA mean | top point share of NASA total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all | A: point prediction | 100 | 27.59 | 315,275.8 | 3,152.76 | 99.5% |
| all | B: CQR lower bound | 100 | 46.56 | 55,303,898.0 | 553,038.98 | 100.0% |
| true RUL 0 to 30 | A: point prediction | 19 | 3.37 | 6.0 | 0.32 | 15.6% |
| true RUL 0 to 30 | B: CQR lower bound | 19 | 14.34 | 38.3 | 2.02 | 15.2% |
| true RUL 31 to 60 | A: point prediction | 16 | 7.85 | 16.9 | 1.06 | 41.4% |
| true RUL 31 to 60 | B: CQR lower bound | 16 | 25.83 | 106.0 | 6.62 | 13.8% |
| true RUL 61 to 100 | A: point prediction | 28 | 23.04 | 698.6 | 24.95 | 42.6% |
| true RUL 61 to 100 | B: CQR lower bound | 28 | 27.05 | 302.5 | 10.80 | 35.3% |
| true RUL over 100 | A: point prediction | 37 | 40.29 | 314,554.2 | 8,501.46 | 99.8% |
| true RUL over 100 | B: CQR lower bound | 37 | 70.08 | 55,303,451.2 | 1,494,687.87 | 100.0% |
| cycles observed 1 to 60 | A: point prediction | 16 | 50.06 | 314,278.4 | 19,642.40 | 99.9% |
| cycles observed 1 to 60 | B: CQR lower bound | 16 | 74.94 | 55,280,103.2 | 3,455,006.45 | 100.0% |
| cycles observed 61 to 100 | A: point prediction | 23 | 28.46 | 684.7 | 29.77 | 42.2% |
| cycles observed 61 to 100 | B: CQR lower bound | 23 | 45.88 | 7,082.9 | 307.95 | 53.4% |
| cycles observed 101 to 150 | A: point prediction | 32 | 19.01 | 218.7 | 6.83 | 28.6% |
| cycles observed 101 to 150 | B: CQR lower bound | 32 | 34.63 | 1,068.6 | 33.40 | 37.5% |
| cycles observed over 150 | A: point prediction | 29 | 14.17 | 94.0 | 3.24 | 48.0% |
| cycles observed over 150 | B: CQR lower bound | 29 | 37.20 | 15,643.3 | 539.42 | 94.6% |

## Late and early

| points | rule | late | mean late by | largest late by | early | mean wasted life |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all | A: point prediction | 50 | 15.4 | 57.0 | 50 | 18.9 |
| all | B: CQR lower bound | 3 | 5.9 | 15.5 | 96 | 35.5 |
| true RUL 0 to 30 | A: point prediction | 11 | 3.6 | 6.7 | 8 | 1.5 |
| true RUL 0 to 30 | B: CQR lower bound | 0 | - | - | 18 | 13.0 |
| true RUL 31 to 60 | A: point prediction | 7 | 8.1 | 20.8 | 9 | 4.3 |
| true RUL 31 to 60 | B: CQR lower bound | 0 | - | - | 16 | 25.1 |
| true RUL 61 to 100 | A: point prediction | 18 | 22.0 | 57.0 | 10 | 8.8 |
| true RUL 61 to 100 | B: CQR lower bound | 3 | 5.9 | 15.5 | 25 | 25.0 |
| true RUL over 100 | A: point prediction | 14 | 19.7 | 41.5 | 23 | 35.0 |
| true RUL over 100 | B: CQR lower bound | 0 | - | - | 37 | 58.0 |
| cycles observed 1 to 60 | A: point prediction | 9 | 25.4 | 57.0 | 7 | 45.5 |
| cycles observed 1 to 60 | B: CQR lower bound | 1 | 1.2 | 1.2 | 15 | 57.4 |
| cycles observed 61 to 100 | A: point prediction | 14 | 18.5 | 53.4 | 9 | 26.2 |
| cycles observed 61 to 100 | B: CQR lower bound | 2 | 8.3 | 15.5 | 21 | 38.9 |
| cycles observed 101 to 150 | A: point prediction | 17 | 13.5 | 41.5 | 15 | 14.3 |
| cycles observed 101 to 150 | B: CQR lower bound | 0 | - | - | 32 | 28.9 |
| cycles observed over 150 | A: point prediction | 10 | 5.1 | 10.0 | 19 | 9.2 |
| cycles observed over 150 | B: CQR lower bound | 0 | - | - | 28 | 28.7 |

Points where the lower bound is above the point prediction: 0.

Late: estimate above the true RUL. Early: estimate below it; wasted life is truth minus estimate, averaged over the early points only. Sizes are in cycles. Scored against the uncapped true RUL.
