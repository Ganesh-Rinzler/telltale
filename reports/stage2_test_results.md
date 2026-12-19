# Stage 2: FD001 final evaluation

- scored: **official test set, last cycle of each engine**
- date: 2026-12-19; git commit: 4ada69720896fad367ff4b6d9bfb267c95f3c041
- scikit-learn 1.10.0; manifest sha256 7aa5c8822417205ede1dea13e175bac8df8dfd350f3fa7e4103163317b6d52ab
- configs: rul_baselines.json, rul_gbm.json; points scored: 100
- chosen settings: constant (cap 130); linear regression (cap 140); gradient boosting (cap=200 k=50 lr=0.1 leaves=31)
- nothing was chosen or changed in this run.

## Checks passed before scoring
- git tree clean
- frozen files in data/splits/ match manifest_hashes.json
- config hashes match the frozen files and the baselines config as it stands
- scikit-learn 1.10.0, model arguments and feature settings match
- kept columns re-derived on the fit engines and the constant refit match
- constant: validation RMSE of the refit 57.186944 equals the selection-time 57.186944 (MLflow run cf39f33d)
- linear_regression: validation RMSE of the refit 36.116714 equals the selection-time 36.116714 (MLflow run 307f32a7)
- gradient_boosting: validation RMSE of the refit 27.588266 equals the selection-time 27.588266 (MLflow run 450bedb6)

## Results (RMSE first; reference row first; negative difference is better)

| model | RMSE | NASA total | NASA mean | RMSE vs ref | NASA total vs ref | NASA mean vs ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| constant (cap 130) | 43.59 | 40,208.4 | 402.08 | - | - | - |
| linear regression (cap 140) | 23.08 | 2,085.5 | 20.86 | -20.51 | -38,122.9 | -381.23 |
| gradient boosting (cap=200 k=50 lr=0.1 leaves=31) | 21.76 | 3,582.9 | 35.83 | -21.82 | -36,625.5 | -366.25 |

Differences are model minus reference; negative is better. Scored against the uncapped true RUL.

Share of the NASA total from the single most costly engine:
- constant (cap 130): 8.8% (unit 34)
- linear regression (cap 140): 31.3% (unit 41)
- gradient boosting (cap=200 k=50 lr=0.1 leaves=31): 48.5% (unit 67)

## Per-engine errors (predicted minus true RUL; diagnostic only)

| unit | cycles observed | true RUL | constant | linear regression | gradient boosting |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 31 | 112 | -23.3 | +20.1 | +35.9 |
| 2 | 49 | 98 | -9.3 | +7.9 | +57.2 |
| 3 | 126 | 69 | +19.7 | +7.7 | -21.8 |
| 4 | 106 | 82 | +6.7 | +5.9 | +10.4 |
| 5 | 98 | 91 | -2.3 | +5.6 | +11.3 |
| 6 | 105 | 93 | -4.3 | +10.7 | +32.2 |
| 7 | 160 | 91 | -2.3 | +19.2 | +17.4 |
| 8 | 166 | 95 | -6.3 | -10.0 | +21.7 |
| 9 | 55 | 111 | -22.3 | -14.1 | +13.3 |
| 10 | 192 | 96 | -7.3 | +5.3 | -2.7 |
| 11 | 83 | 97 | -8.3 | -9.6 | -5.8 |
| 12 | 217 | 124 | -35.3 | -26.7 | -46.9 |
| 13 | 195 | 95 | -6.3 | -5.8 | -17.0 |
| 14 | 46 | 107 | -18.3 | -6.8 | +29.4 |
| 15 | 76 | 83 | +5.7 | +49.4 | +65.3 |
| 16 | 113 | 84 | +4.7 | +32.5 | +16.3 |
| 17 | 165 | 50 | +38.7 | +22.9 | -1.8 |
| 18 | 133 | 28 | +60.7 | +44.8 | +2.0 |
| 19 | 135 | 87 | +1.7 | +18.8 | -4.5 |
| 20 | 184 | 16 | +72.7 | +15.9 | -0.1 |
| 21 | 148 | 57 | +31.7 | +43.3 | +8.1 |
| 22 | 39 | 111 | -22.3 | +7.6 | +41.3 |
| 23 | 130 | 113 | -24.3 | +16.1 | +33.6 |
| 24 | 186 | 20 | +68.7 | +9.5 | +2.9 |
| 25 | 48 | 145 | -56.3 | -27.1 | +8.3 |
| 26 | 76 | 119 | -30.3 | +1.1 | -13.3 |
| 27 | 140 | 66 | +22.7 | +43.9 | +3.8 |
| 28 | 158 | 97 | -8.3 | -1.5 | +14.2 |
| 29 | 171 | 90 | -1.3 | +14.5 | +0.3 |
| 30 | 143 | 115 | -26.3 | -28.2 | -26.4 |
| 31 | 196 | 8 | +80.7 | +9.7 | +3.4 |
| 32 | 145 | 48 | +40.7 | +40.9 | -0.3 |
| 33 | 50 | 106 | -17.3 | -13.7 | +27.2 |
| 34 | 203 | 7 | +81.7 | +14.5 | +2.1 |
| 35 | 198 | 11 | +77.7 | -1.3 | +4.6 |
| 36 | 126 | 19 | +69.7 | +21.6 | +4.7 |
| 37 | 121 | 21 | +67.7 | +53.8 | +6.4 |
| 38 | 125 | 50 | +38.7 | +12.2 | +7.6 |
| 39 | 37 | 142 | -53.3 | -11.5 | +15.3 |
| 40 | 133 | 28 | +60.7 | +13.7 | +4.6 |
| 41 | 123 | 18 | +70.7 | +64.8 | +9.8 |
| 42 | 156 | 10 | +78.7 | +35.0 | +0.8 |
| 43 | 172 | 59 | +29.7 | +13.7 | +9.2 |
| 44 | 54 | 109 | -20.3 | -7.3 | +41.4 |
| 45 | 152 | 114 | -25.3 | -39.1 | -20.0 |
| 46 | 146 | 47 | +41.7 | +14.7 | +6.4 |
| 47 | 73 | 135 | -46.3 | -27.8 | +10.7 |
| 48 | 78 | 92 | -3.3 | +11.5 | +38.5 |
| 49 | 303 | 21 | +67.7 | +9.3 | -10.2 |
| 50 | 74 | 79 | +9.7 | +29.3 | +19.7 |
| 51 | 144 | 114 | -25.3 | -11.2 | +29.9 |
| 52 | 189 | 29 | +59.7 | +16.5 | +1.0 |
| 53 | 164 | 26 | +62.7 | +17.5 | +2.2 |
| 54 | 121 | 97 | -8.3 | +42.6 | +22.7 |
| 55 | 113 | 137 | -48.3 | -18.5 | +21.8 |
| 56 | 136 | 15 | +73.7 | +27.7 | -3.5 |
| 57 | 160 | 103 | -14.3 | -9.0 | +6.6 |
| 58 | 176 | 37 | +51.7 | +27.3 | -3.7 |
| 59 | 94 | 114 | -25.3 | +22.2 | +0.9 |
| 60 | 147 | 100 | -11.3 | +2.1 | +25.3 |
| 61 | 159 | 21 | +67.7 | +32.7 | +13.2 |
| 62 | 232 | 54 | +34.7 | +22.4 | -10.1 |
| 63 | 155 | 72 | +16.7 | +3.7 | +4.0 |
| 64 | 168 | 28 | +60.7 | +34.3 | -0.9 |
| 65 | 71 | 128 | -39.3 | +13.7 | +47.6 |
| 66 | 147 | 14 | +74.7 | -4.7 | +1.0 |
| 67 | 71 | 77 | +11.7 | +44.2 | +74.6 |
| 68 | 187 | 8 | +80.7 | +12.7 | +2.0 |
| 69 | 54 | 121 | -32.3 | -8.0 | +15.5 |
| 70 | 152 | 94 | -5.3 | +1.7 | -12.9 |
| 71 | 68 | 118 | -29.3 | +0.2 | +1.9 |
| 72 | 131 | 50 | +38.7 | +35.7 | +15.7 |
| 73 | 112 | 131 | -42.3 | +3.8 | -3.6 |
| 74 | 137 | 126 | -37.3 | -36.0 | -8.3 |
| 75 | 88 | 113 | -24.3 | +10.5 | +9.4 |
| 76 | 205 | 10 | +78.7 | -7.3 | -0.2 |
| 77 | 162 | 34 | +54.7 | +25.0 | -2.2 |
| 78 | 72 | 107 | -18.3 | +45.8 | +46.2 |
| 79 | 101 | 63 | +25.7 | +39.8 | +32.8 |
| 80 | 133 | 90 | -1.3 | -7.1 | +3.3 |
| 81 | 213 | 8 | +80.7 | +2.2 | +0.9 |
| 82 | 162 | 9 | +79.7 | +12.7 | +4.2 |
| 83 | 73 | 137 | -48.3 | -26.2 | +25.7 |
| 84 | 172 | 58 | +30.7 | +13.2 | -8.2 |
| 85 | 34 | 118 | -29.3 | -14.0 | +28.2 |
| 86 | 110 | 89 | -0.3 | +4.0 | +37.7 |
| 87 | 56 | 116 | -27.3 | +12.7 | +9.6 |
| 88 | 68 | 115 | -26.3 | -1.5 | -2.9 |
| 89 | 177 | 136 | -47.3 | -37.9 | -11.7 |
| 90 | 146 | 28 | +60.7 | +17.7 | -2.7 |
| 91 | 234 | 38 | +50.7 | +14.2 | +8.5 |
| 92 | 150 | 20 | +68.7 | +19.6 | +6.9 |
| 93 | 244 | 85 | +3.7 | -27.1 | -38.3 |
| 94 | 133 | 55 | +33.7 | +10.8 | -4.4 |
| 95 | 89 | 128 | -39.3 | -5.7 | +32.1 |
| 96 | 97 | 137 | -48.3 | +0.0 | -16.5 |
| 97 | 134 | 82 | +6.7 | +11.8 | +28.2 |
| 98 | 121 | 59 | +29.7 | +27.4 | +27.6 |
| 99 | 97 | 117 | -28.3 | +16.9 | +1.8 |
| 100 | 198 | 20 | +68.7 | -10.9 | +6.4 |

## Errors by band (edges fixed in the plan before the run; diagnostic only)

By true RUL:
| band | n | constant RMSE | linear regression RMSE | gradient boosting RMSE |
| --- | ---: | ---: | ---: | ---: |
| 0 to 30 | 25 | 71.32 | 25.71 | 5.08 |
| 31 to 60 | 14 | 39.77 | 25.38 | 10.48 |
| 61 to 100 | 28 | 10.10 | 22.53 | 29.54 |
| over 100 | 33 | 33.85 | 20.23 | 25.07 |

By cycles observed:
| band | n | constant RMSE | linear regression RMSE | gradient boosting RMSE |
| --- | ---: | ---: | ---: | ---: |
| 1 to 60 | 12 | 30.75 | 13.84 | 30.55 |
| 61 to 100 | 18 | 28.97 | 23.78 | 32.16 |
| 101 to 150 | 34 | 41.98 | 28.33 | 18.07 |
| over 150 | 36 | 53.64 | 19.36 | 13.39 |

## Exit criterion

Gradient boosting strictly below both baselines on RMSE and on NASA total (unrounded; a tie is FAIL). Margins, gradient boosting minus the other model:
- RMSE vs constant: -21.822242
- NASA total vs constant: -36625.483906
- RMSE vs linear regression: -1.315496
- NASA total vs linear regression: +1497.376502

EXIT CRITERION: FAIL

These numbers come from the one test run. A second run is refused, so reproduction means checking the code, the configs and the refits at the recorded commit.
