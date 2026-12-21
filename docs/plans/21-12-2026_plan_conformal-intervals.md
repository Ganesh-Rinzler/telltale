# Plan: conformal intervals (TAT-59)

Parent: TAT-59 (GitHub #81, Stage 3), branch `TAT-59-conformal-intervals`. Sub-tickets in order: TAT-60 (#82) split conformal intervals, TAT-61 (#83) conformalized quantile regression and method choice. After each sub-ticket I stop, list the files, suggest a commit message and wait for "next". Commit of this plan, under the parent: `TAT-59: Plan: add conformal intervals plan`.

## Goal

Put 90% prediction intervals on the Stage 2 gradient boosting model, two ways, and choose one on the validation cuts by a rule fixed here, before any interval is computed. No new dependency, no new tuning, no FD001 test data.

## Data roles

| Data | Use here |
| --- | --- |
| 60 fit engines | feature spec, refit of the point model, fit of the two quantile models |
| 20 calibration engines | ONLY the conformal quantile: one cut each, `cmapss_fd001_calibration_cuts.json` |
| 20 validation engines | the report and the method choice, at the 100 frozen validation cuts |
| official test set | not loaded |

## Fixed before any interval is computed

### Coverage threshold: validation coverage >= 0.80

Sampling noise from a simulation on random numbers only (`scripts/sim_conformal_noise.py`: no project data, no model; 200,000 trials, seed 2026). These are simulation figures, not results. It assumes calibration and validation errors are exchangeable. rho is the correlation between errors of the same engine, which we do not know.

With 20 calibration points the 19th smallest error sets the width. The true coverage of the resulting interval then varies with the calibration draw: mean 0.905, standard deviation 0.063, below 0.80 about 7% of the time.

Chance that a **valid** 90% method **fails** the threshold on 100 validation points (20 engines x 5):

| rho | sd of observed coverage | 0.75 | 0.80 | 0.85 | 0.88 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.069 | 3% | 8% | 18% | 28% |
| 0.25 | 0.071 | 3% | 8% | 18% | 28% |
| 0.50 | 0.075 | 4% | 9% | 19% | 28% |
| 1.00 | 0.090 | 5% | 9% | 17% | 30% |

Chance that an **under-covering** method **passes** (rho 0.25 to 0.50):

| True coverage | 0.75 | 0.80 | 0.85 | 0.88 |
| ---: | ---: | ---: | ---: | ---: |
| 0.60 | 1-2% | 0% | 0% | 0% |
| 0.70 | 22-26% | 5-8% | 0-1% | 0% |
| 0.75 | 55% | 21-25% | 3-7% | 1-2% |
| 0.80 | 82-86% | 55-56% | 19-23% | 6-10% |

Decided: **>= 0.80**. It rarely rejects a sound method and usually rejects one at 0.70. It cannot tell 0.80 from 0.90, and nothing can with this much data. No upper limit: over-coverage is paid for in width, which the score counts.

**Validation is optimistic.** The validation engines chose the point model (54 + 8 settings), so its errors there are probably smaller than on fresh engines. The width comes from calibration engines, which chose nothing, so validation coverage is likely to read high by an unknown amount. Passing 0.80 is therefore weaker evidence than the tables suggest.

### Method-choice rule

1. A method qualifies if its pooled validation coverage is >= 0.80, unrounded.
2. Among qualifying methods, the lowest pooled validation interval score (alpha 0.1) wins.
3. Scores equal within relative 1e-9 are a tie, and split conformal (the simpler method) wins.
4. If none qualifies, no config is written; I report it and you decide, with a decisions row.
5. A margin under 5% of the score is printed as "within noise", with the number of the 20 engines on which each method has the lower mean score. Neither changes the choice.

### Late misses (from the Stage 2 lesson)

For each method the report gives the share of all validation points that miss late (truth below the lower bound) and the largest late miss in cycles, and flags a share above 0.10. It is a reported check, not a selection condition; the lower-bound rule in TAT-62 is where late misses are addressed: at 0.10 a gate would reject a sound method about 10% of the time and catch a clear late bias (half a standard deviation) only about half the time.

## Shared definitions

- alpha = 0.1; rank `k = ceil((n + 1)(1 - alpha))`; refuse if `k > n`. With n = 20, k = 19.
- Scores and coverage are against the **uncapped** true RUL.
- Bounds are clipped at 0 (both), which cannot lose coverage since true RUL is never negative.
- Point model: refit from `configs/rul_gbm.json` with the Stage 2 functions in `rul/final_eval.py`, imported and not modified. Before anything else: config and frozen-file hashes, scikit-learn version and model arguments, kept columns, and the refit's validation RMSE equal to its selection-time value in the local MLflow store. Any mismatch refuses.
- Calibration cuts: hash checked against `manifest_hashes.json`; split must be `calibration` with one cut per engine. Features at a cut use only cycles up to the cut.

Known in advance: the model was trained on targets capped at 200, so it can hardly predict above 200. Points with a much higher true RUL are likely early misses for both methods.

## TAT-60 (#82): split conformal  [core: learning loop]

**Files**
- `src/telltale/rul/conformal.py` (new): rank, conformal quantile, absolute residuals, intervals (point +/- q, clipped at 0), calibration points.
- `src/telltale/rul/intervals_report.py` (new): printed report and MLflow logging; no choice logic.
- `scripts/select_rul_intervals.py` (new): checks, refit, calibrate, report on validation, log. TAT-61 extends it.
- `tests/test_conformal.py` (new).

**Report on validation:** `interval_table` (pooled, true-RUL bands, history bands: coverage, width, score, late and early shares), the late-miss check, and q. Calibration coverage is not reported: it is near 19 of 20 by construction.

**MLflow:** experiment `fd001-intervals`, split `validation`, one run per method, `config_files` = the two Stage 2 configs.

**Tests (synthetic):** rank by hand (n = 20 gives 19, n = 9 gives 9, n = 8 refuses); quantile on unsorted residuals with ties; residuals use uncapped truth; clipping; changing a validation engine never changes q; changing a fit engine's rows cannot enter the calibration points; changing cycles after a cut changes nothing; wrong split or two cuts per engine refuses.

**Learning loop:** concept brief; you predict q's rough size, validation coverage, width and where misses fall; you run it; walkthrough; one change with a prediction; explain-back. Decision rows for the threshold, the choice rule and the clipping.

## TAT-61 (#83): CQR and method choice  [core: learning loop]

**Quantile models:** two `HistGradientBoostingRegressor` with `loss="quantile"`, quantile 0.05 and 0.95; every other argument, the features, cap 200, k 50, learning rate and leaves as in `configs/rul_gbm.json`; fitted on fit engines only. They are not tuned, so CQR is judged as configured, not at its best.

**Calibration:** score `E = max(lo(x) - y, y - hi(x))`; `Q` = the k-th smallest E; interval `[lo - Q, hi + Q]`. Q may be negative (intervals shrink).

**Crossed bounds, two places, both counted and printed**
1. Raw quantiles with `lo > hi`: sort the two per point, before computing E and before building intervals. It is applied the same way to calibration and scored points, so it is part of the method and the guarantee holds.
2. After a negative Q, `lo - Q > hi + Q`: the method's interval is empty. Set both bounds to the midpoint (width 0). This only adds a point to an empty set, so coverage cannot fall.

Then clip at 0.

**Files**
- `conformal.py`: quantile-model fit, CQR scores, intervals, the two repairs with counts, the choice rule.
- `src/telltale/rul/interval_config.py` (new): read, write (never overwrites without `--force`), differences; same pattern as `gbm_config.py`.
- `configs/rul_intervals.json`: written by your run. Chosen method, alpha, both conformal quantiles, clip and crossing rules, the threshold and choice rule, quantile model arguments, scikit-learn version, SHA-256 of the manifest, both cuts files and both Stage 2 configs. No metric.
- `intervals_report.py`, `select_rul_intervals.py`: the two methods side by side, the choice, the config.
- `tests/test_conformal.py`, `tests/test_interval_config.py`.

**Tests:** E by hand, inside (negative), below and above; negative Q; both repairs and their counts; quantile models see fit engines only and are deterministic; choice rule (only one qualifies, both, neither, exact tie, lower score with coverage below 0.80 loses); config round trip, no overwrite, no metric keys.

**Learning loop:** concept brief on quantile loss and CQR; before the run you predict coverage, width, the winner and where misses fall; walkthrough; one change with a prediction; explain-back. Decision rows for crossing and for the chosen method.

## Cross-cutting

- Every number is unreproduced until you rerun it. None goes into README or docs.
- Before each run I ask for your prediction, and you run the script. My tests use synthetic data only.
- At the end: `uv run ruff check .` and `uv run pytest -rs`.

## Open questions (resolved 2026-12-21, kept for the record)

1. **Late misses:** reported flag above 0.10, not a selection condition: as a condition it is too unreliable with this data. The lower-bound rule in TAT-62 is where late misses are addressed.
2. **Threshold:** 0.80 on validation.
3. **Neither method qualifies:** stop, write nothing, decide together. No automatic fallback.
4. **Crossed bounds:** sort the raw quantiles; midpoint if a negative correction still crosses them; both cases are counted in the report.

## Changes to this plan

- 2026-12-21, with the approval: the noise simulation is committed under TAT-59 as `scripts/sim_conformal_noise.py` (print-only), because this plan cites its figures.
