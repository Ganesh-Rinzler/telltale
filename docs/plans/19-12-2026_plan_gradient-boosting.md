# Plan: gradient boosting (TAT-50)

Parent: TAT-50 (GitHub #68, Stage 2), branch `TAT-50-gradient-boosting`. Sub-ticket: TAT-51 (#69) gradient boosting with settings chosen on validation. After the sub-ticket I stop, list the files, suggest a commit message and wait for "next". Commit of this plan, under the parent: `TAT-50: Plan: add gradient boosting plan`.

## Goal

Fit the Stage 2 model: `HistGradientBoostingRegressor` on the TAT-47 window features of the 60 fit engines, with the RUL cap, the window length `k` and two boosting settings chosen on the 20 validation engines by pooled RMSE at the 100 frozen cut points, against the uncapped true RUL. NASA (total and mean) is reported and never decides. At the winner the script also shows the two baselines from `configs/rul_baselines.json` on the same cuts, so the model is compared with them on the same frozen split.

This ticket does not run the Stage 2 exit test: "beats both baselines on the held-out engines" is scored once, on the official test set, in a later ticket. Everything printed here is validation, so it is selection evidence, not a result.

No test data, no calibration engines. Every number I print is unreproduced until you rerun the script.

## Data roles

| Data | Use here |
| --- | --- |
| 60 fit engines | feature spec, boosting fit (every row of every fit engine, capped target), the baseline refits for the comparison rows |
| 20 validation engines | selection only: window features at the 5 frozen cuts per engine (100 points) |
| 20 calibration engines | not used. Dropped right after loading (`select_engines`) |
| official test | not loaded; the TAT-44 scan keeps it that way |

## Files (TAT-51)

New:
- `src/telltale/rul/gbm.py`: settings, grids, feature matrices, fit and predict, one-setting evaluation, tie-aware choice, edge check, consistency check against the baselines config.
- `src/telltale/rul/gbm_config.py`: config dataclass, read, write (never overwrites without `force`), differences. Same pattern as `baseline_config.py`.
- `src/telltale/rul/gbm_report.py`: printing and MLflow logging (no selection logic).
- `scripts/select_rul_gbm.py`: thin wrapper (load, check, step 1, step 2, comparison, config).
- `configs/rul_gbm.json`: written by the script run, committed by you. Settings and fitted-parameter provenance only, no metrics.
- `tests/test_rul_gbm.py`, `tests/test_rul_gbm_config.py`.

Reused unchanged: `features.py`, `baselines.py` (`select_engines`, `fit_matrix`, `validation_points`, `evaluate_predictions`, `BaselineResult`, `fit_constant`, `fit_linear`), `rul_metrics.py`, `cuts.py`, `tracking.py`. No new dependency (scikit-learn is already installed, version 1.10.0).

## Model and fixed settings

`HistGradientBoostingRegressor` with every argument written down, so a refit does not depend on library defaults:

| Setting | Value | How decided |
| --- | --- | --- |
| `loss` | `squared_error` | fixed (RMSE is the selection metric) |
| `learning_rate` | 0.1 in step 1 | step 2 varies it |
| `max_leaf_nodes` | 31 in step 1 | step 2 varies it |
| `max_iter` | see open question 1 | fixed, not tuned |
| `early_stopping` | **`False`** | fixed. scikit-learn's default is `"auto"`, which switches early stopping **on** when there are more than 10,000 rows, and the fit set has 12,361. It would hold out 10% of the fit *rows* at random, so the stopping decision would be made on rows of the same engines it trained on. A test shows our setting runs exactly `max_iter` iterations. |
| `random_state` | 2026 | fixed. With early stopping off and under 200,000 rows nothing in the fit is random, but the seed is set and logged anyway |
| `max_depth` | `None`, `min_samples_leaf` 20, `l2_regularization` 0.0, `max_bins` 255, `max_features` 1.0 | scikit-learn defaults, written down, not tuned |
| `categorical_features`, `monotonic_cst`, `interaction_cst`, `warm_start`, sample weights | none | not used |

Targets: the capped RUL (`min(rul, cap)`) of every fit-engine row; features: the TAT-47 window features (last, mean, std, slope over the last `k` cycles, short histories use the cycles that exist, undefined is 0) of the standardized kept columns, one row per cycle of every fit engine. Predictions are not clipped.

## Selection

**Consistency check first (refuses if it fails).** The feature spec is re-derived on the fit engines. It must equal `configs/rul_baselines.json`: same kept columns, same `drop_modal_share`; the SHA-256 of `cmapss_fd001.json` and of the cuts file must equal the config's; and the constant refit at its chosen cap must reproduce the stored `constant_value` (relative 1e-9). If any differ, nothing is fitted and the script says which.

**Step 1.** Cap in {120, 130, 140, 150, 160} × `k` in {10, 20, 30}, 15 fits, with the settings in the table. The winner is the lowest pooled validation RMSE.

**Step 2.** At the step-1 winner (cap, `k`): learning rate and `max_leaf_nodes` (open question 2 for the grid shape). The winner of step 2 is the final setting. This is greedy: step 2 never revisits cap or `k`. It uses fewer comparisons than the full grid (60 fits would mean more chances of picking noise on 100 correlated points) at the price of missing an interaction. I will say so in the output.

**Ties.** Exact ties (equal within relative 1e-9) go to the simpler setting, in this order of priority: smaller cap, smaller `k`, fewer leaves, lower learning rate. Near-ties are common on 100 correlated points (in the baselines the neighbouring caps differed by 0.04 RMSE). The rule stays as you set it, but the script prints the runner-up and its margin for every step and flags a margin under 1% of RMSE as "within noise of the winner", so the choice is not read as sharper than it is.

**Edge rule (carry-over).** If a winner is on an edge of the grid in an ordered dimension, nothing is written; the script names the dimension, and the grid is widened in that direction and the selection rerun on validation before anything else. Because the code constants are what change, each widening is a plan change recorded here. Extensions I would use, in order: cap upper edge 160 → 170, 180, 200, then no cap; cap lower edge 120 → 110, 100; `k` upper edge 30 → 40, 50, 60 (the TAT-47 short-history rule makes any `k` valid); `k` lower edge 10 → 5; step-2 dimensions as decided in open question 2. A winner at the extreme of what was tried after widening is reported as a finding ("the best value is still at the edge of what was explored"), not widened for ever.

**Choice order after widening.** Step 1 is rerun fully with the new grid, and step 2 at its new winner. Nothing from the earlier run is kept.

## What the script prints

1. The consistency check, kept columns, counts.
2. Step 1 summary over the grid: cap, `k`, pooled RMSE, mean-over-engines RMSE, NASA total and mean. RMSE comes first; the runner-up and margin below.
3. Step 2 summary, same columns.
4. At the winner: RMSE, NASA total, NASA mean, mean-over-engines RMSE, predictions below 0 and above the cap, and **the share of the NASA total from the single largest-cost cut** (in the baselines one cut, unit 69 at cycle 33, was 99.9% of it, so a total here is only interpretable beside that share).
5. The comparison table from `rul_results_table`: the constant at its chosen cap as the reference row, then linear regression at its chosen cap (refit with the same code as in TAT-49), then gradient boosting, each with differences to the reference (model minus reference; negative is better).
6. The per-engine error table for the winner (diagnostic only).
7. Whether the pooled and the mean-over-engines RMSE agree on the winner of each step (flagged if not, as in TAT-49).
8. A line: all numbers are unreproduced until you rerun the script. No metric is written to a file other than MLflow.

## MLflow and config

**MLflow.** Experiment `fd001-gbm`, split `validation`, one run per fitted setting (step 1: 15 runs; step 2: the rest), through `tracked_run`. Params: `step`, `cap`, `k`, `learning_rate`, `max_leaf_nodes`, every fixed setting, `sklearn_version`, `n_fit_engines`, `n_fit_rows`, `n_validation_points`, kept and dropped columns, `cut_seed`, `eval_version`. Metrics: `rmse`, `nasa_total`, `nasa_mean`, `engine_mean_rmse`, `top_cut_nasa_share`, `rmse_vs_constant`, `rmse_vs_linear`, the same two for NASA total and mean, `n_pred_below_zero`, `n_pred_above_cap`. `tracked_run` already logs git commit, dirty flag, the SHA-256 of every frozen file; `config_files` adds the hashes of `configs/rul_baselines.json` and (if it exists) `configs/rul_gbm.json`.

**`configs/rul_gbm.json`** (written only if missing, or with `--force`; if it exists the script says whether the chosen settings match it and writes nothing). Everything needed to refit deterministically: chosen `cap`, `k`, `learning_rate`, `max_leaf_nodes`; every other model argument; `sklearn_version`; the feature rule (`feature_set` text, `kept_columns`, `drop_modal_share`); the fit rule (training rows: every cycle of every fit engine, capped target, window features at `k`); the grids searched and the widenings applied; `objective`, `selected_on`, `tie_break`; `manifest_sha256`, `cuts_sha256`, `baselines_config_sha256`; the cut protocol. No metric.

## Tests (synthetic engines, no raw data)

- **Fit uses fit engines only:** changing every value of a validation or calibration engine leaves the fitted model's predictions on a fixed query matrix identical.
- **Capped targets:** a model fitted through the pipeline at cap 20 gives predictions identical to a model fitted directly on `min(rul, 20)` with the same settings; and different from the uncapped one.
- **Determinism:** two fits with the same settings give identical predictions; the settings carry `random_state` 2026.
- **No early stopping:** on a synthetic fit set of more than 10,000 rows, `n_iter_` equals `max_iter`; a model built with the library default `early_stopping="auto"` on the same data stops earlier or differs. (This is the check that the trap above is closed.)
- **Features at a cut are backward-looking:** changing a validation engine's cycles after a cut leaves the prediction at that cut unchanged; window features at the cuts equal those from a truncated engine (reusing the TAT-47 property end to end).
- **Window length:** `k` changes the feature matrix width not at all but its values; `k` larger than an engine works (no NaN).
- **Selection:** lowest RMSE wins and NASA is ignored; exact tie → smaller cap, then smaller `k`, then fewer leaves, then lower learning rate (each level in its own case); a near-tie is flagged but not re-ranked; the runner-up margin is computed.
- **Edge check:** returns the dimension name for a winner on the lowest or highest value of each ordered grid, nothing for an interior winner.
- **Consistency check:** a changed kept column, a changed hash or a changed constant value is named; the matching case is empty.
- **Top-cut share:** by hand on a four-point example.
- **Config:** round trip; never overwrites without `force`; extra or missing keys raise; no metric key.
- Existing tests stay green. As in TAT-49 there is no end-to-end test of the script (it checks the real frozen files and git state); the functions it calls are covered.

## Learning loop

1. **Concept brief** before the code: what gradient boosting does (a sum of small trees, each fitted to what the previous ones got wrong), why it should beat a straight line on this data (sensors that bend near failure; interactions), why `k` matters (the trend over recent cycles carries the signal), why early stopping is switched off and what `max_iter` then means, why selection is two-step.
2. **Before running** I ask you to predict: GBM's validation RMSE against linear regression's 36.12 (unreproduced), which cap and `k` win, and whether any dimension lands on an edge. I wait.
3. After the run: walkthrough.
4. A change-and-predict (for example `max_leaf_nodes` 31 → 4, or `k` 30 → 1).
5. Two or three explain-back questions for `decisions.md`; deferred to the end of Stage 2 as before.

## Open questions (my recommendation first)

1. **`max_iter` (number of trees), fixed because early stopping is off.** (a) 200 for every setting (recommended): a learning rate of 0.05 then gets enough trees to be a fair comparison with 0.1, and the value is stated before any result is seen. (b) 100, the library default: simplest, but lower learning rates are under-fitted by construction, so step 2 would favour the larger rate for a reason that has nothing to do with the data. (c) trees scaled inversely with the rate (rate × trees constant): fair, but another rule to explain. I would not tune `max_iter` on validation without early stopping, since there is nothing to stop it from being over-fitted to 100 correlated points.
2. **Step 2 grid.** You specified `learning_rate` {0.05, 0.1} × `max_leaf_nodes` {15, 31}. With only two values per dimension, every winner is on an edge of its dimension, so the edge rule would always fire. Options: (a) **{0.05, 0.1, 0.2} × {15, 31, 63}** (recommended): the scikit-learn defaults 0.1 and 31 sit in the middle, a winner at the centre is an interior result, and a winner at 0.05, 0.2, 15 or 63 triggers a widening. Nine fits, one of which is the step-1 winner. (b) Keep 2 × 2 exactly and define the edge rule for these two dimensions as "winner at the smaller value (0.05, 15) → widen downward once (0.025, 7); winner at the larger value (the defaults 0.1, 31) → accepted, because the aim is only to test whether lighter models help". Cheaper, but it never tests heavier models than the defaults, so it can miss a gain. (c) 2 × 2 and ignore the edge rule for these two. I prefer (a).
3. **Near-ties.** Keep the exact rule you set (1e-9) and only flag margins under 1% (recommended), or treat anything within 1% as a tie and take the simpler setting? The second changes the rule after the fact and, with 100 correlated points, would hide a real difference as often as it would hide noise. Keep exact.
4. **Linear-regression comparison row.** `configs/rul_baselines.json` stores the chosen caps and the constant but not the regression coefficients, so the script refits linear regression at its chosen cap (140) with the TAT-49 code. The consistency check covers the constant, and a changed spec or hash would stop the run. OK? (Alternative: store the coefficients in the baselines config, which means changing a committed file; not recommended.)
5. **Floating-point determinism across machines.** A fit is deterministic on one machine and library version. Different thread counts or CPU architectures can change the last digits. The config records `sklearn_version`, and any later check against the stored settings should compare predictions with a relative tolerance (1e-9), as Stage 1 did with its threshold. OK?
6. **Where `k` may go.** No upper limit on `k` is imposed by the cuts (minimum history 30), and the short-history rule keeps every `k` valid, so widening past 30 is allowed as you said. For `k` much larger than the shortest engine (128 cycles in training), every row is a whole-history summary; I would stop widening at 60 and report. OK?

## Changes during selection

1. **2026-12-19, first run (unreproduced):** step 1 stopped on the edge rule. The winner was `k = 30`, the top of `K_GRID = (10, 20, 30)`. Nothing was written and step 2 did not run. As approved (open question 6 and the edge rule), `K_GRID` is widened to `(10, 20, 30, 40, 50, 60)`, the plan's extension list, which stops at `K_LIMIT = 60`, and step 1 is rerun in full on validation, step 2 at its new winner. The 15 runs of the first pass stay in the local MLflow store (experiment `fd001-gbm`) as the record that the widening followed an edge, not a choice. If `k = 60` now wins it is reported as a finding, not widened further.
2. **2026-12-19, second run (unreproduced):** with `k` widened to 60, step 1 stopped again: the winner was `cap = 160 (highest)` with `k = 60`. `k = 60` is at `K_LIMIT`, so it is a finding and is not widened. The cap grid is widened by the plan's extension list, to `(120, 130, 140, 150, 160, 170, 180, 200, None)` ("no cap" last). This needs code, so `GbmSettings.cap` and the config accept `None`; "no cap" is the end of the scale (never an edge; if it wins, the cap does not help this model), a numeric cap is not an edge while "no cap" lies beyond it, and `None` sorts last in the tie-break. Tests added for these cases. Step 1 is rerun in full and step 2 at its winner. Two earlier passes (15 and 30 fits) stay in the local MLflow store as the record that each widening followed an edge.
3. **2026-12-19, third run (unreproduced):** no edge. Step 1 (54 fits) chose `cap = 200`, `k = 50`; step 2 (8 more fits) kept the library defaults (learning rate 0.1, 31 leaves); `configs/rul_gbm.json` was written. The grid grew from 15 to 54 step-1 settings over three passes, so the selection had more chances to pick noise than the plan's first design; the config and the report should say so.
