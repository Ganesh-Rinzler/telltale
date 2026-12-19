# Plan: RUL baselines (TAT-48)

Parent: TAT-48 (GitHub #66, Stage 2), branch `TAT-48-rul-baselines`. Sub-ticket: TAT-49 (#67) constant mean and linear regression, with the RUL cap chosen on validation. After the sub-ticket I stop, list the files, suggest a commit message and wait for "next". Commit of this plan, under the parent: `TAT-48: Plan: add RUL baselines plan`.

## Goal

Fit the two baselines every later model must beat (PRD Stage 2 exit): the constant training-mean RUL and linear regression on the latest cycle's sensors. For each, choose the RUL cap on the 20 validation engines, by RMSE at the 100 frozen cut points against the uncapped true RUL, and freeze the choice in `configs/rul_baselines.json`. The NASA score (total and mean) is reported beside RMSE for every cap and is never used to select.

No test data, no calibration engines. No number is final until you rerun the script; every number I print is unreproduced.

## Data roles

| Data | Use here |
| --- | --- |
| 60 fit engines | the feature spec (kept columns, standardization), the constant, the linear fit: every row of every fit engine, targets capped |
| 20 validation engines | selection only: the 5 frozen cuts per engine (100 points). Their true RUL at a cut is `lifetime − cut`, from their own run-to-failure file |
| 20 calibration engines | not used. The script drops their rows right after loading the training file, so no later function can see them |
| official test | not loaded. The scan from TAT-44 keeps it that way |

The training file holds all 100 engines; engines are separated by unit number from the manifest, never by row.

## Files (TAT-49)

New:
- `src/telltale/rul/baselines.py`: cap grid, targets, the two models, validation points, evaluation, cap choice.
- `src/telltale/rul/baseline_report.py`: printing the tables and logging the MLflow runs (no selection logic), so the script stays thin. Added during coding; no behaviour change.
- `src/telltale/rul/baseline_config.py`: the config dataclass, read, write (never overwrites without `force`), differences. Same pattern as `iforest_config.py`.
- `scripts/select_rul_baselines.py`: thin wrapper (load, select, print, log, write config). Only fit and validation engines are loaded; there is no code path for the test split.
- `configs/rul_baselines.json`: written by the script run, committed by you. Settings and fitted parameters only, no metrics.
- `tests/test_rul_baselines.py`, `tests/test_rul_baseline_config.py`.

Changed: `src/telltale/rul/targets.py` (`cap_rul` accepts `None` for no cap and returns a checked copy; one test added in `tests/test_rul_targets.py`). Added during coding.

Unchanged: the harness from TAT-43 (`rul_metrics.py`, `features.py`, `cuts.py`), `tracking.py`. No new dependency (numpy only).

## Approach

**Target and cap.** `capped_target(rul, cap)`: `cap` is a whole number, or `None` for "no cap" (target unchanged). The cap only shapes the training target; scoring is against the uncapped true RUL at the cut (`rul_metrics`, as decided in TAT-43).

**Constant baseline.** `fit_constant(fit_rul, cap)`: the mean of the capped target over every row of the fit engines (`constant_reference` from TAT-45). It predicts that one number for every point. It rises with the cap (a higher cap can only raise each target), so for this baseline the cap is a dial that sets one number. Selecting it on validation RMSE therefore picks the grid value whose constant lands closest to what the validation cut points need. That is a real, if mild, use of validation, and it makes the baseline harder to beat; I say so in the output.

**Linear regression.** Latest-cycle features only:
1. `fit_feature_spec` on the fit engines (the 95% rule, standardization), as in TAT-47.
2. `standardize` the fit rows and take every row as one training example: the standardized values of the kept columns at that cycle. No window features, no cycle number.
3. Plain ordinary least squares with an intercept on the capped target, solved with `numpy.linalg.lstsq` (my own few lines; no sklearn model). Collinear sensors are fine: `lstsq` returns the minimum-norm solution, and predictions do not depend on which solution it picks.
4. Predictions at a cut are `intercept + coef · x(cut)`, where `x(cut)` is the standardized row of that engine at the cut cycle. Predictions are not clipped (open question 3).

**Validation points.** For each validation engine and each frozen cut `c`: the standardized row at cycle `c` and the true RUL `lifetime − c`. Only the row at `c` is used, never a later cycle (a test changes later cycles and checks the prediction is identical).

**Evaluation per cap.** For each cap in the grid and each baseline: RMSE, NASA total, NASA mean (`score_rul`), plus diagnostics: the per-engine error table (unit, lifetime, mean signed error `pred − true`, RMSE over its 5 cuts), the mean over engines of the per-engine RMSE (so one long engine cannot dominate), and for linear regression the number of predictions below 0 and above the cap.

**Choosing the cap.** Per baseline, separately: the lowest pooled validation RMSE over the 100 points. Ties (equal to 1e-9 relative): the smaller cap, with "no cap" counting as the largest. NASA never decides.

**Grid and the edge rule (carry-over).** `CAP_GRID` lives in `baselines.py`. If a baseline's best cap is the **lowest numeric** value in the grid, that is an edge: the script prints it, writes no config and exits non-zero. The grid is then widened downward in the code (a plan change I record here) and the selection rerun on validation. "No cap" at the top is the end of the scale and cannot be widened: if it wins, that is a finding ("the cap does not help this baseline on validation") and not an edge failure. A numeric top value winning is not an edge either, because "no cap" lies beyond it and was tried.

**Tables printed.**
1. For each cap, one table from `rul_results_table`: the constant at that cap as the reference row first, linear regression at that cap below it with its differences to the constant (model minus reference, negative is better).
2. A summary across caps: cap, constant RMSE / NASA total / NASA mean, linear regression RMSE / NASA total / NASA mean, in that order, RMSE first.
3. The comparison at the chosen caps: the constant at *its* chosen cap as the reference row, linear regression at *its* chosen cap below it. This is the pair later models are compared with.
4. Per-engine error tables for the two chosen configurations (diagnostic only; not logged as selection input).
5. A closing line: all numbers are unreproduced until you rerun the script.

**MLflow.** Experiment `fd001-baselines`, split `validation`, one run per baseline and cap (2 × grid-size runs), through `tracked_run`. Params: baseline, cap (`none` for no cap), `n_fit_engines`, `n_fit_rows`, `n_validation_points`, kept and dropped columns, `drop_modal_share`, `eval_version`, `deterministic=true` (nothing here is random, so there is no seed to fix; the cut draw already used seed 2026). `tracked_run` already logs git commit and dirty flag, the SHA-256 of every frozen file (this includes the manifest and the cuts file) and, from `config_files`, the hash of `configs/rul_baselines.json` if it exists and of `configs/` files the run compared with. Metrics: `rmse`, `nasa_total`, `nasa_mean`, `engine_mean_rmse`, `rmse_vs_constant`, `nasa_total_vs_constant`, `nasa_mean_vs_constant` (difference at the same cap), and for linear regression `n_pred_below_zero`, `n_pred_above_cap`.

**Config (`configs/rul_baselines.json`).** Written only if missing, or with `--force`; if it exists, the script says whether the chosen settings match it and writes nothing. Contents:
- `cap_grid`, `chosen_cap` for `constant` and for `linear_regression` (`null` for no cap), `objective` ("validation RMSE, pooled over the frozen cut points"), `selected_on` ("validation"), `tie_break`.
- Settings the fit depends on: `kept_columns`, `drop_modal_share`, and the fitted constant value (a fitted parameter, not a metric, as the fixed z-score config holds its fitted mean and std), so a later refit can be checked against it.
- `manifest_sha256` (of `cmapss_fd001.json`) and `cuts_sha256` (of `cmapss_fd001_cuts.json`), read from `manifest_hashes.json`, and the cut protocol (`min_history`, `cuts_per_engine`, seed from the cuts file).
- No RMSE, NASA or any other metric.

## Tests (synthetic engines, no raw data)

- **Cap behaviour:** `capped_target` with a number and with `None`; the constant for a hand-made set of engines equals the hand mean for caps below, between and above the lifetimes; the constant is non-decreasing in the cap; `None` equals a cap above every lifetime.
- **Reference value:** `fit_constant` equals `constant_reference` on the capped fit targets, over rows (not engines).
- **Linear regression recovers a known rule:** engines built so that RUL is an exact linear function of the standardized sensors (including an intercept) with `cap=None`; the fitted coefficients and intercept match the rule and predictions at cuts are exact to 1e-8. With a cap, `mean(prediction over fit rows) == mean(capped target)` (a property of least squares with an intercept) and equals the constant at the same cap.
- **Collinear sensors:** a duplicated sensor column gives the same predictions as without it (the minimum-norm solution is still a valid fit).
- **Only fit engines are used:** changing every value of a validation or a calibration engine leaves the fitted spec, constant and coefficients identical; the script-level loader keeps only fit and validation units (tested on the function that does the filtering).
- **No look-ahead at a cut:** changing a validation engine's cycles after a cut leaves its prediction at that cut unchanged.
- **Validation points:** true RUL at a cut is `lifetime − cut`; five cuts per engine in the frozen order; a cut outside the engine raises.
- **Cap choice:** lowest RMSE wins; a tie goes to the smaller cap with `None` last; the lowest-numeric-edge check returns true only for the smallest number in the grid and false for `None`; NASA values are ignored (a case where NASA would pick a different cap).
- **Evaluation:** RMSE and NASA at a hand-made case agree with `rul_metrics`; per-engine table by hand (mean signed error, RMSE over 5 cuts).
- **Config:** round trip; extra or missing keys raise; never overwrites without `force`; `differences` names the changed field; no metric key is present.
- Existing tests stay green.

I do not add a test that runs the script end to end: `tracked_run` checks the real frozen files and the real git state, and the Stage 1 select scripts have none either. The functions it calls are what the tests cover.

## Learning loop

1. **Concept brief** before the code: why a baseline is fitted before a model; what a cap does to the target and why it is selected on validation; why linear regression on one cycle is a fair "latest reading only" reference; why the constant is a real competitor (it was in Stage 1: flag-every-row).
2. **Before running** I ask you to predict: the validation RMSE of the constant and of linear regression, and which cap wins for each (and whether either lands on the lower edge or on "no cap"). I wait.
3. After the run: walkthrough and your questions.
4. One change-and-predict (for example: drop the cap grid to a single value, or add the cycle number as a feature to linear regression, and predict the RMSE change). Deferred to the end of Stage 2 if you prefer, as before.
5. Two or three explain-back questions for `decisions.md` (deferred to the end of Stage 2).

## Open questions (my recommendation first)

1. **Cap grid.** (a) 80 to 160 in steps of 10, plus no cap (10 values; recommended). It brackets the PRD's 125–130 hint on both sides, so a result inside the range is not an edge, and the 100 correlated cut points cannot tell neighbouring caps 5 apart anyway. (b) 100 to 150 in steps of 5, plus no cap (12 values): finer, but a winner at 100 is an edge and would force a widen-and-rerun; finer steps mostly fit noise. (c) your own list.
2. **Which constant is the reference row in later tables?** Recommended: the constant at *its own* chosen cap (a fixed trivial competitor), shown first in every comparison table for any model, with each model's difference to it. The per-cap tables in this script use the constant at the table's own cap, as TAT-45 built them. Alternative: each model's table uses the constant at that model's cap; then the reference moves with the model, which makes differences harder to compare.
3. **Clip linear-regression predictions to `[0, cap]`?** Recommended: no, plain least squares as you specified, and print how many predictions fall outside as a diagnostic. Clipping would be a modelling choice that lowers error, and a baseline is more useful unflattering. (If it later matters, clipping is one line and its own variant.)
4. **Per-engine tables:** printed for the two chosen configurations only (not for every cap, which would be 20 engines times 20 tables). OK?
5. **Edge handling:** refuse to write the config when a chosen cap is the lowest numeric grid value; "no cap" winning is reported as a finding, not an edge. OK?
6. **Tie-break:** smaller cap, with no cap last, at 1e-9 relative tolerance. OK?
7. **Constant value in the config:** stored as a fitted parameter so a later refit can be checked. OK, or keep the config to the cap and hashes only?
8. **Cut-point weighting caveat:** five cuts per engine make the 100 points correlated and long engines contribute more extremes (one training engine has a lifetime of 362). The pooled RMSE decides, as you specified; the mean-over-engines RMSE is printed beside it and I flag it if the two disagree on the winner.
