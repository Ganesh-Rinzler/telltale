# Plan: FD001 final evaluation (TAT-52)

Parent: TAT-52 (GitHub #70, Stage 2), branch `TAT-52-fd001-final-evaluation`. Sub-ticket: TAT-53 (#71) one-time test run, results and failure analysis. After each step I stop, list the files, suggest a commit message and wait for "next". Commit of this plan, under the parent: `TAT-52: Plan: add FD001 final evaluation plan`. The housekeeping row in `docs/decisions.md` (sequence model not pursued) is committed under TAT-52 as well.

No code path touches the official FD001 test data until you have approved this plan, committed the code and run it yourself. I do not run the one test run. I read no test file and no `RUL_FD001.txt` while writing or checking any of this.

## Goal

Run the three frozen models once on the official FD001 test set (100 engines, the last recorded cycle of each, scored against the official, uncapped true RUL) and report whether the Stage 2 exit criterion holds: **gradient boosting strictly below both baselines (the constant and linear regression) on RMSE and on the NASA total** (PRD Stage 2, as you specified). Nothing is chosen, tuned or changed after seeing the result.

## Data roles

| Data | Use here |
| --- | --- |
| 60 fit engines | refit of the feature spec, the constant, linear regression and gradient boosting, exactly per the two configs |
| 20 validation engines | one check before the test run: the refits reproduce their selection-time RMSE at the frozen cuts. No selection |
| 20 calibration engines | not used (Stage 3). Dropped right after loading |
| official test set | final scoring only, through `telltale.data.final_test.load_final_test`, once |

## Frozen inputs (read as they are)

- `configs/rul_baselines.json`: chosen caps (constant 130, linear regression 140), the constant's value, kept columns, hashes. Hashes and values are checked; nothing is read from validation again for choosing.
- `configs/rul_gbm.json`: cap, `k`, learning rate, leaves, every model argument, `sklearn_version`, kept columns, hashes, `baselines_config_sha256`.
- No cap, `k` or other setting is chosen, widened or re-examined in this run. `select_threshold`-style selection is never called on test.

## Refusals (all before any test file is read)

The script prints every problem it finds and stops, in this order:

1. **Git tree not clean** (untracked files count; `mlruns/` is ignored). The HEAD commit is recorded in the report. `tracked_run(final_test=True)` checks this again.
2. **`reports/stage2_test_results.md` already exists.** The "only once" guard; no `--force`.
3. **A frozen file in `data/splits/` differs from `manifest_hashes.json`** (`verified_hashes`).
4. **A config hash does not match:** `manifest_sha256` and `cuts_sha256` in both configs against the recorded hashes of `cmapss_fd001.json` and `cmapss_fd001_cuts.json`; `baselines_config_sha256` in the gradient-boosting config against the SHA-256 of `configs/rul_baselines.json` as it stands.
5. **scikit-learn version** differs from `sklearn_version` in `configs/rul_gbm.json`; `model_params` in the config differ from `FIXED_PARAMS` in code (so `early_stopping=False`, `max_iter` 200, seed 2026 cannot drift); the feature settings differ (`drop_modal_share`).
6. **Feature spec:** the kept columns re-derived on the 60 fit engines differ from the kept columns in either config; the constant refit at its chosen cap differs from `constant_value` (relative 1e-9).
7. **Reproduction on validation.** The three models are refit and scored at the 100 frozen validation cuts; the RMSE of each must equal the RMSE logged by the selection run (relative 1e-9). If it fails, nothing is scored on test and you decide. The selection-time value comes from the local MLflow store (open question 1). A missing record is also a refusal: the script cannot prove the refit is the model that was chosen.
8. **The test files themselves** (checked by `load_final_test` when it is finally called, still before parsing): bytes hashed against the SHA-256 frozen in `cmapss_fd001.json`.

All of these run in `--rehearse` as well, except 1 and 2 (clean tree and the report guard).

## Files (TAT-53)

New:
- `src/telltale/rul/final_eval.py`: pure functions, no file ids, no split names, no import of `final_test`: the checks (each returns a list of problems), the lookup of selection-time RMSE in the MLflow store, `refit_models`, `predict_models`, `test_points` (the last cycle of each engine of a frame), `exit_verdict`, the band tables, `format_report`, `log_final` (MLflow, `split="test"`, `final_test=True`).
- `scripts/final_eval_fd001.py`: thin wrapper: refusals, load, refit, score, report, MLflow. The only place that calls `load_final_test` (the TAT-44 scan allows exactly `scripts/final_eval_*.py`).
- `tests/test_rul_final_eval.py`.
- `reports/stage2_test_results.md`: written by your run, committed by you.

Reused unchanged: `baselines.py`, `gbm.py`, `features.py`, `rul_metrics.py`, `cuts.py`, `tracking.py`, `final_test.py`. No new dependency.

## Run, in order

1. Refusals 1 to 6 (no data loaded except the manifest, the cuts file and the training file).
2. Refit from the 60 fit engines: feature spec, constant at its cap, linear regression at its cap, gradient boosting at its settings. Check 7: validation reproduction.
3. Only now `load_final_test()` (the test split, or the validation cuts for a rehearsal). The test frame is standardized with the fit-engine spec and window features at `k` are computed per engine with the same code as in selection.
4. Points: for each of the 100 test engines the last recorded cycle, its latest-cycle standardized row (for linear regression), its window features (for gradient boosting), and the official true RUL at that cycle (uncapped).
5. Predict with the three models. Predictions are not clipped.
6. Score: RMSE, NASA total and mean (`rul_metrics`), the share of the NASA total from the single most costly engine (and which engine), the per-engine error table, the band tables, the verdict.
7. Print everything; log MLflow runs (experiment `fd001-final-test`, `split="test"`, `final_test=True`, one run per model; params: the config values, sklearn version, git commit scored, number of test engines; metrics named as in the selection runs plus `top_engine_nasa_share` and the differences to the constant); write `reports/stage2_test_results.md` last, in mode `x`, never overwriting.

## Output (stdout and report)

- **Header:** date, git commit, scikit-learn version, manifest and cuts hashes, config file names, the chosen settings of each model, number of test engines, and the result of each refusal check (including the three reproduced validation RMSE values next to the selection-time ones).
- **Main table** (`rul_results_table`): the constant at its chosen cap as the reference row first, linear regression and gradient boosting below, each with RMSE, NASA total, NASA mean and the differences to the reference (model minus reference; negative is better). RMSE comes before the score. Below it: per model, the share of the NASA total from the single largest engine and its unit number.
- **Per-engine table:** unit, cycles observed, official true RUL, and the error (predicted minus true) of each of the three models, 100 rows, sorted by unit. Diagnostic only.
- **Band tables (fixed here, before the run, diagnostic only):** per model, RMSE and count within true-RUL bands 0 to 30, 31 to 60, 61 to 100, over 100; and within observed-history bands up to 60 cycles, 61 to 100, 101 to 150, over 150. These exist to read H2.2 ("errors largest for short observed histories and near the cap") from the saved report alone. Bands are not adjusted after seeing the data; an empty band prints as such.
- **Exit line:** `EXIT CRITERION: PASS` or `FAIL`, with the four margins printed on unrounded values: gradient boosting minus constant and minus linear regression, on RMSE and on NASA total. PASS needs all four strictly negative; a tie on any is FAIL. Printed whatever the outcome.
- **Closing line:** the numbers come from the one test run; the report is itself the output of that run, and reproduction means checking code, configs and refits at the recorded commit, since a second run is refused.

## Tests (synthetic frames, no raw data, no test file)

- **Checks name the difference:** each helper returns a message that names the field (manifest hash, cuts hash, baselines-config hash, sklearn version, `model_params`, kept columns, constant value, validation RMSE); matching inputs return an empty list; floats within 1e-9 pass.
- **Selection-time lookup:** against a temporary MLflow store with hand-made runs: one matching run found; several equal runs accepted; two runs that disagree refused; none found refused; params are matched exactly (cap 130 does not match cap 1300).
- **Test points:** the last cycle of each engine of a hand-made frame, its true RUL from the frame's `rul` column, feature rows equal to those of the same engine truncated at that cycle (the TAT-47 property end to end), short histories (fewer than `k` cycles) finite.
- **Refit equals selection:** `refit_models` on synthetic engines equals models built directly with `fit_constant`, `fit_linear` and `fit_gbm` from the same settings (predictions identical).
- **Verdict:** PASS only if all four comparisons are strictly below; a tie on any single one is FAIL; each of the four failing alone is FAIL; compared unrounded (a margin of 1e-12 counts).
- **Report format:** contains the PASS/FAIL line, the reference row before the models, RMSE column before NASA, the per-engine table with 100 rows for 100 engines, the band tables with counts that add up, the share-of-NASA line.
- **Bands by hand:** edges 30, 31, 60, 61, 100, 101 fall in the right bands.
- **Source scan:** the TAT-44 scan stays green: `src/telltale/rul/final_eval.py` does not import or name the test files; only `scripts/final_eval_fd001.py` calls `load_final_test`.
- Existing tests stay green. As in Stage 1 there is no end-to-end test of the script: it needs the real frozen files, the real MLflow store and a clean tree; `--rehearse` covers the same path on validation.

## Rehearsal (open question 2)

`--rehearse` runs the whole pipeline, same code path, with the 100 validation cuts in place of the test engines' last cycles: stdout only, no report file, no MLflow runs, no clean-tree requirement, no report guard, and a banner `REHEARSAL on validation cuts: not a result`. It lets both of us catch bugs in loading, tables and the verdict before the only test run. It never calls `load_final_test`.

## The commands (you run them; I do not run the test run)

After `uv run ruff check .` and `uv run pytest -rs` pass and the code, the configs and this plan are committed (the tree must be clean):

```
uv run python scripts/final_eval_fd001.py --rehearse    # optional, validation cuts, any number of times
uv run python scripts/final_eval_fd001.py               # the one test run
```

I will show the final form of both, with the output of the checks, before you run the second.

## Learning loop

1. **Concept brief** before the code: why a refit that reproduces its selection-time number is what makes the test run a measurement and not a search; what "strictly below both, on both metrics" asks for and why a tie is a FAIL; why test engines stop before failure (last cycle only); why selection optimism (54 settings) means the test RMSE is expected to be worse than the validation RMSE.
2. **Before the run** I ask you to predict: gradient boosting's test RMSE against its validation 27.59 (unreproduced), and whether it passes on both metrics. I wait.
3. After the run: walkthrough of code and results; your questions.
4. and 5. Deferred to the end of Stage 2 (memory).

## After the run (drafts, not before)

- **README Results section for Stage 2**, from `reports/stage2_test_results.md` only: headline table (reference row first, RMSE before NASA), the exit line, the share of the NASA total from the largest engine, and the limits: the cap was chosen on uniform validation cuts (a design choice that may not match where the official test engines stop), the search covered 54 step-1 settings plus 8 in step 2 after two widenings, and validation numbers are optimistic. Every number copied from the report; none from memory or from validation runs.
- **Failure analysis**, from the saved report: per-engine errors, the band tables, which engines drive the NASA total, and what that says about H2.1 and H2.2. Written as findings; no model change, nothing re-tuned.
- **Option B only if you give a new ticket ID:** a print-only script, committed, that reads test trajectories post hoc to explain individual large errors. Labelled post hoc, used for nothing else, and it refuses to run until the report exists. Without an ID I stay with the saved report.
- Rows for `docs/decisions.md` (the one-time-run protocol and the outcome) for you to add or approve; no numbers in them.

## Final check

`uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest -rs`, output shown before I hand over the command.

## Open questions (my recommendation first)

1. **Where does the selection-time RMSE come from?** The configs hold no metric, by rule. (a) The local MLflow store written by the selection scripts (recommended): the runs carry the exact settings as params and `rmse` as a metric, with provenance. Refuse if absent. Cost: `mlruns/` is gitignored, so the check only works on the machine where selection ran, which is the machine that runs the test. (b) A small committed file with the three validation RMSE values: writes metrics into the repo before you have reproduced them; not recommended. (c) Skip the number check and compare only the settings: weaker, since it would not catch a refit that differs numerically.
2. **Rehearsal flag and who runs it.** Add `--rehearse` as above. May I run `--rehearse` myself (validation cuts only, loads no test file) to check the pipeline before you run it, as I ran validation scripts in Stage 1? The test run itself stays yours. Recommended: yes.
3. **Band edges.** Fixed now (true RUL: 0 to 30, 31 to 60, 61 to 100, over 100; observed cycles: up to 60, 61 to 100, 101 to 150, over 150), chosen without looking at test data, from the training lifetimes (128 to 362) and the cap range. OK, or other edges?
4. **Verdict wording.** PASS needs strictly lower RMSE and strictly lower NASA total than both baselines (four comparisons, unrounded, a tie is FAIL), as you specified. The NASA total on 100 engines can be dominated by one engine (it was on validation), so the report also prints the NASA mean and the share of the largest engine beside it; the verdict does not use them. OK?
5. **If the run crashes.** Crash before step 3 (refusals, refits, validation check): harmless, rerun after the fix. Crash after the test files are loaded: I do not rerun or patch on my own; you decide, and the decision goes into `decisions.md`. The report is written last, so a crash before it leaves the guard open; the console output of the aborted run is kept. OK?
6. **MLflow.** Experiment `fd001-final-test`, three runs (one per model, constant included), tagged `final_test=true`. OK?
7. **Failure analysis scope.** Option A (recommended): only the saved report (per-engine table, bands, shares) plus the validation and training material from Stage 2. Option B: also read test trajectories post hoc, in a print-only script under a new ticket ID from you, labelled post hoc. CLAUDE.md forbids using test contents to inform modelling; B is allowed only as description. Which?

## Changes during coding (2026-12-19)

1. **Selection-time lookup refuses on any number of matches other than one** (your answer to question 1), replacing the "several equal runs accepted" test in the plan. The local MLflow store holds two gradient-boosting runs with the chosen settings (same RMSE): the original selection run and a rerun after `configs/rul_gbm.json` existed. A run matches only if it FINISHED on the validation split, its params equal the chosen settings exactly, every `config_sha256.*` it recorded equals the current file hash, and (gradient boosting only) it recorded both config hashes. That selects the rerun, so exactly one run matches per model. The two baseline runs predate their config and recorded no hash, so they match on experiment and settings alone (one run each). Zero or several matches is a refusal.
2. `test_points` is named `last_cycle_points`, and `TRUE_RUL_BANDS` is `TRUE_BANDS`, so no name in `src/` trips the TAT-44 scan or pytest collection.

