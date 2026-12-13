# Plan: Final evaluation on the SKAB test files (TAT-36)

Parent: TAT-36 (GitHub #45, Stage 1), branch `TAT-36-final-evaluation`. Sub-ticket: TAT-37 (#46) one-time test evaluation, results table and failure analysis. After each step I stop, list the files, suggest a commit message and wait for "next". Commit of this plan, under the parent: `TAT-36: Plan: add final evaluation plan`.

## Goal

Run the three frozen detectors (rolling z-score, fixed z-score, Isolation Forest) and the flag-every-row reference once on the 7 SKAB test files, and report whether the Stage 1 exit criterion holds: **Isolation Forest beats both the rolling z-score and flag-every-row on pooled plain F1 on the held-out test files; average precision reported for all three** (PRD Stage 1, as changed by TAT-39). The fixed z-score is an extra row, not part of the criterion (TAT-40).

This is the only scoring of the test files. Nothing is chosen, tuned or changed after it. No code path touches test data until you have approved this plan; I never run the script on test myself.

## Data roles

| Data | Use here |
| --- | --- |
| 21 training files | std floor (protocol C) and the Isolation Forest refit, per `configs/iforest.json` |
| 7 validation files | one check before the test run: the refit reproduces the stored thresholds (below). No selection. |
| 7 test files | final scoring only, one run, thresholds and settings read from the configs |

The test ids come from `split_ids(manifest, "test")` in the script only. No module under `src/` names the test split (a test scans `src/` for it).

## Frozen inputs (read as they are)

- `configs/zscore.json`: window 30, threshold, `zscore_floor`.
- `configs/zscore_fixed.json`: fitted mean and std per sensor, `zscore_floor`, `std_floor`, threshold. No refit needed.
- `configs/iforest.json`: k, trees, `max_samples`, seeds, `rows_per_file`, `std_floor`, threshold, `sklearn_version`. The forest is refit from the 21 training files with `fit_iforest` (same code, same seed 2026, deterministic).
- Thresholds are never recomputed on test. `select_threshold` is not called on test scores.

## Refusals (all before any test file is read)

The script stops with a clear message if any of these fail:

1. Git tree not clean (untracked files count; `mlruns/` is ignored). The HEAD commit is recorded in the report. `tracked_run(final_test=True)` checks this again.
2. Any frozen file in `data/splits/` differs from `manifest_hashes.json` (`verified_hashes`).
3. Any of the three configs has `manifest_sha256` different from the `skab.json` entry in `manifest_hashes.json`.
4. `reports/stage1_test_results.md` already exists. This is the "only once" guard; no `--force`.
5. The std floor fitted from the training files differs from `std_floor` in the fixed z-score or Isolation Forest config (relative tolerance 1e-9), or `floor_fraction` / `window_rows` differ from the configs and the manifest protocol.
6. `sklearn.__version__` differs from `sklearn_version` in `configs/iforest.json`, or the refit's `rows_per_file` differs from the config.
7. **Reproduction on validation.** For each detector, score the 7 validation files and run `select_threshold` (what selection did); the threshold must equal the config's within 1e-9 relative. This proves the refit and the standardization reproduce selection time, so the stored thresholds mean what they meant. Validation is used for checking, not choosing; nothing is rewritten. If it fails, nothing is scored on test and you decide what to do.

## Files (TAT-37)

New:
- `src/telltale/anomaly/final_eval.py`: pure functions, no file ids, no split names: `check_configs(...)` (checks 3, 5, 6), `exit_verdict(iforest, rolling, flag_all) -> Verdict`, `format_report(...) -> str` (markdown), `log_final(experiment, name, result, params)` (MLflow, `split="test"`, `final_test=True`).
- `scripts/final_eval_skab.py`: thin wrapper: refusals, load, fit, score, report, MLflow. The only place that reads the test split.
- `tests/test_final_eval.py`.
- `reports/stage1_test_results.md`: written by your run, committed by you.

Changed:
- `src/telltale/anomaly/detector_eval.py`: add `evaluate_at_threshold(scores, labels, threshold) -> DetectorResult` (reports at a given threshold, no selection); `evaluate_scores` calls it after `select_threshold`, so its output is unchanged and the existing tests stay green. Tests added to `tests/test_detector_eval.py`.

No new dependency.

## Run, in order

1. Refusals 1–6 (no data loaded except the manifest and configs).
2. Load training and validation files; fit std floor; checks 5–7 (refit the forest once).
3. Only now load the 7 test files; standardize each with its own first 100 rows (protocol C, training floor).
4. Score: rolling z-score (window and floor from config), fixed z-score (model built from config), Isolation Forest (the refit). Each file's scores are for scored rows only (row 100 on); labels masked the same way.
5. `evaluate_at_threshold` with each config's threshold; flag-all from labels.
6. Print everything; log MLflow runs (experiment `skab-final-test`, `split="test"`, `final_test=True`, one run per detector, params: config values, sklearn version, test file ids; metrics named as in the validation runs: `pooled_*`, `pooled_ap`, `flag_all_*`, `alarm_rate`, `f1_gap_to_flag_all`, per-file `f1_*`, `ap.*`).
7. Write `reports/stage1_test_results.md` (mode `x`, never overwrites).

## Output (stdout and report)

- Header: date, git commit, sklearn version, manifest hash, config file names, the 7 test file ids, scored-row and anomalous-row counts, and the result of each refusal check.
- Headline table, one row per detector (rolling z-score, fixed z-score, Isolation Forest, flag-all): pooled plain P/R/F1 first, point-adjusted P/R/F1 beside it, pooled AP, alarm rate. Flag-all AP is the AP of a constant score, which equals the anomaly share (tested in TAT-39).
- Per-file table: plain F1, point-adjusted F1 and AP per detector, flag-all F1 per file.
- Pooled counts (TP, FP, FN, TN) per detector.
- **Exit criterion line:** `EXIT CRITERION: PASS` or `FAIL`, with both margins: Isolation Forest plain F1 minus rolling z-score, and minus flag-all. PASS needs a strictly larger F1 than both; a tie is FAIL. Printed whatever the outcome.
- Closing line stating the numbers come from the one test run and are reproduced only when you have rerun nothing (the report is itself your run's output; reproduction of a one-time run means checking the code and configs at the recorded commit, since it cannot be rerun for choosing anything).

## Tests (synthetic frames, no raw data)

- `evaluate_at_threshold`: counts at a given threshold by hand; equals `evaluate_scores` when given the selected threshold; does not read any other threshold.
- `exit_verdict`: PASS only if strictly above both; FAIL on tie with either; FAIL if above flag-all but not rolling, and the reverse.
- `check_configs`: names the field that differs (manifest hash, floor, sklearn version, `rows_per_file`).
- `format_report`: contains the PASS/FAIL line, plain F1 columns before point-adjusted, the flag-all row, AP for all rows.
- Source scan: no module in `src/telltale/` calls `split_ids` with `"test"` or loads the test split.
- Existing tests stay green.

## Rehearsal (open question 1)

`--rehearse` runs the whole pipeline, same code path, with the 7 validation files in place of the test files: stdout only, no report file, no MLflow, no clean-tree requirement, banner `REHEARSAL on validation files: not a result`. It lets me and you catch bugs in loading, table formatting and the verdict without touching test data, so the real run is not wasted on a typo.

## The command (you run it, once)

After `uv run ruff check .` and `uv run pytest -rs` pass and the code and plan are committed:

```
uv run python scripts/final_eval_skab.py --rehearse    # optional, validation files, any number of times
uv run python scripts/final_eval_skab.py               # the one test run
```

I will show the final form of this before you run it, together with the prediction questions.

## Learning loop

1. Concept brief before the code: why a threshold fixed on validation and a frozen refit make the test run a measurement, not a search; what "strictly beats" means; why plain F1 comes before point-adjusted.
2. Before the run I ask for your predictions: test plain F1 of Isolation Forest against its validation value (0.734, unreproduced), and whether it passes. I wait.
3. After the run: walk through code and results; answer your questions.
4. and 5. Deferred to the end of Stage 1 (memory), as agreed earlier.

## After the run (drafts, not before)

- **README Results section** from `reports/stage1_test_results.md` only: headline table (plain F1 first, point-adjusted beside, AP), the fixed z-score as an extra row, flag-all row, one line: 12 settings were chosen on 7 validation files and k=100 is the largest window allowed (the 100-row prefix). Every number copied from the report; none from memory or from validation runs.
- **Failure analysis**: which test files and anomaly types it missed and why (open question 3 sets how far I go), tied to H1.1–H1.3 without rewriting the hypotheses. Written as findings, no model changes, nothing re-tuned.
- Rows for `docs/decisions.md` (the one-time-run protocol; the outcome) for you to add or approve.

## Final check

`uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest -rs`, output shown before I hand over the command.

## Decisions (Ganesh, 2026-12-13)

Plan approved, including the validation-threshold check. Answers: 1 yes, `--rehearse`; 2 yes (crash during refusals: rerun; crash after test files are loaded: stop, Ganesh decides and records it in `decisions.md`); 3 **B**: test traces may be opened after the results are saved, labelled post hoc, and nothing is changed or re-run because of it; 4 yes, strictly greater than both, compared on unrounded values, a tie is FAIL; 5 yes, experiment `skab-final-test`, one run per detector, tagged `final_test=true`.

## Open questions (resolved, kept for the record)

1. **Rehearsal flag.** Add `--rehearse` on validation files as above? It adds a few lines and one more code path, but catches formatting and loading bugs before the only test run. Recommended: yes.
2. **If the run crashes.** Crash before step 3 (refusals, validation checks): harmless, rerun after the fix. Crash after test files are loaded: I do not rerun or patch on my own; you decide, and the decision goes into `decisions.md`. The report file is written last, so a crash before it leaves the guard open; the console output of the aborted run is kept in the notes. OK?
3. **Failure analysis scope.** Option A (recommended): only the saved report (per-file numbers, counts) plus the anomaly types and sensor behaviour recorded in Stage 0 findings for train and validation files, with test files named by folder (valve1, valve2, other). Option B: also open the test files' sensor traces to explain misses, labelled post hoc, used for nothing else. CLAUDE.md forbids using test contents to inform modelling; B is allowed only as description and only if you say so. Which?
4. **Strictness.** PASS needs strictly greater plain F1 than both references, on the pooled counts. OK?
5. **MLflow.** Experiment `skab-final-test`, three runs (one per detector, flag-all metrics inside each). OK?
