# Plan: Fixed z-score variant (TAT-40)

Parent: TAT-40 (GitHub #53, Stage 1), branch `TAT-40-fixed-zscore`. No sub-tickets: every commit uses `TAT-40`. After each natural piece of work I stop, list the files, suggest a commit message and wait for "next".

## Goal

The PRD's comparison baseline: a **fixed** z-score, with statistics learned once from normal training data, instead of a rolling window. It answers one question: is the rolling z-score's collapse to flag-every-row specific to the rolling window? The rolling window absorbs a sustained level shift; a fixed reference cannot, so if the fixed score still collapses, the weakness is in the data and the scoring, not only in the window.

Reports exactly like `select_zscore.py` after TAT-39: pooled plain and point-adjusted P/R/F1, pooled AP, per-file F1 and AP tables (diagnostic only), alarm rate, the flag-every-row row, and the F1 gap to it. No test file is loaded. Training files: fitting only. Validation files: threshold and reporting only.

## Design

**Input.** Protocol-C-standardized files, using the existing preprocessing and raw-unit std floor (`standardize_file`, `fit_std_floor`). Each file, training or validation, is standardized with its own first 100 rows; those rows are never scored.

**Fit** (training files only, equal weight per file; decided, see Decisions). For each training file and sensor, take the standardized values over the **normal rows after the first window** (`anomaly == 0`, row index >= `window_rows`); `m_f` is their mean and `v_f` their variance (ddof = 1). With K training files:

- fitted mean = average of the per-file means: `mean(m_f)`;
- fitted variance = average within-file variance + variance of the per-file means: `mean(v_f) + var(m_f)` (the second term with ddof = 0, since the K files are the whole set, not a sample of files); fitted std = its square root.

Every file counts once. The reason: the anomaly-free file alone is roughly 40% of the normal rows, so pooling rows would make "normal" mostly that one file, while the files that have anomalies (the ones that look like validation and test) would barely count. The between-file term keeps the level differences between files in the fitted spread, which is what a new file will also show. A training file with fewer than 2 normal rows after the window raises. The anomaly-free file is one of the 21 and counts once like the others. `changepoint` is not used.

**Are the first 100 rows in the fit? No (proposal, open question 1).** Reason: each file's first 100 rows are standardized with themselves, so by construction they have mean 0 and std 1 (or less, for floored sensors) in every file. They would pull the fitted mean toward 0 and the std toward 1 because of the preprocessing, not because normal behaviour looks that way. The rows we score are rows 100 and later, so the fit should describe the same kind of rows. The fitted std then answers a real question: how far do normal rows after the first window wander, measured in first-window spreads?

**Score** per scored row: `max over sensors of |x - mean| / max(std, floor)`, where `x` is the standardized value, and the floor is the same scalar as for the rolling variant: `ZSCORE_FLOOR = 0.1` in standardized units, applied to the fitted std (open question 2: one rule, same value, still not tuned). The score of a row depends only on that row and the fitted numbers; no window, no earlier or later rows, so there is no look-ahead to guard against.

**Threshold.** `select_threshold` (pooled plain F1 on the 7 validation files, `score >= threshold`, ties to the larger threshold), unchanged. There is no window to choose, so there is one result, not four.

**Configuration file** `configs/zscore_fixed.json`: per-sensor fitted `mean` and `std` (dicts), `zscore_floor`, the raw-unit `std_floor` per sensor and `floor_fraction` (so a test run can standardize without loading training files, and a rerun can check them), `threshold`, `window_rows`, `objective`, `selected_on`, `manifest_sha256`. Settings only, no metrics. Same behaviour as the rolling config: written if missing; if it exists, nothing is written and the script prints whether the chosen settings match; `--force` is the only way to rewrite it. TAT-37 can then run it once on test without choosing anything.

**MLflow.** Sibling experiment `skab-zscore-fixed` (open question 4), `split="validation"`, params `variant=fixed`, `eval_version=2`, the fitted `fit_mean.<sensor>` and `fit_std.<sensor>`, `n_fit_rows`, `zscore_floor`, the raw-unit floors, `threshold`; metrics with the same names as the rolling runs (`pooled_*`, `pooled_ap`, `flag_all_*`, `alarm_rate`, `f1_gap_to_flag_all`, per-file `f1_*`, `ap.*`) so the two experiments compare directly. `tracked_run` has fixed tags, so `variant` is a param (as with `eval_version` in TAT-39).

## Files

New:
- `src/telltale/anomaly/fixed_zscore.py`: `FixedZscore` (per-sensor `mean`, `std`, `floor`, `n_rows`), `fit_fixed_zscore(files, floor)` taking prepared training files (standardized sensors, scored mask, all-row labels), `fixed_zscore_scores(model, standardized, scored)` returning one score per scored row, aligned with `labels[scored]` as in the rolling detector.
- `src/telltale/anomaly/detector_eval.py`: the shared evaluation core taken out of `zscore_select.py`: `DetectorResult` (threshold, plain, adjusted, ranking, flag_all), `evaluate_scores(scores, labels)` (select threshold, then plain, point-adjusted, AP and flag-all reports), `alarm_rate`, `f1_gap_to_flag_all`, `equals_flag_all`.
- `src/telltale/anomaly/prepare.py`: loading and preparing files so the two scripts share it: `load_sensors(file_ids, raw_dir)`, `prepare_files(file_ids, window_rows, std_floor, raw_dir) -> dict[str, PreparedFile]` (standardized sensors, scored mask, all-row labels). The caller decides which ids come in; the module knows no split names.
- `src/telltale/anomaly/report.py`: `format_result(result, title)` and `log_result(...)`, the printing and MLflow logging that `select_zscore.py` has now, made generic over `DetectorResult` (a title line instead of the hard-wired `w=...`).
- `scripts/select_zscore_fixed.py` (thin wrapper), `tests/test_fixed_zscore.py`, `tests/test_detector_eval.py`, `tests/test_report.py`.
- `configs/zscore_fixed.json` (written by the first run).

Changed:
- `src/telltale/anomaly/zscore_select.py`: `WindowResult` becomes `DetectorResult` plus `window`; `evaluate_window` calls `evaluate_scores`. The helper names stay importable from this module, so existing tests keep working.
- `scripts/select_zscore.py`: uses `prepare.py` and `report.py`. Its output and MLflow metric names do not change, and neither do `configs/zscore.json` or the choice rule. I check this by running it once (no `--force`) and comparing with the printed table you already have (same numbers expected; still unreproduced until you rerun).
- `src/telltale/anomaly/zscore_config.py`: add `FixedZscoreConfig`; `write`, `read` and `differences` become generic over the config class (the existing `ZscoreConfig` calls keep working).
- `docs/decisions.md`: rows for the fixed variant (fit on normal training rows after the first window; floor and threshold rule; sibling experiment). No numbers.

## Tests (synthetic frames, hand-made arrays; no raw data)

- **Fit by hand:** two small training files with known normal values and different lengths: the fitted mean is the average of the two file means, and the fitted variance is `mean(v_f) + var(m_f)`, worked out in a comment; a long file does not outweigh a short one (checked against the row-pooled value, which differs).
- **Rows used:** rows labelled anomalous are excluded; the first `window_rows` rows are excluded (changing a value in the prefix changes nothing); an all-anomalous sensor set raises; a missing value raises; sensor columns that differ between files raise.
- **Floor:** a flat sensor gets std 0 from the fit, so the floor is used and the score stays finite (`|x - mean| / floor`).
- **Score by hand:** `|x - mean| / std` for one sensor; max over sensors; negative deviations count; output length equals `scored.sum()`.
- **Row independence:** permuting the rows permutes the scores; changing one row changes only that row's score.
- **Evaluation core:** `evaluate_scores` agrees with the old `evaluate_window` numbers on the same synthetic files; the flag-all collapse case (all scores equal) reports `equals_flag_all`.
- **Config:** round trip with nested dicts; refuses to overwrite without `force`; `config_differences` names changed fields (also inside the stats).
- **Report:** `format_result` contains the flag-all row, the AP line, the alarm rate and the gap, and prints the "equals flag-every-row" line only on identical counts.
- **Unchanged behaviour:** the existing tests for the rolling selection, metrics and config stay green.

## Learning loop

Steps 1–3 now; 4–5 deferred to the end of Stage 1 (list in memory).
1. Concept brief before the code.
2. Before running the script I ask for your predictions: the fixed z-score's pooled AP and plain F1 on validation compared with the rolling z-score (rolling AP about 0.40–0.46 and F1 at the flag-all level, both unreproduced), and whether it also collapses to flag-every-row.
3. After the run: predictions vs results, walkthrough.
4. (Deferred) one change-and-predict, e.g. fit with the first 100 rows included, or the floor changed.
5. (Deferred) two or three explain-back questions, e.g. why the first 100 rows are left out of the fit, why the fit uses training files only, why a collapse here would point away from the window.

## Final check

`uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest -rs`, output shown. Every number printed is unreproduced until you rerun the script.

## Decisions (Ganesh, 2026-12-13)

Plan approved with these answers:
1. The first 100 rows are left out of the fit.
2. Same fixed floor, 0.1 in standardized units, not tuned.
3. **Equal weight per training file, not pooled rows**: the anomaly-free file alone is roughly 40% of the normal rows. Fitted mean = average of per-file means; fitted variance = average within-file variance + variance of the per-file means. Recorded here and in `decisions.md`. (Detail I chose: within-file variance with ddof = 1, as in the preprocessing; the variance of the per-file means with ddof = 0, since the K files are the whole set. Say so if you want ddof = 1 there too.)
4. Sibling experiment `skab-zscore-fixed`, param `variant=fixed`.
5. Refactor yes, as a **separate first commit**. Check: `select_zscore.py` prints an identical table before and after (run once before touching anything, once after; each run adds 4 MLflow runs). The fixed-variant code starts only after that commit.
6. The raw-unit `std_floor` per sensor goes in the config.

## Open questions (resolved, kept for the record)

1. **Fit rows.** Leave the first 100 rows out of the fit (my proposal, reason above), or include them?
2. **Floor.** The same scalar `ZSCORE_FLOOR = 0.1` in standardized units on the fitted std, fixed, not tuned. OK? (With pooled fitting on thousands of rows only a flat sensor would reach it.)
3. **Pooling.** Fit pooled over all normal rows (file length weights the result) rather than giving each training file equal weight. OK? (Outcome: equal weight per file.)
4. **MLflow name.** Sibling experiment `skab-zscore-fixed` with param `variant=fixed` (my call), instead of the same experiment as the rolling runs. OK?
5. **Shared code.** Move the evaluation core, file preparation and printing/logging out of `select_zscore.py` into `src/` modules (listed above) so both scripts share them, which touches `select_zscore.py` and `zscore_select.py` without changing their output. The alternative is to copy about 120 lines into the new script. OK to refactor?
6. **Config contents.** Include the raw-unit `std_floor` per sensor in `configs/zscore_fixed.json`, not only the fitted mean and std, so the config is self-contained for TAT-37. OK?
