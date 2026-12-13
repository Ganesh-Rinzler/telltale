# Plan: Isolation Forest (TAT-32)

Parent: TAT-32 (GitHub #41, Stage 1), branch `TAT-32-isolation-forest`. Sub-tickets: TAT-33 (#42) window features, TAT-34 (#43) Isolation Forest with settings chosen on validation, TAT-35 (#44) synthetic anomaly tests. One sub-ticket at a time; after each I stop, list the files, suggest a commit message and wait for "next".

First commit (housekeeping, under TAT-32, docs only, already edited and waiting for you to commit): `docs/decisions.md` (rows for TAT-38 and for "fixed z-score reported, not required"; TAT-39 and TAT-40 rows already existed, so not repeated), `docs/PRD.md` Stage 1 "Changes during this stage", `CLAUDE.md` Git rule. Suggested message: `TAT-32: Docs: record unplanned Stage 1 tickets and reasons`.

## Goal

The Stage 1 model: one Isolation Forest (Liu, Ting & Zhou, 2008) fitted on normal rows of the training files, scoring windowed multivariate features. Settings and threshold are chosen on the 7 validation files. Exit criterion unchanged: beat the rolling z-score and flag-every-row on pooled plain F1 on the test files (TAT-37, not here). The fixed z-score appears in every table as an extra baseline. No test file is loaded anywhere in this parent; there is no code path for it.

## Data roles

| Data | Use |
| --- | --- |
| 21 training files | std floor (as before), and the Isolation Forest fit, normal rows only (`anomaly == 0`), scored rows only (row 100 on) |
| 7 validation files | settings grid, threshold, reporting; synthetic injection (TAT-35) |
| 7 test files | not loaded |

## TAT-33: Window features

`src/telltale/anomaly/features.py`, `tests/test_features.py`.

**Features per row t** (protocol-C-standardized file in, one row of features per row out):
- the 8 standardized sensor values at t;
- for each sensor, over the previous k rows (t-k .. t-1, row t excluded, same window convention as the rolling z-score): mean, std (ddof 1), slope, and the deviation (current value minus window mean). 8 + 4x8 = 40 features. The deviation was added on 2026-12-13 at Ganesh's request: a tree cannot form a difference from separate columns, and it is the signal the z-scores use. No window z-score (deviation divided by std) is added.
- Slope = least-squares slope of the k values against 0..k-1, in standardized units per row, closed form: `sum((i - ibar) * x_i) / sum((i - ibar)^2)`.
- k <= 100 (the unscored prefix), so every scored row has a full window; earlier rows are model inputs, not fitted statistics (decisions.md, 2026-12-08). Rows before row k have no full window: the function returns features for the scored rows only (like the rolling z-score), and raises if k exceeds the prefix.
- No floor on the std feature: trees split on thresholds and need no division. (Open question 3.)

API: `window_features(standardized, scored, k) -> pd.DataFrame` (one row per scored row, columns `<sensor>`, `<sensor>_mean_k`, `<sensor>_std_k`, `<sensor>_slope_k`, `<sensor>_dev_k`), computed with `sliding_window_view` as in `zscore.py`.

**Tests** (hand-made frames):
- no look-ahead: change a later value, every earlier row's features are identical (checked for each feature group); changing row t's own value changes only its raw features and later rows' window features, never row t's window features;
- shapes and column names; length equals `scored.sum()`;
- hand-checkable slope: a sensor equal to `2*i + 5` has slope 2, mean and std worked out by hand; a flat sensor has slope 0 and std 0; a reversed ramp has slope -2;
- mean, std and deviation agree with a naive per-row loop; the deviation of the ramp `2*i + 5` is checked by hand;
- bad inputs raise: k < 2, k > prefix, missing or non-finite values, mask not False-then-True.

## TAT-34: Isolation Forest, settings chosen on validation

`src/telltale/anomaly/iforest.py`, `src/telltale/anomaly/iforest_config.py` (or extend `zscore_config.py`; open question 5), `scripts/select_iforest.py`, `tests/test_iforest.py`, `tests/test_iforest_config.py`, `configs/iforest.json` (written by the first run).

**Training rows, equal weight per file.** Features are computed on each whole training file first (windows use real earlier rows), then rows are sampled: the candidate rows are the scored rows with `anomaly == 0`; every training file contributes exactly `m` of them, drawn without replacement with a seeded generator; `m` = the smallest candidate count among the 21 training files. I checked the counts on training files only: smallest 296, the anomaly-free file 9,305 of 21,337 in total. So `m = 296` and the fit has 21 x 296 = 6,216 rows. Reason: same as for the fixed z-score, one file would otherwise hold 40% of "normal"; cost: the anomaly-free file's rows are mostly unused, and most other files use about half their normal rows. `m` is computed, not tuned, and logged. (Open question 1 has the alternative.) The generator is seeded with 2026 (as the manifests) and files are taken in sorted-id order, so the sample does not depend on dict order.

**Model.** `sklearn.ensemble.IsolationForest(n_estimators, max_samples, random_state=2026, contamination="auto", max_features=1.0, bootstrap=False)`. The score is `-score_samples(X)` so higher means more anomalous, which is what `select_threshold` expects (`score >= threshold`). `contamination` only moves sklearn's own cut-off, which we do not use.

**Grid (for your OK before I run anything):** k in {10, 30, 100} x n_estimators in {100, 300} x max_samples in {256, 1024} = 12 settings, one run each. `max_samples` cannot exceed the 6,216 fit rows, and neither value does. Fixed, not searched: seed 2026, the floor and window from the manifest, features as above.

**Selection.** For each setting: fit on training, score all 7 validation files, `select_threshold` (pooled plain F1, as for the z-scores), report. The winner has the highest pooled plain F1; ties go to the simpler setting, in this order: smaller k, then fewer trees, then smaller `max_samples`. Exact equality is the tie rule, as in `choose_window`. If a setting's best threshold collapses to flag-every-row (as the rolling z-score's did), the flag-all line and the "equals flag-every-row" note show it, the rule does not change, and I will say so in the walkthrough.

**Report**, like the z-score scripts (shared `evaluate_scores`, `format_result`, `log_result`): pooled plain and point-adjusted P/R/F1, flag-all row, pooled AP, alarm rate, F1 gap to flag-all, per-file table. After the 12 settings, one comparison table on the same 7 validation files with the chosen Isolation Forest, the rolling z-score (from `configs/zscore.json`: window and threshold read from the config, not re-chosen) and the fixed z-score (from `configs/zscore_fixed.json`), plus the flag-all row. The z-score rows are recomputed from their configs on the validation files, so they use the frozen settings and nothing is chosen again. A mismatch between the config and what the code computes is not expected; if I see one I will say so.

**Config** `configs/iforest.json` (settings only, no metrics; written only if missing, otherwise compared and `--force` rewrites, as for the z-scores): `k`, `n_estimators`, `max_samples`, `random_state`, `rows_per_file` (m), `sampling_seed`, `contamination`, `max_features`, `bootstrap`, `threshold`, `sklearn_version`, `std_floor` per sensor and `floor_fraction`, `window_rows`, `feature_set` (a short name and version, e.g. `"window-v1: raw, mean, std, slope, dev"`), `fit_rule` (text: training files, `anomaly == 0`, scored rows, equal rows per file), `objective`, `selected_on`, `manifest_sha256`. TAT-37 refits from the training files with these and must reproduce the validation threshold's scores; the stored threshold only makes sense for a refit that is deterministic, so TAT-37 first checks that a refit gives the same validation scores as at selection time (I will note that in the TAT-37 plan; same sklearn version is the condition recorded here).

**MLflow:** experiment `skab-iforest`, one run per setting, `split="validation"`, params `variant`-style tags as for the fixed z-score (`k`, `n_estimators`, `max_samples`, `random_state`, `rows_per_file`, `n_fit_rows`, `n_train_files`, `feature_set`, `eval_version=2`, std floors), metrics with the same names as the z-score runs (`pooled_*`, `pooled_ap`, `flag_all_*`, `alarm_rate`, `f1_gap_to_flag_all`, per-file `f1_*`, `ap.*`) so experiments compare directly.

**Tests** (synthetic frames; no raw data; sklearn is fast on small arrays):
- training rows: each file contributes exactly `m` rows; `m` is the smallest candidate count; anomalous rows and prefix rows never appear (marked values); same seed gives the same rows, a different seed a different sample; a file with no candidate rows raises; the sample does not depend on the dict order;
- fit is deterministic: two fits with the same settings give identical scores;
- score direction: a point far from a cluster of training points scores higher than a point inside it;
- scores align with `labels[scored]` (length equals `scored.sum()`);
- selection rule: the tie order (smaller k, fewer trees, smaller `max_samples`) on hand-made results; the best F1 wins over a simpler setting;
- config: round trip, refuses to overwrite without `force`, names changed fields, rejects extra or missing keys;
- the z-score tests and `evaluate_scores` tests stay green (no change to shared code beyond what is needed).

## TAT-35: Synthetic anomaly tests

`src/telltale/anomaly/synthetic.py`, `scripts/run_synthetic.py`, `tests/test_synthetic.py`.

**Where it injects.** Validation files only. A validation file keeps its rows up to (not including) its first real anomaly row; the rest is cut off, so no real anomaly is in the data. Only files with at least 150 scored rows left after the cut are used, and the script prints which files were used and which skipped (the shortest normal prefix is 104 rows, so some files may be skipped). Injection happens in the standardized data, in units of sigma, defined per sensor as the fitted normal std from the training files, i.e. the fixed z-score statistics in `configs/zscore_fixed.json` (`max(std, zscore_floor)`, as the fixed z-score uses), so a flat sensor cannot get an absurdly large injection. Injection is into scored rows only, after the first 100 rows plus room for a full window; the first 100 rows are never changed.

**Types, set magnitudes** (open question 4 for the numbers), each into ONE sensor per injection, chosen with the seed (sigma is that sensor's, as above):
- spike: one row, +m sigma; m in {2, 4, 8};
- level shift: +m sigma from onset to the end of the kept file; m in {1, 2, 4};
- drift: a linear ramp from 0 to m sigma over 50 rows, then back to 0 (a slow excursion, not a permanent offset); m in {1, 2, 4};
- noise burst: added Gaussian noise with std m sigma over 20 rows; m in {1, 2, 4}.
Injected rows are labelled 1; all other rows 0 (the file has no other anomalies by construction). 5 injections per file per type and magnitude, each in its own copy of the file, at a seeded random position (>= 30 rows from the end for non-shift types, so the segment fits).

**Scoring.** The chosen Isolation Forest (refit from the training files with `configs/iforest.json`; the stored threshold applies only if the refit reproduces the selection-time scores, which the script checks first), the rolling z-score and the fixed z-score from their configs. Window features and rolling windows are computed on the injected series (they are causal, so injection only affects the injected rows and later rows).

**Reported separately from real results**, by type and magnitude, never pooled with them and with its own heading and MLflow experiment `skab-iforest-synthetic` (`split="validation"`, tag `synthetic=true`):
- AP of injected rows against clean rows (threshold-free, so a threshold that flags everything cannot flatter a detector);
- recall of injected rows at the detector's stored real-data threshold, and the alarm rate on clean rows of the same files at that threshold, side by side, because recall alone is empty when the threshold collapses;
- event hit rate: share of injections with at least one injected row flagged (plain, not point-adjusted, and labelled as event-level).
The by-type tables test H1.3 (z-score catches spikes well, drift poorly).

**Tests:** the injector only changes the intended rows (everything else byte-identical); labels mark exactly the injected rows; the first 100 rows never change; same seed gives the same injection; magnitudes are exact on a flat series (spike height, shift size, drift peak, noise burst std within tolerance over many draws); never touches rows after the cut or a row labelled anomalous; raises on a file too short; a file's injection never reads test files (no code path: functions take frames, the script takes validation ids from the manifest only).

## Learning loop

- Concept brief before each of TAT-33, TAT-34, TAT-35.
- Before each run (`select_iforest.py`, `run_synthetic.py`) I ask for your predictions and wait. Likely questions: does the Isolation Forest's best validation F1 beat flag-all, and by how much compared with the fixed z-score; which `k` wins; does the chosen threshold collapse to flag-every-row; on synthetic data, which type does the rolling z-score miss.
- After each run: walkthrough, then one change-and-predict and the explain-back questions. Steps 4 and 5 are deferred to the end of Stage 1 by the earlier decision (memory), unless you want them per sub-ticket now.
- Every number I show is marked unreproduced until you rerun the script. No numbers go into docs or README.

## Final check

`uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest -rs`, output shown at the end.

## Open questions (answered by Ganesh 2026-12-13: 1 OK; 2 OK; 3 add deviation, 40 features; 4 OK, sigma = fixed z-score std, one sensor per injection; 5 OK; 6 OK; 7 n/a)

1. **Equal rows per file.** `m` = the smallest file's normal scored rows (296), 6,216 fit rows, as above. Alternative: a larger fixed `m` (e.g. 500) where files with fewer rows give all they have (not exactly equal weight), or sampling with replacement. OK with 296?
2. **Grid.** k {10, 30, 100} x trees {100, 300} x `max_samples` {256, 1024}, tie order smaller k, fewer trees, smaller `max_samples`. OK, or change?
3. **Features.** (Answered: add the deviation group, 40 features, no other change.)
4. **Synthetic magnitudes and sizes.** Numbers above (spike {2,4,8}; shift, drift, burst {1,2,4}; drift over 50 rows; burst 20 rows; 5 injections per file and cell) are my guess. Change?
5. **Config module.** Put `IForestConfig` in `zscore_config.py` (a catch-all name) or a new `iforest_config.py`? I propose a new file, reusing the same write/read/differences logic by moving it to a neutral module name later only if you ask.
6. **Truncating validation files for synthetic tests** at their first real anomaly (so injected and real anomalies never mix), skipping files with fewer than 150 scored rows left. OK?
7. **Dependency.** `scikit-learn` is already declared (decisions.md, 2026-12-13); no new dependency is needed.
