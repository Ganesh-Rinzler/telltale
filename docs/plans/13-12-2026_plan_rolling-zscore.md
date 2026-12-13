# Plan: Rolling z-score baseline (TAT-29)

Parent: TAT-29 (GitHub #38, Stage 1), branch `TAT-29-rolling-zscore`. Sub-tickets in order: TAT-30 (#39), TAT-31 (#40). After each one I stop, list the files, suggest a commit message and wait for "next". TAT-37 (not in this plan) runs the chosen settings once on test.

## Goal

The Stage 1 baseline: a rolling z-score detector, plus the choice of its window and threshold on the 7 validation files only. No test file is loaded anywhere in this ticket. Training files are used only to fit the std floor (already defined in `telltale.anomaly.preprocess`).

## Reused harness (no changes planned)

- `telltale.anomaly.preprocess`: `protocol_window`, `fit_std_floor`, `standardize_file` (returns standardized sensors and the scored mask).
- `telltale.eval.metrics`: `score_files` (pooled and per-file P/R/F1, plain and point-adjusted), `confusion_counts`, `precision_recall_f1`.
- `telltale.eval.tracking`: `tracked_run` (checks manifest hashes, tags commit and split).
- `telltale.data.splits`: `load_manifest`, `split_ids`; `telltale.data.skab`: `load_skab_file`.

## TAT-30: Rolling z-score detector (core, learning loop)

**Files**
- `src/telltale/anomaly/zscore.py` (new).
- `tests/test_zscore.py` (new).

**Approach**
- `rolling_zscore_scores(standardized, scored, window, floor) -> np.ndarray`.
  - Input: the protocol-C-standardized sensors (all rows) and the scored mask from `standardize_file`. Labels are not passed in.
  - For each sensor and row t: `z_t = (x_t - mean(x[t-w:t])) / max(std(x[t-w:t]), floor)`. The window is the `w` rows before t; row t and later rows are never in it. Std uses ddof = 1, as in `preprocess`.
  - Score per row = max over the 8 sensors of `|z|`.
  - Output: scores for the scored rows only, so its length is `scored.sum()` and it lines up with `labels[scored]`. The unscored rows get no score and no entry.
- The window may reach back into the unscored first 100 rows (they are earlier rows, so they are inputs, not fitted statistics). The first scored row, t = 100, then has a full window as long as `w <= 100`.
- Checks (raise `ValueError`): `window < 2` (std needs two rows); the mask is not "all False, then all True"; `window` larger than the unscored prefix (the first scored row would not have a full window; this ties `w <= 100` to the manifest, not to a hard-coded 100); `floor` not positive and finite; missing values.
- Implementation: `numpy.lib.stride_tricks.sliding_window_view` or pandas `rolling(w).mean().shift(1)`; I will pick whichever is clearer to read, then check them against each other once in a test.

**Tests (synthetic series only, no files)**
- Step change: a sensor with small noise jumps by a large amount at row k. The score at k is large, then falls as the window absorbs the new level. It is back to a low value once k is more than `w` rows behind (both std and mean are then from the new level).
- Flat sensor: a constant sensor gives window std 0. With the floor the score is finite and equals `|x - mean| / floor`. A small step on it does not produce a huge score.
- No look-ahead: change one future value; every score at an earlier row is identical (compared exactly).
- Hand-checked value: a 5-row window with known mean and std gives a z worked out in the test comment.
- Max over sensors: a spike in one sensor sets the score even when the other seven are quiet.
- Mask and length: output length equals `scored.sum()`; first score uses rows `[t-w, t)` only.
- Errors: `w` above the prefix, `w = 1`, bad mask, non-positive floor, NaN.

**Open question 1 (floor unit).** The floor in the z-score denominator acts on already standardized data, so it is in standardized units, not raw units. The raw-unit floor from `fit_std_floor` is not the same number. Proposal: one scalar `ZSCORE_FLOOR = 0.1` (`FLOOR_FRACTION` from `preprocess`: "no sensor is quieter than a tenth of a typical first-window spread", which is 1 after standardization). It is fixed now, before any run, and not tuned. If you prefer it as a setting chosen on validation, say so; that adds a second search axis.

**Learning loop (steps 1–3 now; 4–5 deferred to the end of Stage 1)**
Concept brief first. Prediction before the first run (I will ask for the score at the step, and how many rows after the step it takes to fall below, e.g., 3). Walkthrough after. Step 4 and 5 items will be appended to the deferred list.

## TAT-31: Window and threshold selection on validation (core, learning loop)

**Files**
- `src/telltale/eval/threshold.py` (new): `select_threshold(scores, labels) -> ThresholdChoice`, the pooled-F1 search, kept in `src/` so it is tested. It takes per-file score and label arrays for the scored rows and knows nothing about splits.
- `tests/test_threshold.py` (new).
- `scripts/select_zscore.py` (new, thin wrapper).
- `configs/zscore.json` (new, committed): the settings TAT-37 will run once on test.

**Threshold search**
- Alarm rule: `score >= threshold`. Candidates: every distinct pooled validation score. One sort and cumulative counts give pooled TP/FP/FN for every candidate in O(n log n); no loop over thresholds with `confusion_counts`. Each file's counts come from its own rows, then are summed, so this equals `score_files(..., adjusted=False)` pooled F1; a test checks that against a brute-force loop on small data.
- Objective: pooled plain F1 (the decision from TAT-24).
- Ties between thresholds with identical F1: the larger threshold (fewer alarms). Open question 2.
- Changed while coding: a best F1 of 0 cannot happen with a positive in the pool (the lowest candidate alarms every row, so TP = all positives), so the planned warning is dropped. The function raises only if the pool has no anomalous rows.
- Changed while coding: to keep the script thin and the logic tested, two more `src/` modules were added: `src/telltale/anomaly/zscore_select.py` (`evaluate_window`, `choose_window`) and `src/telltale/anomaly/zscore_config.py` (write/read the config), with `tests/test_zscore_select.py` and `tests/test_zscore_config.py`. `CONFIGS_DIR` added to `config.py`. The optional raw-data end-to-end test was dropped: the script run is that check.

**Script flow** (`uv run python scripts/select_zscore.py`)
1. Load the frozen SKAB manifest; `window_rows = protocol_window(manifest)`.
2. Training files: load, drop labels, `fit_std_floor` (training only). Validation files: only `split_ids(manifest, "validation")`. The script has no code path for the test split; `tracked_run` is always called with `split="validation"`.
3. Standardize each validation file (`standardize_file`). Labels are taken with the same mask: `labels[scored]`.
4. For `w` in {10, 30, 60, 100}: score the 7 files, choose the threshold, compute pooled plain and point-adjusted P/R/F1 at that threshold, and the per-file table (plain and adjusted F1; diagnostic only).
5. Final choice: highest pooled plain F1; ties go to the shorter window (exact equality of the F1 values). A `w` above the protocol window raises (from TAT-30).
6. One MLflow run per `w`, experiment `skab-zscore`, `split="validation"`. Params: `window`, `zscore_floor`, `floor_fraction`, `std_floor.<sensor>`, `window_rows`, `n_train_files`, `n_validation_files`, `threshold`. Metrics: pooled plain and adjusted P/R/F1, per-file plain F1 (named `f1_plain.<file>`). No random seed is involved (the method is deterministic); logged as a param `deterministic=true` so the run record says why there is none.
7. Print a table: per `w`, threshold, pooled plain and adjusted P/R/F1, then the per-file table for each `w`. Everything printed is marked "unreproduced".
8. Write `configs/zscore.json` with the chosen settings only: `window`, `threshold`, `zscore_floor`, `floor_fraction`, `window_rows`, `objective` ("pooled plain F1"), `selected_on` ("validation"), `manifest_sha256` of `skab.json`. No metrics in it. The script refuses to overwrite an existing config unless `--force` is given, so a later run cannot silently change what TAT-37 will use.

**Open question 3 (config folder).** `configs/` is not in the repo layout in `CLAUDE.md`. OK to add it (JSON files only; `CLAUDE.md` layout line updated in this ticket, plain config, no metrics)? Alternative: `data/splits/` is off limits, so I would put it under `src/telltale/anomaly/` as package data; I prefer `configs/`.

**Tests**
- `select_threshold`: hand-made 2-file example with the best threshold worked out in a comment; ties go to the larger threshold; equals brute force; all-equal scores; a file with no anomalous rows still adds its false alarms; empty input and mismatched lengths raise.
- Config writing/reading (small helper in `src/`): round trip; refuses to overwrite.
- No test needs raw data except one optional end-to-end check that skips when raw data are missing (`_require_raw` pattern) and uses training and validation files only.

**Learning loop (steps 1–3 now; 4–5 deferred)**
Concept brief (why a threshold chosen on validation, what pooled F1 does with a flat F1 curve). Before running the script I ask for your predictions: (a) which `w` wins, (b) is the pooled plain recall low and point-adjusted F1 much higher (H1.1), (c) whether the chosen threshold is large or small in z units. After the run: predictions vs results; every number marked unreproduced until you rerun the script yourself.

## Final check

`uv run ruff check .` and `uv run pytest -rs`, output shown (`ruff format --check .` too, because CI runs it).

## Decisions (Ganesh, 2026-12-13)

Plan approved; all four proposals accepted: z-score floor fixed at 0.1 in standardized units (not tuned); threshold ties go to the larger threshold; `configs/` added (with the `CLAUDE.md` layout line, in TAT-31); candidates are observed validation scores with `score >= threshold`.

## Open questions (resolved, kept for the record)

1. Floor in the z-score denominator: scalar 0.1 in standardized units, fixed, not tuned (proposal above)?
2. Threshold ties: larger threshold (proposal), or the smaller?
3. New `configs/` folder for `configs/zscore.json`?
4. Alarm rule `score >= threshold` with candidates at observed scores, which picks a threshold equal to a validation score and so is slightly optimistic on validation. Fine for a baseline, or do you want the midpoint between neighbouring scores?
