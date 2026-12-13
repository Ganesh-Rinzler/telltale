# Plan: Evaluation harness and CI (TAT-24)

Parent: TAT-24 (GitHub #33, Stage 1), branch `TAT-24-eval-harness-ci`. Sub-tickets in order: TAT-25 (#34), TAT-26 (#35), TAT-27 (#36), TAT-28 (#37). After each one I stop, list the files, suggest a commit message and wait for "next".

## Goal

Build the parts of the Stage 1 harness that every later detector and stage 2 reuse: CI, the metrics, protocol C preprocessing with a minimum-spread guard, and an MLflow helper that records what was run on which data. This ticket has no detector code, and no SKAB test file is loaded anywhere in it.

Baseline before starting (2026-12-10, `d9c0ed4`): `ruff check` clean, `ruff format --check` clean (35 files), `pytest` 168 passed, 0 skipped (raw data present locally).

## TAT-25: Current stage and GitHub Actions CI (boilerplate)

**Files**
- `CLAUDE.md`: "Current stage: Stage 1 — anomaly detection on SKAB."
- `.github/workflows/ci.yml` (new).

**Approach**
- Triggers: `push` and `pull_request` on branches `dev` and `main`. Pushes to ticket branches do not run CI on their own; the PR into `dev` does.
- One job on `ubuntu-latest`: `actions/checkout@v7`, `astral-sh/setup-uv@v10.4.2` (exact tag; changed from `@v10` in TAT-38, because setup-uv has no floating tag after v7) with caching on (keyed on `uv.lock`), then `uv sync --locked`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest -rs`. Python comes from `.python-version` through uv; no separate setup-python step.
- `permissions: contents: read`, and a `concurrency` group that cancels an older run on the same branch.
- Raw data: nothing downloads it in CI. Existing raw-data tests already skip with a reason (`_require_raw`, `test_skab_source.py`); frozen-manifest tests (existence, validity, overlap, hashes) do not depend on raw data and must run. Before handing over, I check this locally by running pytest with the raw folders hidden through an environment override, see open question 1. The `-rs` output in CI then lists each skip and its reason.

**Check:** the first CI run on the PR. Expected in CI: the raw-data checks skip (listing, rebuild, final-test file hashes, SKAB source file hashes), everything else passes.

## TAT-26: Metrics (core, learning loop)

**Files**
- `src/telltale/eval/__init__.py`, `src/telltale/eval/metrics.py` (new).
- `tests/test_metrics.py` (new).

**Approach**
- Inputs: `y_true` and `y_pred`, one-dimensional, same length, non-empty, boolean or 0/1 integers (anything else raises). One call covers one file's scored rows; masking out the 100 unscored rows is the caller's job (TAT-27 returns that mask).
- `confusion_counts(y_true, y_pred) -> Counts(tp, fp, fn, tn)`, and `precision_recall_f1(counts) -> Scores(precision, recall, f1)`. Working from counts makes pooling across files exact.
- `segments(y_true)`: start and end of each maximal run of anomalous rows.
- `point_adjust(y_true, y_pred)`: for every true segment that has at least one flagged row, flag the whole segment. Rows outside segments are unchanged, so false positives stay. Applied per file, before pooling, so a segment never crosses a file boundary.
- `score_files(pairs, adjusted=False)`: the cross-file aggregate (see the decision below).

**Edge cases (defined, documented in the module docstring, each tested)**

| Case | Result | Why |
| --- | --- | --- |
| No predicted positives (TP + FP = 0) | precision 0.0 | The detector said nothing; it earns no precision. sklearn's default `zero_division` gives the same value. |
| True positives exist but none are found (TP = 0) | recall 0.0, F1 0.0 | Ordinary formula. |
| Precision + recall = 0 | F1 0.0 | Avoids 0/0. |
| No actual positives (TP + FN = 0) in one file | per-file recall and F1 undefined: raise `ValueError` | A file with no anomaly has no recall. Today every validation and test file has one anomaly segment and `anomaly-free` is in train, so this only fires on a mistake. Under pooling the file is fine as long as the pool has positives. |
| Pool has no actual positives | raise `ValueError` | Same reason. |
| Empty arrays, length mismatch, values other than 0/1 | raise `ValueError` | Fail loudly. |

**Decision needed: aggregation across files**

| Option | Pros | Cons |
| --- | --- | --- |
| A. Pool: add TP, FP, FN over all scored rows of all files, then compute once (micro) | One confusion matrix, so the numbers can be checked by hand. No undefined per-file cases. A threshold chosen on validation maximises exactly this number. The test files are similar in length (923–1,154 rows), so no file dominates by size. | A file where the detector floods false positives weighs on everyone. Hides a detector that is perfect on six files and useless on one. |
| B. Mean of per-file F1 (macro) | Each experiment counts equally. Spread across files (min, median) comes for free, which matters with only 7 test files. | With 7 files the mean is noisy. Needs the per-file edge-case rules above (a silent file scores 0). The mean of F1 is not the F1 of anything, so it cannot be rebuilt from one table of counts. Choosing a threshold on it is a bumpier objective. |
| C. Pool as the headline, per-file F1 table beside it as a diagnostic | Headline is A; B's view of spread is still reported. | Two numbers to explain; the headline must be fixed before any results, which this decision does. |

My recommendation: **C**, with pooled plain F1 as the headline (and the threshold objective). The per-file table is reported, never used to select.

**Tests (hand-checkable arrays)**
- Counts and P/R/F1 on a 10-row example worked out in the test comment.
- Every edge case in the table.
- `segments`: no anomaly, one, two, a segment at the very start, one at the very end.
- Point adjustment: one hit in a segment fills it; a missed segment stays missed; false positives outside segments survive.
- **Inflation case:** 2 segments of 50 rows in 200 rows; the detector flags 1 row in each segment plus 2 false positives. Plain: P = 0.5, R = 0.02, F1 ≈ 0.039. Point-adjusted: P = 100/102, R = 1.0, F1 ≈ 0.990.
- Pooling: two files with known counts; pooled F1 equals the F1 of the summed counts and differs from the mean of per-file F1. Point adjustment is applied per file, not after concatenation.

**Learning loop:** concept brief first; prediction before the first run (including the plain and point-adjusted F1 of the inflation case before seeing the test); walkthrough; one change (e.g. move one of the two hits out of its segment) with a predicted effect; 2–3 explain-back questions.

## TAT-27: Protocol C preprocessing with minimum-spread guard (core, learning loop)

**Files**
- `src/telltale/anomaly/__init__.py`, `src/telltale/anomaly/preprocess.py` (new).
- `tests/test_preprocess.py` (new).

**Approach**
- `protocol_window(manifest) -> int`: reads `standardization_window_rows` and `unscored_prefix_rows` from the frozen manifest's `protocol` block; raises if they differ, because the code assumes the rows used for statistics are exactly the rows never scored. The value 100 is not written anywhere in `src/`.
- `standardize_file(sensors, window_rows, std_floor) -> (standardized, scored_mask)`:
  - mean and std (ddof = 1, the pandas default) of each sensor over the first `window_rows` rows;
  - std used = max(std, floor for that sensor);
  - returns the standardized sensors (same index and columns) and a boolean mask, False for the first `window_rows` rows, True after;
  - raises if the file has no rows after the window, if any value is missing, or if a sensor has no floor.
- Labels are not passed in and not read.
- `first_window_stds(frames, window_rows)`: per-sensor first-window std for each file given. `fit_std_floor(...)` turns that into the floor (rule decided below). The caller passes training frames; nothing in this module knows split names, so it cannot reach for test files.

**Decision needed: how to set the floor** (from training files; validation files only as a check, never test)

| Option | Rule | Pros | Cons |
| --- | --- | --- | --- |
| G1. Low percentile | Per sensor, the p-th percentile (e.g. 5th or 10th) of first-100-row stds across the 21 training files | Simple; tied to what "a quiet start" looks like | With 21 files, the 5th percentile is about the single smallest value, so one flat file sets it. If a sensor is quiet in many files, the floor is near zero and guards nothing. |
| G2. Fraction of the median | Per sensor, f × median of first-100-row stds across training files (e.g. f = 0.1) | Robust to a few flat files; one number, f, to justify; easy to explain ("no sensor may be quieter than a tenth of a typical start") | f is a judgement; still per sensor, so a sensor flat in most files gets a tiny floor |
| G3. Measurement resolution | Per sensor, a multiple of the smallest non-zero step between consecutive values in training files | Physical meaning: spread below the sensor's resolution is not real | More code; resolution may differ between files; the multiple is still a judgement |
| G4. Pooled normal spread | Per sensor, a fraction of the std of all normal rows in training files | Uses much more data | Uses labels and whole files, which mixes in the between-file level differences (S5) that protocol C removes; not the same statistic it guards |

My recommendation: **G2 with f = 0.1**, fixed now, before any run. Validation files are used only to report how many (file, sensor) pairs the floor would change and the largest |z| it prevents. That report is a check, not a tuning loop. If a detector later needs a different f, it is chosen on validation F1 as a setting, and logged.
Also: if a sensor's fitted floor is 0 (flat in the median training file), `fit_std_floor` raises instead of dividing by a tiny number.

**Where the floor lives:** computed at run time from the training files, so it never needs a committed file, and logged to MLflow as a parameter per sensor (TAT-28). Nothing is written under `data/splits/`.

**Tests (synthetic frames only)**
- Known mean and std: the first window becomes mean 0, std 1 for a sensor above its floor.
- Flat sensor (all values equal in the window): std 0, floor used, output finite and equal to (x − mean) / floor.
- Near-flat sensor below the floor: floor wins; above the floor: own std wins.
- Mask: exactly `window_rows` False then True; lengths match.
- `protocol_window` reads a synthetic manifest; raises if the two fields differ. One check on the real `skab.json` (read-only) that it returns 100.
- Errors: file no longer than the window, missing value, missing floor, zero fitted floor.
- `fit_std_floor` on hand-made stds gives f × median.

**Learning loop:** concept brief; prediction (e.g. the largest |z| for a sensor with first-window std 0.001 that later moves by 0.05, with and without a floor of 0.01); walkthrough; one change (f from 0.1 to 0.5) with predicted effect; explain-back. Optionally, Ganesh runs `fit_std_floor` on the 21 training files in a REPL and the validation report; values are unreproduced until he checks them, and none go in docs.

## TAT-28: MLflow tracking helper (boilerplate, design paragraph)

**Files**
- `pyproject.toml`, `uv.lock`: add `mlflow` (in the PRD stack; added with `uv add mlflow` after your OK on the variant, see open question 3).
- `src/telltale/eval/tracking.py` (new).
- `tests/test_tracking.py` (new).
- `docs/decisions.md`: one row for the dependency and backend.

**Design (one paragraph).** A single context manager, `tracked_run(experiment, split, params, *, final_test=False, tracking_uri=None)`, is the only way the project starts an MLflow run, so every run carries the same provenance. It checks its arguments before creating anything: `split` must be a known split name, and `split == "test"` raises unless `final_test=True` (`final_test=True` with any other split also raises, so the flag always means what it says). It then reads the git commit (`git rev-parse HEAD`) and whether the tree is dirty (`git status --porcelain`), reads `manifest_hashes.json` and recomputes each frozen file's SHA-256, refusing if any differs (a run on a changed manifest should not be recorded as the frozen split), and logs: tags `git_commit`, `git_dirty`, `split`, `final_test`; params `manifest_sha256.<file>` for each frozen file and `skab_source_commit` (the data version); and the caller's params. The caller logs metrics through the yielded handle (`run.log_metrics(...)`), so metrics come after the work, inside the same run. The tracking URI defaults to a local store under `mlruns/` (gitignored, from `config.py`); tests pass a temporary directory.

**Tests (temporary tracking store; git calls monkeypatched)**
- A validation run records the commit, the dirty flag, the three manifest hashes, the split, the given params and metrics (read back through the MLflow client).
- `split="test"` without the flag raises and creates no run; with `final_test=True` it is allowed and tagged.
- `final_test=True` with `split="validation"` raises.
- A tampered copy of a frozen file (in a temporary splits folder) makes it refuse.
- Unknown split raises.

## Final check

`uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest -rs`, output shown.

## Decisions (Ganesh, 2026-12-10)

- Aggregation: **C** (pooled plain F1 as headline and threshold objective; per-file F1 table as a diagnostic).
- Floor: **G2, f = 0.1**, fixed before any run.
- Open questions 1–4: all accepted as proposed (env override for the raw folder, major-tag pinning, full `mlflow`, clean tree required for `final_test=True`).

## Open questions (resolved, kept for the record)

1. **Testing CI conditions locally.** To prove the suite passes without raw data, I would like `config.py` to read an optional `TELLTALE_RAW_DATA_DIR` environment variable (default unchanged), so I can point it at an empty folder and run pytest. Small change to `config.py` inside TAT-25. Alternative: rely on the first CI run only.
2. **Action pinning.** Pin by major tag (`@v7`, `@v10`) or by full commit SHA (safer against a moved tag, more upkeep). I'd use major tags. (Outcome: `checkout@v7` works as a major tag; `setup-uv` has none after v7, so it is pinned to `v10.4.2`, TAT-38.)
3. **MLflow variant and backend.** Full `mlflow` (includes the `mlflow ui` viewer, many dependencies) or `mlflow-skinny` (tracking client only, much lighter, no UI). Recent MLflow releases may deprecate the plain-file store in favour of SQLite; after installing I'll check the installed version, and if the file store is deprecated, use SQLite at `mlruns/mlflow.db` (still under the gitignored folder; the PRD allows either). I'd use full `mlflow` so you can open the UI.
4. **Final-test runs on a dirty tree.** Should `final_test=True` also require a clean git tree? I'd say yes: a final number should point to a commit that holds the code that made it.
5. **Aggregation (TAT-26) and floor rule (TAT-27):** the two decisions above. I code neither until you choose.
