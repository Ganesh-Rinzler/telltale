# Plan: RUL harness (TAT-43)

Parent: TAT-43 (GitHub #61, Stage 2), branch `TAT-43-rul-harness`. Sub-tickets in order: TAT-44 (#62) test-data guard, TAT-45 (#63) RUL metrics and constant reference, TAT-46 (#64) frozen validation cut points, TAT-47 (#65) feature pipeline. After each sub-ticket I stop, list the files, suggest a commit message and wait for "next". Commit of this plan, under the parent: `TAT-43: Plan: add RUL harness plan`.

## Goal

Build everything Stage 2 needs before a single RUL model is fitted: a guard that keeps FD001 test data out of reach, the metrics and the trivial reference every results table will carry, frozen validation cut points, and a leak-free feature pipeline. No model is trained in this ticket and no number is produced except what your own runs print. Nothing here opens `test_FD001.txt` or `RUL_FD001.txt`.

## Decisions already made (from you)

- Test RUL is scored against the official, uncapped true RUL. The cap applies to training targets only.
- Validation cut points are drawn once with seed 2026 from training engines only, and frozen in a committed file hashed in `data/splits/manifest_hashes.json`.
- Gradient boosting is `HistGradientBoostingRegressor` (no new dependency).
- Ganesh's answers to the open questions (2026-12-15), all as recommended: notebook line removed; no gate beyond the hash check and the source scan; `setting_1` and `setting_2` kept; cut rule A1 with `m = 30`; five stratified cuts per validation engine; calibration cuts later (Stage 3); short-history option A with one undefined-value rule (below); `rul/targets.py` added. I may edit `HASHED_FILES` in `tests/test_split_manifests.py`; Ganesh runs `make_cuts.py`, adds the hash to `manifest_hashes.json` and commits both.
- FD001 only. Fit engines: fitting. Validation engines: selection. Calibration engines: untouched in Stage 2. Official test set: only through the final-scoring entry point, used once in TAT-53.

## Data roles in this ticket

| Data | Use here |
| --- | --- |
| 60 fit engines | feature spec (kept columns, standardization), constant reference |
| 20 validation engines | cut points (lifetimes only, no sensor values) |
| 20 calibration engines | nothing (see TAT-46 option c) |
| official test | nothing. TAT-44 only builds the door; TAT-53 opens it |

## TAT-44 (#62): current stage 2 and FD001 test-data guard  [core: learning loop]

**Files**
- `CLAUDE.md`: line becomes "Current stage: Stage 2 — RUL prediction on C-MAPSS FD001". (Boilerplate. One-line summary only.)
- `src/telltale/data/final_test.py` (new): the only module that reads FD001 test data.
- `src/telltale/data/cmapss.py` (changed): `load_cmapss` and `count_units` raise for `split="test"`; the test-reading code moves out.
- `tests/test_final_test.py` (new); `tests/test_cmapss_loader.py` (changed).
- `notebooks/01_cmapss_eda.ipynb` (changed, one cell; see open question 1).

**Approach**
- `cmapss.py` keeps the shared reading helpers (renamed from `_read_cycles` to `read_cycle_file`, public within `telltale.data`, so the entry point can reuse it without importing a private name). `load_cmapss(subset, "test")` and `count_units(subset, "test")` raise `ValueError("FD001 test data is only available through telltale.data.final_test.load_final_test; it is used once, for final scoring.")`. The message applies to FD002–FD004 too, because the rule is about test data in general. `split` stays a valid argument so the message is clear instead of "unknown split".
- `final_test.load_final_test(data_dir=None) -> DataFrame` (FD001 only, same columns as today, uncapped `rul` from `RUL_FD001.txt`):
  1. reads the two pinned SHA-256 values from `data/splits/cmapss_fd001.json` (`final_test`), hashes the two raw files' bytes and refuses on any mismatch, so a swapped or edited file is caught before it is parsed;
  2. only then parses them (cycles, then the true RUL, one line per unit in ascending unit order, as the loader does now).
- No extra "are you sure" flag. The existing `tracked_run(..., final_test=True)` already requires a clean git tree and tags the run, and the source scan below limits which scripts may import the module. (Open question 2 if you want a stronger gate.)
- The "used once" rule is a procedure (TAT-53 refuses if its report file exists, as in Stage 1), not something this function can enforce.

**Existing uses**
- `count_units(..., "test")` appears in the Stage 0 notebook (`01_cmapss_eda.ipynb`, the "test engines" line) and in `tests/test_cmapss_loader.py` on the synthetic fixtures. The test cases move to `test_final_test.py` (fixtures are synthetic, so they may exercise the entry point) or become "raises" cases.
- `make_splits.py` and `splits.py` only touch the test files through `SOURCE.txt` hashes and the manifest. They stay as they are.
- `download_cmapss.py` writes the files without parsing them. It stays.

**Source scan (`tests/test_final_test.py`)**, like Stage 1's `test_no_module_in_src_selects_the_test_split`:
1. Parse every `.py` under `src/` and `scripts/` with `ast`. Any call to `load_cmapss` or `count_units` with the literal `"test"` as an argument fails.
2. Any string constant that names the raw test files (`test_FD`, `RUL_FD`) or builds them (a name pattern `f"{...}_{subset}.txt"` or `RUL_{`) fails outside an allow-list: `final_test.py` (the entry point), `splits.py` (names, for hashes only), `download_cmapss.py` (downloads, never parses), `make_splits.py` (hashes from `SOURCE.txt`).
3. Any import of `telltale.data.final_test` fails unless the importing file is named `final_eval_*.py` under `scripts/` (TAT-53 will be `scripts/final_eval_rul.py`) or is inside `final_test.py`'s own tests.
4. The scan has a self-test: a temporary file with each forbidden pattern is caught.

**Other tests:** plain loader raises for `"test"` on every subset; `load_final_test` on the fixtures returns uncapped RUL (last-cycle RUL equals the file value, earlier cycles add the distance); hash mismatch refuses before parsing (a fixture copy with one byte changed); a missing RUL file, wrong line count and negative values raise, as in the loader now.

**Learning loop:** concept brief (why leakage is easiest to introduce by convenience, and why a guard in code beats a promise); I ask you to predict which of the existing tests fail after the guard goes in (answer: the ones that load `split="test"`), before `pytest` runs.

## TAT-45 (#63): RUL metrics and constant reference  [core: learning loop]

**Files:** `src/telltale/eval/rul_metrics.py`, `src/telltale/rul/__init__.py` (new package, empty), `src/telltale/rul/targets.py` (new, `cap_rul`; one small file you did not list, because the reference needs a capped target and the cap must live in one place), `tests/test_rul_metrics.py`, `tests/test_rul_targets.py`.

**Approach**
- `rmse(pred, true)`.
- `nasa_score(pred, true) -> NasaScore(total, mean)` with d = pred − true: `e^(−d/13) − 1` for d < 0, `e^(d/10) − 1` for d ≥ 0. `mean` is total divided by the number of engines. Inputs are 1-D, same length, finite, non-empty, else `ValueError`.
- `cap_rul(rul, cap)` returns `min(rul, cap)`; cap must be a positive whole number.
- `constant_reference(fit_targets)`: the mean of the capped training target over every row of the fit engines (so long engines weigh more, as you specified). It returns one number; `reference_predictions(value, n)` repeats it. Using a single number for every cut makes it the right "know nothing" baseline.
- A results table builder `rul_results_table(results, reference_name="constant")`: one row per model with RMSE, NASA total, NASA mean per engine; a reference row first; and for each model the difference to the reference (model minus reference, so negative means better for both metrics). It is built per cap, because the reference depends on the cap. It prints RMSE before the score, and plain numbers only.
- Scoring is always against the uncapped true RUL. The table builder takes no capped truth, so scoring against a capped truth cannot happen by accident. (A known consequence: where true RUL is above the cap, every capped model errs by at least `true − cap`. That is part of the honest evaluation, and I will say so in the docs.)

**Tests (hand-checkable)**
- RMSE of `[2, 4]` against `[0, 0]` is `sqrt(10)`.
- NASA with d = −13 gives `e − 1`; with d = +10 gives `e − 1`; d = 0 gives 0.
- The asymmetry pair: predicting 10 too early (d = −10) costs `e^(10/13) − 1 ≈ 1.158`; predicting 10 too late (d = +10) costs `e − 1 ≈ 1.718`. The test asserts late > early and both values (these are arithmetic, not results).
- Total versus mean on 2 engines; the reference row's differences are exactly zero for a model that predicts the reference; shape, NaN, empty and length-mismatch errors; `cap_rul` on values below, at and above the cap.
- The constant reference over fit rows on a small frame (hand mean).

**Learning loop:** concept brief on RMSE versus the asymmetric score and why the score is dominated by the worst late engines; I ask you to predict, for a model that always predicts true + 10 versus true − 10, which has the larger total score and by roughly how much, before the tests run. Change-and-predict (deferred per memory): change the 13/10 constants.

## TAT-46 (#64): frozen validation cut points  [core: learning loop]

**Files:** `src/telltale/data/cuts.py` (builder, validator, reader, using the helpers in `splits.py`), `scripts/make_cuts.py` (you run it with seed 2026, refuses to overwrite, prints the SHA-256 to add to `manifest_hashes.json`), `data/splits/cmapss_fd001_cuts.json` (written by your run, not by me), `tests/test_cuts.py`, and a line in `tests/test_split_manifests.py` (the new file joins `HASHED_FILES` and the "lists exactly the frozen files" check; your edit of `manifest_hashes.json` is part of your commit).

**File shape (draft)**

```json
{
  "dataset": "cmapss_fd001_cuts",
  "version": 1,
  "seed": 2026,
  "created": "YYYY-MM-DD",
  "manifest_sha256": "<hash of cmapss_fd001.json>",
  "protocol": { "...": "min_history, cuts_per_engine, draw rule (set by your decision below)" },
  "cuts": { "validation": { "7": [cycle, ...], "8": [...] } }
}
```

A cut is a cycle number c: the model sees cycles 1..c of that engine, and the true RUL is `lifetime − c`. The draw uses only unit numbers, lifetimes (training files) and the seed, through the same SHA-256 trick as `seeded_order` (`sha256("<seed>:<unit>:<j>")` mapped to an integer range), so it does not depend on numpy or Python versions.

**Validator and tests (like Stage 0 manifests):** well-formed (keys, types, version); the engines are exactly the manifest's 20 validation engines (no fit or calibration engine, so no overlap); every cut lies inside its engine's allowed range; right number of cuts per engine; deterministic (the builder run twice gives the same dict; a different seed gives a different one); a rebuild from the stored seed and the training lifetimes reproduces the committed file (skips without raw data, as the existing rebuild tests do); the file's `manifest_sha256` equals the recorded hash of `cmapss_fd001.json`; the file's own hash matches `manifest_hashes.json`.

### Options for your decision

**(a) How a cut point is drawn.** All options use lifetimes `L` of the training engines and a minimum history `m` (a setting, not tuned; proposal `m = 30`, so a feature window sees some history; chosen without test information).

| Option | Rule | Pros | Cons |
| --- | --- | --- | --- |
| A1 (recommended) | cut `c` uniform on the integers `m..L` | Simplest to explain. Needs no model choice. Covers early life through failure. | Many draws land where the capped target is flat: for a median 199-cycle engine and `m = 30`, about a quarter of draws have true RUL above 125 (arithmetic on the Stage 0 median lifetime, not a result), and longer engines have more. Those points say little about the near-failure region where the score matters. |
| A2 | cut chosen so the true RUL is uniform on `0..min(R_max, L − m)`, with `R_max` fixed (say 130) | Spends the points where failure is near and the score is informative. | `R_max` is close to the cap, which is itself chosen on validation (circular), and it builds in the assumption that test engines stop near failure, which I cannot check without looking at test information. |
| A3 | cut uniform on a lifetime fraction `0.2..1.0`, so `c = round(f·L)` | Same fractions across short and long engines. | Using `L` this way is only a re-scaling of A1; for the stage's question it adds nothing, and `f` has to be defended. |

**Decided: A1 with `m = 30`.** Why 30, using no test information: it is a fixed setting, not tuned and not read from any model result. (1) The shortest training life is 128 cycles (Stage 0 C1), so every engine has at least 98 cycles to draw from; 30 is about 15% of the median training life (199). (2) A slope and a spread need several points before they mean anything; 30 gives at least 30 cycles of history at every cut, so a trailing window of up to 30 cycles is full at every cut. (3) It is *not* a limit on `k`: with short-history option A any `k` is defined at every cut, so a selection landing on the top of the `k` grid can be widened and rerun without redrawing the cuts. The cost is the flat part; a later report can break validation error down by true-RUL band (H2.2) so that this is visible. The official test cut positions are not used to choose any of this, and I will not look at them.

**(b) How many cut points per validation engine.**

| Option | Pros | Cons |
| --- | --- | --- |
| One (as on test) | Same shape as the final scoring. No double use of an engine. | 20 points. The RMSE of 20 points is noisy, and one unlucky draw can decide a hyperparameter or the cap. |
| Several, stratified: `n` cuts per engine, the j-th drawn uniformly inside the j-th of `n` equal sub-ranges of `m..L` (recommended `n = 5`, 100 points) | Steadier selection and the cuts spread over the engine's life (no two points bunch together by chance). Same engines, so no cost in fit data. | Points from one engine are correlated, so 100 points are not 100 independent ones: the gain is real but smaller than it looks, and I will say so when a result is shown. Selection numbers then use a different mix than the one-cut test score, so they are not directly comparable to it. |
| Every cycle from `m` to `L` | Lowest noise from the draw (no draw). | Long engines dominate; strongly correlated points; most points lie in the flat part. |

**Decided: 5 stratified cuts per engine.** Reporting remains per cut-set; pooled over all 100 cuts for selection, and I would also show the mean over engines of each engine's own error so one long engine cannot dominate.

**(c) Calibration engines.**

| Option | Pros | Cons |
| --- | --- | --- |
| Draw one cut each now (a second section `calibration` in the same file) | Fixed before any model exists, so Stage 3 cannot adjust the draw after seeing results (no forking paths). One hashed file. | Stage 3's design (the findings call it a Stage 3 design point) might want another rule, for example coverage by RUL band, and then a new file is needed anyway. It also puts calibration engines into a Stage 2 artefact, although they must stay untouched. |
| Later, in Stage 3 (recommended) | Stage 2 stays about fit and validation. The design is decided when it is needed, with the same builder and a new frozen file (`..._calibration_cuts.json`) before any calibration prediction is made. | The "before any model result is seen" safeguard rests on procedure for Stage 3, rather than on a file that exists now. |

**Decided: later, in Stage 3.** The builder is written so it can produce a calibration file with one extra argument.

**Learning loop:** concept brief: what a cut point is and why each validation engine is truncated, not scored over its whole life (test engines stop before failure); the SHA-256 draw. Before you run `make_cuts.py` I ask you to predict: the lowest and highest cut cycle among the 20 engines, and how many of the cuts will leave a true RUL above 125. You run it once with seed 2026 and keep the first result, as for the manifests.

## TAT-47 (#65): feature pipeline  [core: learning loop]

**Files:** `src/telltale/rul/features.py`, `tests/test_rul_features.py`. (Window and spec settings are not stored as configs in this ticket; `configs/` gets a file when a selection chooses `k`.)

**Approach**
- `fit_feature_spec(train_frame, fit_units) -> FeatureSpec`: uses only rows whose unit is in `fit_units` (taken from the manifest's `fit` split by the caller). It decides the columns to drop, then the mean and std of the kept columns. `FeatureSpec` is a frozen dataclass of plain values (kept columns, means, stds, drop reasons) so it can be saved as JSON later.
- Dropping rule, on fit rows only: a column is dropped if it has one distinct value, or if its most common value holds at least 95% of fit rows. Stage 0 findings (constant: `setting_3`, sensors 1, 5, 10, 16, 18, 19; near-constant: `sensor_6` at 98.0%) are a guide to what to expect, not the rule: the test prints which columns the rule dropped from fit rows, so you can compare it with Stage 0. The 95% figure is a setting. It is not near the 98% edge, so it gives the same answer on the fit engines as on all 100. The rule leaves `setting_1`, `setting_2` and the 13-level `sensor_17` in. Settings carry no trend (C3) but the rule is only about constants; the trees will ignore noise. (Open question 3.)
- `standardize(frame, spec)`: `(x − mean) / std` per kept column. Because all-constant columns are already dropped, every kept std is positive; `fit_feature_spec` still raises if any kept std is below a small floor (a guard like Stage 1's).
- `window_features(standardized, k) -> DataFrame` indexed by `(unit, cycle)`. For each engine and cycle `t`, over the cycles `t−k+1 .. t` that exist: `last` (value at t), `mean`, `std` (population, ddof 0), and `slope` (least-squares slope of the value against the cycle number, so a gap in cycle numbers would be respected). Column names `<sensor>__last`, `__mean`, `__std`, `__slope`. Computed per engine with rolling operations that only look backwards; no `shift(-1)`, no centred windows, no `bfill`.
- `cut_features(features, cuts)`: picks the row at each cut cycle. By construction these equal the features of the truncated engine; a test checks that.
- Function `build_features(train_frame, fit_units, k)` convenience wrapper returns `(spec, features)`; the validation frame is transformed with `standardize(frame, spec)` and `window_features` and never passed to a fit function.

**Short history (fewer than k cycles up to t), options**

| Option | Pros | Cons |
| --- | --- | --- |
| A (recommended): use the cycles that exist (window `min(t, k)`); one cycle gives std 0 and slope 0 | Defined at every cycle. Training rows include early life. Simple to test. | The first rows' mean and slope rest on fewer points, so they are noisier. Slope 0 and std 0 look like "stable" for the model. |
| B: undefined (NaN) until k cycles; `HistGradientBoostingRegressor` handles NaN natively | Honest about missing history; no invented values. | Large k throws away or blanks the earliest cycles, so every validation cut needs `m ≥ k` or gets NaN rows. A grid on k is limited by `m`, and the Stage 1 edge-of-grid lesson applies. |
| C: pad the start by repeating the first row | Fixed-size windows. | Invents a flat history; slope and std shrink toward 0 artificially. |

**Decided: A, with one rule for undefined values.** A feature is undefined when the window is too short for it: `slope` with fewer than 2 cycles, and `std` with 1 cycle (population std of one value is 0, so it is defined as 0 by the formula). The rule: **an undefined window feature is 0.** After standardization, 0 is the fit-engine average level for `last` and `mean`, and for `slope` and `std` it means "no trend, no spread", so it is a neutral value for linear regression and for gradient boosting alike, and no NaN ever reaches either model (linear regression cannot take NaN, so a NaN-based rule would need a second rule). `last` and `mean` are defined from the first cycle. Test: no NaN or infinite value in the output for any `k`, including `k` larger than every engine; the first cycle of every engine has `slope = 0`, `std = 0`. Not decided here: a feature `history = min(t, k)`; it stays out by default and, if wanted, is a selection choice. Original note: a feature `history = min(t, k)` only if you want the model to see how much history there was (not in by default; it is a modelling choice for Stage 2 selection, and `cycle` itself is not a feature here). With A, any `k` in a grid is allowed at every cut, because `m = 30` is not a limit.

**Tests**
- No look-ahead: change every sensor value at cycle t+1 (and later) of one engine; features at all cycles ≤ t are identical (`assert_frame_equal`). Another test: truncating an engine after cycle c gives the same feature row at c as the full engine.
- Hand-checkable slope: standardized values `1, 3, 5` at cycles 1–3 with `k = 3` give slope 2 and mean 3, std `sqrt(8/3)`; with `k = 2` at cycle 3 the slope is 2, mean 4, std 1.
- Short history: first cycle has std 0, slope 0, mean = last; with `k` longer than the engine, the last row equals the whole-engine statistics; a different `k` changes rows only from cycle 2 on.
- Nothing fitted on validation: build a spec from `fit_units`; change validation engines' values arbitrarily; the spec is identical. `fit_feature_spec` ignores units not in `fit_units`. Passing a spec to `standardize` never changes the spec.
- Drop rule on a hand frame: constant column dropped; 96%-one-value column dropped; 90% column kept; the decision uses only fit units (a column that varies only in a validation engine is still dropped).
- Engines are independent: stacking two engines gives the same features as each alone.

**Learning loop:** concept brief on window features and how look-ahead sneaks in (centred windows, standardizing with all data); you predict, before `pytest`, which of the six test groups would fail if the window were centred instead of trailing. Change-and-predict (deferred): `k` from 5 to 30; how the `slope` column's spread changes.

## Cross-cutting

- Dependencies: none. (`HistGradientBoostingRegressor` is already in scikit-learn; pandas and numpy are present.)
- Paths from `telltale.config`. Small functions in `src/`; scripts are thin wrappers.
- MLflow: nothing in this ticket logs a run; no model exists yet.
- Docs I draft for you to record, not edit myself, after each sub-ticket: `decisions.md` rows for (1) the guard design, (2) uncapped scoring and the constant reference definition, (3) the cut-point rule, count and calibration timing, (4) the drop rule and short-history rule. Explain-back questions deferred to the end of Stage 2 (memory).
- Final check: `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest -rs`; output shown at the end. Every number I show stays marked unreproduced until you rerun it.
- Stage 2 changes list: no entry needed, these are the planned tickets.

## Open questions (resolved 2026-12-15, kept for the record)

1. **Stage 0 notebook.** The "test engines (unit column only)" line in `01_cmapss_eda.ipynb` uses `count_units(..., "test")`. Option A (recommended): remove that line (the finding "Test set: 100 engines" stays in `docs/stage0-findings.md`, where it is recorded and reproduced). Option B: add `final_test.count_test_units()` and keep the line, which adds a second function that reads a test file. Option C: leave the notebook alone, which then fails if re-run.
2. **Gate strength for `load_final_test`.** Hash check plus source scan (as planned), or also require a clean git tree inside the function (the same check `tracked_run` already makes)? Recommended: leave it to `tracked_run`, and avoid a second copy of the rule.
3. **Settings.** Keep `setting_1` and `setting_2` as features (rule keeps them), or drop all three settings by hand because they carry no trend? Recommended: keep, and let the first model's feature importances show whether they matter. A hand-picked drop is a modelling choice, which belongs to selection on validation engines.
4. **Cut-point options (a), (b), (c) above,** and the minimum history `m = 30`.
5. **Short-history option** A, B or C above.
6. **`src/telltale/rul/targets.py`** for `cap_rul` (a file beyond your list). OK, or inline it in `rul_metrics.py`?
7. **Edge of grid, carried over.** Not decided here, but noted: the `k` grid and the cap grid are set in the selection tickets after this one; the plan for them will state the grid and how an edge result is handled (widen and rerun on validation before any test scoring).
