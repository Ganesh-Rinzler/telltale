# Plan: Stage 4 explanations (TAT-73)

Parent: TAT-73 Explanations (#102), branch `TAT-73-explanations` (created from `dev` by Ganesh). Sub-tickets in order: TAT-74 housekeeping (#103), TAT-75 RUL SHAP (#104), TAT-76 anomaly SHAP and deviation view (#105), TAT-77 faithfulness evaluation (#106). Commit of this plan, under the parent: `TAT-73: Plan: add Stage 4 explanations plan`.

**Approved by Ganesh with the decisions below (2026-12-27); they are frozen. Where they differ from the first draft, the sections below have been rewritten and the list under "Changes to this plan" says what moved.**

Frozen decisions:
1. SHAP mode: `tree_path_dependent` TreeSHAP for both models, no background (changed 2026-12-27 from interventional; see the section "SHAP mode and training data").
2. (Withdrawn 2026-12-27: RUL background spread; there is no background.)
3. Replacement unit: the model input column (the unit SHAP ranks). Sensor-level replacement is a secondary report, not in the pass rule.
4. Anomaly points: alarms only, up to 25 per validation file, selected with seed 2026 before any SHAP is computed.
5. `shap` is added only if the resolve changes no existing package version; otherwise stop and show Ganesh.
6. Pass numbers 3.0 / 0.75 / 0.75, with the ratio, win share and direction agreement defined as in the faithfulness section.
7. The Isolation Forest score-unit values are a proportional rescaling of path-length SHAP values, not exact SHAP on the score; the row with path length equal to the base is flagged and not divided.
8. The remaining open questions take the defaults stated in the first draft (listed at the end).

No code is written until the plan is approved (done for this version). Nothing here loads FD001 or SKAB test data (no `load_cmapss(..., "test", ...)`, no `final_test`, no SKAB test files), in code, scripts or tests. Not touched: `data/splits/`, one-time reports, `scripts/final_eval_*.py`, the API (`services/api/`), `configs/` (no setting is chosen in this parent).

Out of scope, later parents: API explain endpoints, Docker Compose, Alembic, LLM narratives and the narrative checker (H4.2). So of the Stage 4 exit criterion this parent can only address the first half ("perturbing top-ranked features changes the score as claimed"); the narrative half is not assessed here.

## Goal

Give the two served models an explanation a reviewer can check: TreeSHAP contributions for the RUL point model and for the Isolation Forest, a simple sensor-deviation view for SKAB, and a faithfulness test, with its rule written down before it is run, on validation data only.

## Models being explained (read from the code)

| | RUL | Anomaly |
| --- | --- | --- |
| Model | `HistGradientBoostingRegressor`, cap 200, k 50, lr 0.1, 31 leaves, 200 iterations (`configs/rul_gbm.json`) | `IsolationForest`, k 100, 100 trees, max_samples 1024 (`configs/iforest.json`) |
| Inputs | 64 window features: 16 kept columns x last, mean, std, slope | 40 window features: 8 sensors x raw, mean, std, slope, dev |
| Output we explain | the point prediction (capped-target scale, not clipped) | our score `-score_samples` (higher = more anomalous); alarm at `score >= 0.3861...` |
| Loaded from | `models/` built by `scripts/build_models.py` (its reproduction checks have passed) | same |

The CQR interval comes from two other quantile models. This parent explains the point model only; the interval is not explained and the output says so.

## TAT-74: housekeeping  [boilerplate: one-line summaries, no concept brief]

**Files**
- `CLAUDE.md`: current stage line to "Stage 4 — Explanations"; replace "Stage 2 closed with exit criterion not met; Stage 3 approved by Ganesh under a recorded waiver" with a line that Stage 3 is released (tag `stage-3`, exit PASS under the rule fixed on 21 Dec 2026) and Stage 2's waiver stays in decisions.md; add `explain/` to the `src/telltale/` layout line. Nothing else in CLAUDE.md changes.
- `pyproject.toml`, `uv.lock`: `uv add shap` (approved). Before it is applied I dry-run the resolve and compare it with `uv.lock`: **shap goes in only if no existing package changes version** (new packages are fine). If any existing package would be downgraded or otherwise change version (numpy, pandas, scikit-learn or any other), I stop and show you the diff and the options. A scikit-learn change would also invalidate the `sklearn_version` checks in the manifest and configs.
- `docs/decisions.md`: a row for `shap` (alternatives: own TreeSHAP implementation; permutation importance; reason: TreeSHAP for both model types as the PRD states), and a row with the outcome of the check below.
- `src/telltale/explain/__init__.py`, `src/telltale/explain/support.py`: `additivity_report(...)` used by the check and its test.
- `scripts/check_shap_support.py`: thin wrapper; prints the check below. Loads `models/` only; refuses if the manifest check fails.
- `tests/test_shap_support.py`: the same check on small synthetic models, so a library upgrade that breaks additivity fails CI.

**The check (first thing after `uv add shap`, before any other explain code)**
1. `shap.TreeExplainer` constructs for the real `HistGradientBoostingRegressor` and the real `IsolationForest` at scikit-learn 1.10.0 in `tree_path_dependent` mode. (First run also tried `interventional` with a background; it failed additivity for the RUL model. Result: decisions.md, 2026-12-27.)
2. RUL: for the 100 validation cuts, `expected_value + sum(shap_values)` equals `model.predict(X)`; max absolute difference reported, pass if <= 1e-6 cycles.
3. Anomaly: for 200 validation rows (seeded), `expected_value + sum(shap_values)` compared with the forest's mean path length, recovered from our score as `h = -c(psi) * log2(score)` with `c(psi) = 2(ln(psi-1) + 0.5772...) - 2(psi-1)/psi` and `psi = min(max_samples, n_fit_rows)`. I expect, to be confirmed or corrected by the run: the raw SHAP output is in units of path length (depth), additive in those units, and **not** additive in our score because `score = 2^(-h/c)` is a decreasing nonlinear function of `h`. The report states the sign of the raw output relative to our score and its scale, and the residual of the naive sum in score units.
4. **If either (1) or (2) fails, or (3) shows no exact additivity in any units, I stop and report the options.** Nothing after TAT-74 starts.

**Learning loop.** Boilerplate part (CLAUDE.md, dependency): one-line summary. The check is new non-boilerplate: before it runs, a short brief (what additivity means and why it is the minimum a SHAP value must satisfy) and your prediction (does `TreeExplainer` accept `HistGradientBoostingRegressor` at all, and does the Isolation Forest sum equal our score or something else?).

## SHAP mode and training data (changed 2026-12-27 after the TAT-74 check)

All SHAP values are `tree_path_dependent` TreeSHAP. There is **no background sample**. The reference is the cover (training sample count) stored in each tree node, which comes from the fit rows only: the 60 fit engines for the RUL model, the equal-weight normal rows of the 21 training files for the forest. The interventional mode, and with it the 300-row RUL and 294-row anomaly backgrounds and the draw code for them, were removed: shap 0.54.1's interventional TreeSHAP is not additive for `HistGradientBoostingRegressor` (max gap 1.06 cycles on the real model, 4.25 on a synthetic one; shap's own copy of the model reproduces `predict` exactly, so the algorithm is at fault), so its values would not be SHAP values. See the decisions.md row. A strict xfail test pins the finding, so a shap upgrade that fixes it fails loudly and the choice is revisited.

Consequence for the frozen decisions: decision 1 is now "path-dependent TreeSHAP for both models", and decision 2 (RUL background spread) has nothing left to apply to. Training-only data still matters in two places: the cover counts inside the trees, and the deviation view's normal ranges (TAT-76) and the training medians (TAT-77).


## TAT-75: RUL SHAP  [core: learning loop]

**Files**
- `src/telltale/explain/rul_shap.py`: `build_explainer(model)`, `explain(...)` returning, per row, the base value, the 64 contributions with names (`feature_names(spec)`), and the same summed per sensor (four statistics of one sensor added) as a second, coarser view; `top_features(contribution, n)`.
- `scripts/explain_rul.py`: thin wrapper: prints top features for three validation cuts (early, middle, near failure).
- `tests/test_explain_rul.py`.

**Approach.** Build the path-dependent explainer from the point model in `models/`. Contributions are in cycles on the capped-target scale of the point model; `base + sum = point prediction` (checked in the function and raised if off by more than 1e-6). Ranking is by absolute contribution.

**Tests** (small synthetic engines from `tests/conftest.py`; no real data)
- Additivity to the point prediction on every row.
- Explainer is `tree_path_dependent` and takes no background; a test fixes that `expected_value` equals the cover-weighted mean prediction the explainer reports and that results do not depend on any random state.
- A model that depends on one feature only gives that feature the largest contribution and ~0 to the rest.
- Per-sensor view sums back to the same total; names line up with `feature_names`.

**Learning loop.** Brief: what a SHAP value is, and what "cover" (the training counts in the trees) means. Prediction before running: for the near-failure cut, which sensor's feature will lead, and will the signs push RUL down? Walk-through; change-and-predict: compare with interventional values on a scratch copy (printing only, not additive): does the ranking change? Explain-back questions into decisions.md.

## TAT-76: anomaly SHAP and deviation view  [core: learning loop]

**Files**
- `src/telltale/explain/anomaly_shap.py`, `src/telltale/explain/deviation.py`.
- `scripts/explain_anomaly.py`: thin wrapper: for the highest-scoring row of two validation files, the top SHAP features and the deviation view side by side.
- `tests/test_explain_anomaly.py`, `tests/test_deviation.py`.

**Isolation Forest SHAP to our score.** Raw TreeSHAP output is additive in mean path length `h` (to be confirmed by the TAT-74 check, step 3). Our score is `S(h) = 2^(-h/c)`, with `c` as above. Because `S` is nonlinear:
- Raw values stay available, sign flipped so that positive means "shortens the path, more anomalous", in path-length units. These add exactly.
- The values shown in score units are a **proportional rescaling** of the path-length SHAP values, not exact SHAP values on the score (Shapley values of `S` would differ because `S` is nonlinear; I do not compute them). `phi_S_i = phi_h_i * r`, with `r = (S(h_x) - S(h_base)) / (h_x - h_base)`, where `h_base` is the explainer's expected value (the cover-weighted mean path length) and `h_x` the row's. By construction `S(h_base) + sum(phi_S) = S(h_x)`, and that is the only property claimed. `S` falls as `h` rises, so `r` is negative: applied to the raw path-length values (positive = longer path = less anomalous) it gives score-unit values with positive = more anomalous, the same sign as the flipped raw values. `|r|` is the same number for every feature of a row, so the **ranking and the sign of each value (after the flip) do not change**.
- **Row with path length equal to the base:** when `|h_x - h_base| < 1e-6` there is no division. The row is returned with `rescale_flag = "path length equals the base"`, its raw path-length values unchanged and its score-unit values set to `phi_h_i * (-ln 2 / c) * S(h_base)` (the local slope `dS/dh` at the base, so the values are tiny and still ordered). The flag appears in the output and the report counts such rows. A test covers it.
- Caveat written next to the output: `S(h_base)` is the score of the cover-weighted mean path length stored in the trees, not the mean score of the training rows. Sign of the raw values: a positive raw contribution (a longer path) means LESS anomalous.
- The faithfulness test (TAT-77) ranks by these values; because ranking is unchanged it is the same as ranking by the raw ones.

**Sensor-deviation view** (the simpler second view; not an attribution, no model involved). Fitted on training files only:
1. Input: the protocol-C-standardized sensor values of the normal fit rows of the 21 training files (the raw columns of the same equal-weight rows as above, 296 per file). Each file keeps its own first-100-row standardization; nothing comes from a validation or test file.
2. Per sensor: `lo` and `hi` = 0.5th and 99.5th percentile of those rows pooled (equal weight per file already). This is "its normal training range".
3. For a standardized value `x`: `deviation = (x - hi) / (hi - lo)` above the range, `(x - lo) / (hi - lo)` below it (negative), and `0` inside. So the unit is "range widths outside normal".
4. Sensors ranked by absolute deviation; sensors at 0 are listed as "inside normal range", not ranked. If all eight are inside, the view says so rather than inventing a ranking.
5. Fitted bounds are returned as a small dataclass (not written to `configs/`; nothing is chosen on validation). Percentiles 0.5/99.5 are a fixed convention, not tuned.

**Tests**
- Raw sum equals the mean path length from the forest (per the TAT-74 check); score-unit values sum to `S(h_x) - S(h_base)` exactly; ranking and signs equal the raw ones; the near-zero-denominator branch is exercised.
- Rows with `|h_x - h_base| < 1e-6` are flagged and not divided; the rescaled values of every other row sum to `S(h_x) - S(h_base)` and are described as a rescaling.
- The deviation view's ranges come from the normal fit rows of training files only.
- Deviation: 0 inside the range, signed outside, monotone in the distance, symmetric in a hand-made example; fitted bounds do not change when a validation file is altered (only training input is accepted by the fit function); an all-inside row reports no ranking.

**Learning loop.** Brief: path length, why anomalies have short paths, why we need a mapping to our score. Prediction before running: for the top-scored validation row, do the top-3 SHAP features and the top-3 deviation sensors agree (all, some, none)? Walk-through; change-and-predict: raise the range percentile from 99.5 to 95 (scratch): which sensors enter the "outside" list? Explain-back questions into decisions.md.

## TAT-77: faithfulness evaluation  [core: learning loop]

**Rule, written before any run** (also recorded as a decisions.md row and printed in the report header, so it cannot be changed after the numbers are seen).

Common to both models:
- **Data: validation only.** FD001 and SKAB test sets are not loaded. Validation data chose the point model, the forest settings and the threshold, so this measures how the models behave, not how they generalise; faithfulness uses no labels, so it does not ask for held-out data. The report says this.
- **Replacement value ("training median").** For each feature column, the median of that column over all rows used to fit the model: RUL, the window features at k 50 of every cycle of the 60 fit engines; anomaly, the window features at k 100 of the 6,216 equal-weight normal fit rows (21 files x 296). The median is of the **window feature itself** (for example of `sensor_11__slope`), not recomputed from a modified raw series. Limitation, stated in the report: replacing `sensor_11__last` and leaving its `mean` untouched gives a feature vector no real window could produce.
- **Unit of replacement (frozen): one model input column**, the unit SHAP ranks (64 for RUL, 40 for anomaly). **Secondary, reported only, not in the pass rule:** the same quantities with sensor-level replacement (all four window features of a sensor for RUL, all five for anomaly), top-3 sensors by the sum of absolute contributions against 3 random sensors (of 16, of 8).
- **Top-k:** k = 3 by absolute contribution, for both models. Descriptive only: k = 1 and k = 5.
- **Definitions** (for a point x, model output f, T = its top-3 columns, D_1..D_100 = 100 random sets of 3 columns drawn uniformly without replacement from all columns, none excluded; one `numpy.random.default_rng(2026)`, points in a fixed order, draws in order):
  - `delta(S) = f(x) - f(x with the columns in S replaced by their training medians)`, in cycles for RUL (raw, capped, unclipped prediction) and in score units for anomaly.
  - **ratio** = the **median over points** of `|delta(T)| / mean_j |delta(D_j)|`.
  - **win share** = the fraction of points where `|delta(T)|` is **greater than the median over j of `|delta(D_j)|`**.
  - **direction agreement** = the fraction of points where `sign(delta(T))` equals the sign of the summed top-3 SHAP contributions of that point (positive SHAP means the features raise the output, so removing them lowers it, so `delta > 0`). For anomaly the SHAP values are the score-unit ones. A point with `delta(T) = 0` or a zero sum counts as not agreeing, and the count is reported.
  - Zero denominator (mechanical rule, set before any run): if `mean_j |delta(D_j)| = 0` and `|delta(T)| > 0` the point's ratio is +infinity (counts as passing in the median); if both are 0 the point is left out of the ratio and the count is reported. Win share and direction use all points.
- **Controls, reported only:** the bottom-3 columns by |contribution| through the same definitions, as a check that the ranking carries information.
- **Uncertainty, reported only:** bootstrap over engines (RUL: 20) or files (anomaly: 7), 2,000 resamples, seed 2026, 95% percentile interval for the ratio and the two shares. Points inside an engine or file are correlated, so resampling is by engine or file.

**RUL (H4.1).**
- Points: the 100 frozen validation cuts (20 validation engines x 5), as `cuts_module.cut_points` gives them.
- **H4.1 pass condition: ratio >= 3.0 and win share >= 0.75.** "Several times" is fixed as three times. Exactly 3.0 and exactly 0.75 pass; both are computed unrounded.
- **Stage 4 exit, faithfulness half, RUL: PASS if H4.1 passes and direction agreement >= 0.75.** If it fails, that is the result and is reported as such; nothing is retuned (no change to k, background, medians, R, thresholds or definitions after seeing numbers).

**Anomaly model** (counterpart of H4.1; no hypothesis was stated for it, so it is labelled "anomaly faithfulness", not H4.1).
- Points (selected before any SHAP value is computed): for each of the 7 validation files, in sorted order, the scored rows with `score >= 0.3861081088025853` (the alarms at the config threshold). A file with more than 25 alarms contributes 25, drawn without replacement with `numpy.random.default_rng(2026)` (one generator, files in sorted order); fewer, all of them. The selection function takes scores and the threshold only and cannot call SHAP; the script prints and records the selected (file, row) list before the explainer is built, and the report lists it and the number of true anomalies among the points. False alarms are included.
- **Pass condition (same numbers, fixed in advance): ratio >= 3.0, win share >= 0.75, direction agreement >= 0.75.** A failure is reported as a failure.
- Descriptive, not a pass condition: overlap of the top-3 SHAP sensors (sum of absolute contributions of a sensor's five features) with the top-3 deviation-view sensors.

**Files**
- `src/telltale/explain/faithfulness.py`: model-agnostic functions (`median_reference`, `replace_columns`, `top_k_effect`, `random_effect`, `direction_agreement`, `bootstrap_ratio`, `verdict(...)` applying the pass rule), constants for k, R, seed, thresholds.
- `src/telltale/explain/faithfulness_report.py`: header and tables.
- `scripts/eval_faithfulness.py`: thin wrapper; `--print` shows the report without writing; refuses on a dirty git tree when writing (as TAT-70); writes `reports/stage4_validation_faithfulness.md` with exclusive create, last; the file is written by Ganesh's run, not by me.
- MLflow: one run per model, experiment `stage4-faithfulness`, split `validation`, params (k, R, seed, thresholds, git commit, config hashes via `tracked_run`), metrics (top, rand, ratio, win share, direction agreement).
- Report header: "validation only; not a held-out result"; date, commit, scikit-learn and shap versions, hashes of the configs, manifests and cuts; the rule above verbatim; limitations (off-manifold replacement; faithfulness to the model is not correctness about the machine; the explanation covers the point model, not the interval).
- The sensor-level secondary analysis (same module, own table in the report, labelled secondary).
- `tests/test_faithfulness.py`.

**Tests** (synthetic; no real data)
- Linear toy model with known weights: the top-3 columns by |contribution| give a larger effect than random; ratio and win share match hand-computed values.
- `verdict`: ratio exactly 3.0 passes, 2.999 fails; win share 0.75 passes, 0.7499 fails; direction below 0.75 fails.
- Definitions on hand-made arrays: the median-over-points ratio, the win share against the median random draw (strict), the direction sign rule including `delta = 0` counting as disagreement, the zero-denominator cases (+infinity and left out, with counts).
- Anomaly point selection: depends on scores and threshold only (called with no explainer in scope), at most 25 per file, seeded, same list on a rerun.
- Sensor-level secondary: replaces all of a sensor's columns and nothing else; never enters `verdict`.
- Same seed gives the same draws and result; other seed differs. Random draws are without replacement and the right size.
- Median reference uses only the rows given and equals `numpy.median`; replacing columns changes only those columns.
- No test data: `final_test.load_final_test` and `load_cmapss(..., "test", ...)` monkeypatched to raise, whole run executes; an `ast` scan asserts neither module nor script imports `final_test` or names the test files or the `"test"` split (as in `tests/test_final_test.py`).
- Report refuses to overwrite and prints the rule; `--print` writes nothing; dirty tree refuses when writing.

**Learning loop.** Brief: what faithfulness does and does not show (the model does depend on these inputs; not that the model is right). Prediction before the run: RUL ratio (below 3, 3 to 10, above 10) and the anomaly ratio; whether direction agreement is above 0.75. Walk-through; change-and-predict: k = 1 or the sensor-level grouping on a scratch copy, printing only. Explain-back questions into decisions.md.

## Order of work and commits

One sub-ticket at a time; I stop after each, list the files, suggest a commit message, and wait for "next".
1. TAT-74: CLAUDE.md, `uv add shap` (after showing the resolve), support module, test, check script. You run the check. **Stop and report if it fails.**
2. TAT-75: RUL SHAP.
3. TAT-76: anomaly SHAP and deviation view.
4. TAT-77: faithfulness; you run the script; the report is committed under TAT-77. No number goes into README or PRD until you reproduce it; every number I show is unreproduced.

## Open questions for Ganesh

Frozen decisions take precedence; for the rest I took the defaults of the first draft.

1. Pass numbers 3.0 / 0.75 / 0.75: accepted (frozen decision 6).
2. Interventional background: it failed the TAT-74 check for the RUL model; Ganesh chose path-dependent for both models (2026-12-27).
3. Replacement unit: feature level (frozen decision 3).
4. Anomaly points: alarms only, up to 25 per file, selected before SHAP (frozen decision 4).
5. R = 100: default kept, not changed after the first run. (Background sizes: no longer applicable.)
6. Sensor-level importance for the overlap statistic: sum of absolute contributions of the sensor's features.
7. The deviation view is not perturbation-tested (a display, not an attribution).
8. `shap`: frozen decision 5.
9. Nothing is added to the PRD "Changes during this stage" list now; no ticket was added after the plan was set.

Nothing open, except what the TAT-74 check may turn up.

## Changes to this plan

Version 2, 2026-12-27, after Ganesh's approval. What moved from the first draft:
- RUL background: first stratified over cycles 1..lifetime instead of cycles >= 30; then removed with all backgrounds (see below).
- Replacement unit frozen at feature level; sensor-level replacement added as a secondary, reported-only analysis.
- Anomaly points: selection made explicitly before any SHAP computation, recorded in the report.
- `shap` condition tightened: no existing package may change version.
- Faithfulness quantities redefined: ratio is the median over points of `|delta top-3| / mean |delta random-3|`; win share compares with the median random draw; direction agreement is per point on the summed top-3 SHAP (it replaced my per-column check). Ranking is by absolute contribution for both models (the first draft ranked the anomaly model by signed contribution), effects are absolute for the ratio and win share. I added a mechanical rule for a zero random effect.
- Isolation Forest score-unit values described as a proportional rescaling, not exact SHAP on the score; the base-equal row is flagged and not divided (tolerance 1e-6 on path length).
- Open questions closed with the defaults.

TAT-74, during coding (2026-12-27):
- `src/telltale/explain/background.py` (both background draws) was written for the check and then deleted: see the decision change below.
- `src/telltale/explain/check_inputs.py` holds the loading of the real models and validation rows for the check, so the script stays thin.
- The check calls shap with `check_additivity=False` and applies its own 1e-6 tolerance, so the report shows the size of every gap instead of shap raising on the first one.
- Resolve result for `shap`: adds `shap` 0.54.1, `slicer` 0.0.8, `tqdm` 4.70.2; no existing package changed (no numba or llvmlite).
- **Decision change, 2026-12-27 (frozen decision 1):** the TAT-74 check failed for interventional TreeSHAP on the RUL model (max gap to `predict` 1.06 cycles; on all 100 validation cuts; 4.25 on a synthetic model; also with a one-row background). The anomaly model passed interventional (1.97e-7) and path-dependent was exact for both (4.5e-13 and 1.1e-14). Ganesh chose `tree_path_dependent` for both models. Removed: background code, the 300/294-row backgrounds, the background section's table. Added: a strict xfail test pinning the interventional finding. The secant rescaling of the anomaly score stays; the sign is documented (positive raw contribution = longer path = less anomalous).
- Also found: shap silently subsamples any background above 100 rows at random unless a masker with `max_samples` is passed. Not relevant now that no background is used.
