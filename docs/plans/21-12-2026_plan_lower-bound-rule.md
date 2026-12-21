# Plan: lower-bound decision rule (TAT-62)

Parent: TAT-62 (GitHub #84, Stage 3), branch `TAT-62-lower-bound-rule`. One sub-ticket: TAT-63 (#85) lower-bound rule evaluation. Commit of this plan, under the parent: `TAT-62: Plan: add lower-bound rule plan`.

## Goal

Does acting on the CQR lower bound instead of the point prediction reduce late, costly errors, and what does it cost in wasted life? Report only: no tuning, no config change, no new dependency, no FD001 test data.

## Data roles

| Data | Use here |
| --- | --- |
| 60 fit engines | refit of the point model and the two quantile models |
| 20 validation engines | the comparison, at the 100 frozen validation cuts |
| 20 calibration engines | not read |
| official test set | not loaded |

**Why calibration is excluded** (the ticket title says "and calibration"). Q is the 19th smallest of the 20 calibration scores, `max(lo - y, y - hi)`. So at most 1 of the 20 calibration points can lie below `lo - Q`, whatever the model is worth. Counting late errors of rule B there would measure the construction of Q, not the rule. The PRD ("on calibration and validation data only") limits which data may be used; using validation only stays inside it.

**What validation can and cannot show.** These cuts chose the point model and chose CQR over split conformal, so both rules are probably flattered here. The 100 points come from 20 engines and are correlated. Also, rule B's late points are exactly CQR's late misses on validation, which the TAT-61 report already printed: a prediction of B's late count is partly recall, not a blind prediction.

## The two rules (fixed)

- **A, point:** the gradient boosting prediction, unclipped, as scored in Stage 2.
- **B, lower bound:** the CQR lower bound `max(lo - Q, 0)` with sorting and midpoint repairs as configured, Q = `cqr_q` from `configs/rul_intervals.json`.

No other quantile, offset or alpha is computed.

## Definitions

For each rule, with estimate e and uncapped true RUL t:

- RMSE, NASA total and NASA mean, over all points (`eval/rul_metrics.py`).
- Late: e > t. Count, mean size and largest size of e - t over the late points.
- Early: e < t. Count and mean wasted life t - e over the early points. The early points differ between the rules, so the count is shown beside the mean.
- Share of the NASA total from the single most costly point (`gbm.top_cut_nasa_share`).
- All of the above pooled, by the true-RUL bands and by the observed-history bands (`eval/bands.py`). An empty set prints `-`.
- The number of points where B's estimate is above A's (the quantile models are fitted separately, so B is not below A by construction).

## Checks before anything is scored (any failure refuses)

1. Frozen files against `manifest_hashes.json`.
2. `configs/rul_gbm.json`: its SHA-256 equals `gbm_config_sha256` in `rul_intervals.json`; the Stage 2 checks (manifest, cuts and baselines hashes, scikit-learn version, model arguments, kept columns).
3. `configs/rul_intervals.json`: its manifest, cuts, calibration cuts and baselines hashes match the files; scikit-learn version, quantile model arguments and settings match; chosen method is `cqr`. Its own SHA-256 equals the one recorded by the `fd001-intervals` CQR validation runs in MLflow (two such runs exist locally).
4. The point model reproduces its selection-time validation RMSE.
5. The refit CQR intervals reproduce the validation coverage, mean width and interval score logged by those runs (relative 1e-9). This proves the quantile models are the chosen ones without reading calibration engines.

## TAT-63 (#85)  [core: learning loop]

**Files**
- `src/telltale/rul/lower_bound.py` (new): decision metrics, band breakdown, report text, MLflow logging.
- `scripts/eval_rul_lower_bound.py` (new): checks, refits, the two rules, print, save, log. It reuses functions from `rul/final_eval.py` and `rul/conformal.py`; neither is modified, nor is `select_rul_intervals.py`.
- `tests/test_lower_bound.py` (new), synthetic data only: late/early split with e = t counted as neither; sizes and wasted life by hand; NASA total and top-point share by hand; bands cover every point once; empty set prints `-`; the report is deterministic; each check refuses on a mismatch.
- `reports/stage3_lower_bound_validation.md`: written by the run, labelled validation.
- `docs/decisions.md`: the rows below.

**Report file.** No date or commit in it (MLflow records those), so a rerun gives identical text. If it exists, the script does not overwrite it: it prints "matches" or "DIFFERS". `--force` rewrites.

**MLflow.** Experiment `fd001-lower-bound`, split `validation`, one run per rule (`rule=point`, `rule=cqr_lower_bound`), pooled and band metrics, `config_files` = the baselines, gbm and intervals configs.

**Decision rows** (before the run): what is compared and on what; why calibration is excluded. **After your rerun:** one outcome sentence, no figures.

**Learning loop**
1. Concept brief: a point estimate against a lower bound as the trigger for action, and what NASA score and wasted life each count.
2. You predict NASA total, late count and mean wasted life for both rules. I wait.
3. I run the script once; every number is unreproduced until you rerun it.
4. Walkthrough.
5. One change with a predicted effect, on a small hand-made example or the scoring constants, not a new rule run on project data.
6. Two or three explain-back questions, recorded in `docs/decisions.md`.

At the end: `uv run ruff check .` and `uv run pytest -rs`, then the file list and a suggested commit message.

## Open questions (resolved 2026-12-21, kept for the record)

1. **Who runs first:** you run it first, as in TAT-59. I check the wiring on synthetic data only and do not run it on project data.
2. **Proof of the intervals config:** the hash logged by your `fd001-intervals` CQR runs is accepted (check 3), so the script refuses on a machine without that store, as the Stage 2 RMSE check already does.

## Changes to this plan

- 2026-12-21, with the approval: the saved report records the SHA-256 of `configs/rul_intervals.json`. Learning-loop step 3 is your run, not mine.
