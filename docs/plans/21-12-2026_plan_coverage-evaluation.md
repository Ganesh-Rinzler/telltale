# Plan: one-time coverage run on the test set (TAT-64)

Parent: TAT-64 (GitHub #86, Stage 3), branch `TAT-64-coverage-evaluation`. One sub-ticket: TAT-65 (#87). Commit of this plan and the noise script, under the parent: `TAT-64: Plan: add coverage evaluation plan and verdict noise script`.

**This is the disclosed second use of the official FD001 test set** (point metrics were reported in Stage 2). The report, the README lines and the decision rows all say "second use of the test set". Nothing is chosen or changed after the run.

## Goal

Measure once, on the 100 test engines, how often the frozen 90% intervals contain the true RUL, how wide they are, and give the Stage 3 exit verdict.

## What is already known about the test set

- The point model was scored on it in Stage 2, and `reports/stage2_test_results.md` lists its error on every engine.
- So rule A's figures and the split conformal row (point +/- the stored q) are already fixed by that report. Neither is new evidence. I have not computed them and will not before the run.
- The CQR intervals and rule B have never been computed on test engines.
- The verdict rule below is written after the Stage 2 test result was seen.

## Verdict rule (fixed before any code runs on test)

`coverage = (engines with lower <= true RUL <= upper) / 100`, for the CQR intervals of `configs/rul_intervals.json`.

**STAGE 3 EXIT: PASS** if `0.80 <= coverage <= 0.97`, both ends included, unrounded. Otherwise **FAIL**.

Mean width and interval score are reported beside it and are not part of the verdict. Split conformal is a reference row with no verdict. The lower end is the qualification threshold already used on validation; the upper end is there so that wide intervals cannot pass by covering nearly everything.

PRD Stage 3 Exit line, to be written before the run:

> **Exit:** coverage close to the target on held-out data, with width reported and not inflated to get there. Refined on 21 Dec 2026, before the run: PASS if the coverage of the chosen intervals on the 100 official FD001 test engines (second use of the test set) is between 0.80 and 0.97 inclusive, unrounded; mean width and interval score are reported beside it, with split conformal as a reference.

## Noise in this verdict

From `scripts/sim_coverage_verdict.py`: exact probabilities on assumptions, no project data. Not results. It assumes calibration and test points are exchangeable.

A valid 90% method, over calibration draws (20 points) and 100 test engines: observed coverage has mean 0.905 and standard deviation 0.069.

| Pass band | A valid method FAILS |
| --- | ---: |
| [0.75, 0.97] | 16% |
| [0.80, 0.95] | 34% |
| **[0.80, 0.97]** | **21%** (8% below, 13% above) |
| [0.80, 0.99] | 10% |
| [0.80, 1.00] | 8% |
| [0.85, 0.97] | 31% |

Chance of PASS when the true coverage on test engines is fixed:

| True coverage | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 | 0.97 | 0.99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [0.80, 0.97] | 2% | 15% | 56% | 93% | 100% | 88% | 58% | 8% |
| [0.80, 0.99] | 2% | 15% | 56% | 93% | 100% | 99% | 95% | 63% |

Reading it:

- About one valid method in five fails [0.80, 0.97], mostly on the upper end. Q was one draw of 20 points and is already fixed, so more test engines would not remove that part.
- A PASS cannot tell 0.85 from 0.95, and passes a true 0.80 only about half the time.
- **Exchangeability is doubtful here.** Calibration cuts are uniform between cycle 30 and failure; how the test recordings were truncated is unknown. Coverage can differ from the table for that reason alone.

## Secondary analysis (declared now, report only, no verdict)

The lower-bound rule on the 100 test engines: A point prediction against B CQR lower bound, with the columns and bands of `reports/stage3_lower_bound_validation.md` (late count, largest and mean late error, mean wasted life with the early count, RMSE, NASA total and mean, top point share).

## Refusals (all before any test file is read)

1. Git tree not clean.
2. `reports/stage3_test_coverage.md` exists. No `--force`.
3. A frozen file differs from `manifest_hashes.json`.
4. Config hashes: the Stage 2 checks on `rul_baselines.json` and `rul_gbm.json`; every hash inside `rul_intervals.json`; and `rul_intervals.json` itself against the hash logged by the `fd001-intervals` CQR runs.
5. scikit-learn version, model arguments, quantile arguments or kept columns differ.
6. The refit does not reproduce: the point model's selection-time validation RMSE; `cqr_q` and `split_q` on the calibration cuts; the logged validation coverage, width and interval score of CQR (all relative 1e-9).

`load_final_test` then hashes the test files before parsing them. The calibration engines are read here, only to reproduce `cqr_q` and `split_q`; the stored values are the ones applied.

## Files (TAT-65)

- `scripts/final_eval_coverage_fd001.py` (new; see open question 1): refusals, load, score, report, MLflow. `--rehearse` runs the same path on the 100 validation cuts: no test file, no report, no MLflow runs, no clean-tree or report guard, and a banner saying it is not a result.
- `src/telltale/rul/coverage_eval.py` (new): verdict, the extra checks, the tables, report text, MLflow logging. It names no test file.
- `src/telltale/rul/lower_bound.py`: the table building is moved into its own function so both reports share it. The validation report must stay identical.
- `tests/test_coverage_eval.py` (new): verdict at 79, 80, 97 and 98 of 100; miss counts and bands by hand; the report says "second use of the test set"; end to end on synthetic engines with the test loader stubbed, including that a failed check never calls it.
- `docs/PRD.md` (Exit line) and `docs/decisions.md` (the verdict rule, the second use, the secondary analysis), both committed before the run.
- `reports/stage3_test_coverage.md`: written by your run, mode `x`.

**Report:** header ("second use of the test set", date, commit, hashes, checks passed); CQR and split conformal pooled and by the Stage 2 true-RUL and history bands (n, coverage, mean width, interval score, late misses, early misses, as counts); the lower-bound tables; `STAGE 3 EXIT: PASS` or `FAIL`.

**MLflow:** experiment `fd001-coverage-test`, split `test`, `final_test=True`: one run per interval method and one per rule.

## Order

1. You OK this plan and commit it with the noise script.
2. Concept brief. I write the code, the PRD line and the decision rows, and run `--rehearse`, `uv run ruff check .` and `uv run pytest -rs`.
3. You commit. The tree must be clean.
4. You predict: CQR test coverage and mean width, the verdict, late counts for A and B. I wait.
5. You run it, once. I never run it on test.
6. Walkthrough, a change-and-predict on hand-made numbers, explain-back. Then the report, README lines, outcome row and answers are committed.

**If it crashes** before the test files are loaded, fix and run again. After that point nobody reruns or patches without your decision, recorded in `docs/decisions.md`; the report is written last and the console output is kept.

## Open questions (my recommendation first)

1. **Script name.** The test-data scan lets only `scripts/final_eval_*.py` import `load_final_test`, so `scripts/final_coverage_fd001.py` would fail the tests. (a) Name it `final_eval_coverage_fd001.py` and leave the guard alone (recommended). (b) Keep your name and widen the guard.
2. **Upper end.** 0.97 as you proposed, which fails a valid method 13% of the time from above; or 0.99, which cuts total false fails from 21% to 10% but passes a true 0.99 63% of the time. I recommend keeping 0.97: it is what gives "not inflated" any force.
