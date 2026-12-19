# Plan: Stage 2 close-out (TAT-54)

Sub-ticket TAT-54 (GitHub #75), on branch `TAT-52-fd001-final-evaluation` (parent TAT-52). Every commit uses `TAT-54:`. Four parts, one at a time; after each I stop, list the files, suggest a one-line commit message and wait for "next". Commit of this plan: `TAT-54: Plan: add Stage 2 close-out plan`.

Documents only. No code, no config, no run, no model change, nothing retuned. I open no test data.

## Goal

Record, in the repo's own documents, that the Stage 2 exit criterion was **not met**, why work proceeds to Stage 3 anyway (your recorded waiver, Option A), what the failure looked like, and what is carried forward. The exit criterion is not reworded. Gradient boosting stays the carried-forward model; linear regression is not substituted because of its test result.

## Number rule

No new number appears anywhere. Every number in the README comes from `reports/stage2_test_results.md` and is copied, not recomputed; I will say where a figure is read off (for example "units 67 and 15" are named only if the report's per-engine table shows them). Computed quantities such as "about three quarters of the NASA total" are not used. `decisions.md`, `PRD.md` and `CLAUDE.md` carry no metric at all. Until you reproduce the report's code path (the second run is refused, so: check code, configs and refits at the recorded commit), the README section says the numbers come from your one-time run, as the Stage 1 section does.

## Part 1: `docs/decisions.md` (decision rows and lessons)

New rows in the Decisions table, dated 2026-12-19, no numbers:

1. **The one test run (TAT-53):** PASS on RMSE against both baselines, FAIL on NASA total against linear regression; exit criterion not met. Verdict only; the numbers stay in `reports/stage2_test_results.md`.
2. **Annotation of the existing "sequence model not pursued" row** (edited in place, nothing deleted): add a sentence that the judgement rested on validation only and the test run did not support "clearly beats". The row keeps its original text and gets the annotation appended, dated.
3. **The FD001 test set is spent for Stage 2 and later decisions.** Any later FD001 test claim must state it was already used. (Reason: a second look at a seen set is weak evidence and the one-time guard already refuses a rerun.)
4. **The waiver:** "Stage 2 exit criterion not met; Ganesh approved proceeding to Stage 3 on 19 Dec 2026. Reason: the failure (over-optimistic late predictions on short histories) is what Stage 3's uncertainty work addresses; a second test run on a seen set would be weak evidence." Alternatives: stay in Stage 2 and improve on validation (Option B); change the criterion (rejected). The exit criterion is not reworded.
5. **Lessons for later stages** (forward-looking, not applied to Stage 2): (a) validation cuts should resemble the intended use and be fixed before any test data; (b) when the scoring metric is asymmetric, selection should guard against large late errors on validation; (c) check the RUL cap for plausibility against training lifetimes.

Format follows the existing rows (date, decision, alternatives, reason). Each lesson in one row or one row with three items: your choice (question 3).

Files: `docs/decisions.md`. Suggested message: `TAT-54: Decision log: record Stage 2 outcome, waiver and lessons`.

## Part 2: `README.md`

- A **Stage 2 Results** section headed "Exit criterion not met", below the Stage 1 block, same style.
- **Test table** copied from the report (constant reference row first; RMSE before NASA total, NASA mean and the differences), then the verdict line: PASS on RMSE against both baselines, FAIL on NASA total against linear regression, so the criterion is not met. It says this is the official FD001 test set, last cycle of each of the 100 engines, true RUL uncapped.
- **Failure analysis from the saved report only:**
  - the two band tables (true RUL and cycles observed), copied;
  - gradient boosting's large late errors on engines with short observed histories, pointing at named rows of the report's per-engine table;
  - the share of the NASA total from the largest engine, per model, copied from the report;
  - the cause as **hypothesis, not finding**: sensors barely move early in an engine's life, so the model cannot tell high RUL from very high RUL; it is not tested here.
- **Limits stated:** cap chosen on uniform validation cuts (a design that may not match where test engines stop); gradient boosting chosen from 54 step-1 settings plus 8 step-2 settings after two grid widenings, so validation numbers are optimistic; one test run, which cannot be repeated.
- A sentence that the numbers come from your one-time run at the commit recorded in the report, with the report linked.
- **Project status:** "Stage 2 complete, exit criterion not met, proceeding to Stage 3 under a recorded waiver" (see `docs/decisions.md`). The Stage 0 and Stage 1 sentences are left as they are.

Files: `README.md`. Suggested message: `TAT-54: README: add Stage 2 results and failure analysis`.

## Part 3: `docs/PRD.md`

- **Stage 2:** an "Outcome" line (exit criterion not met, waiver date 19 Dec 2026, pointer to `decisions.md`), and a "Carried into Stage 3" list with the three lessons. The Exit line, methods, evaluation and hypotheses are not changed (no rewording of the criterion).
- **Stage 3 methods:** two added bullets: report intervals with particular attention to short observed histories; evaluate whether a lower-bound decision rule reduces late (costly) errors, on calibration and validation data only.
- **"Changes during this stage" list for Stage 2** (CLAUDE.md requires one for tickets added after the plan was set, with a decisions row): lines for TAT-52 to TAT-54 if you want them (question 4).

Files: `docs/PRD.md`. Suggested message: `TAT-54: PRD: add Stage 2 outcome and Stage 3 methods`.

## Part 4: `CLAUDE.md`

Under the "Current stage" line add exactly: "Stage 2 closed with exit criterion not met; Stage 3 approved by Ganesh under a recorded waiver (see docs/decisions.md)." The current-stage line itself is not changed; that happens at the start of Stage 3.

Files: `CLAUDE.md`. Suggested message: `TAT-54: CLAUDE.md: note Stage 2 closure and Stage 3 approval`.

## Final check

`uv run ruff check .` and `uv run pytest -rs` after part 4, output shown. Docs only, so both should be unchanged from the last run (616 passed).

## Tests

None added; no code changes. Checks by reading: no metric in `decisions.md`, `PRD.md` or `CLAUDE.md`; every README number appears in `reports/stage2_test_results.md` (I will diff the numbers by search before handing over).

## Open questions (my recommendation first)

1. **README section placement:** after the Stage 1 block, before "How it works" (recommended).
2. **Hypotheses H2.1 and H2.2 in the PRD:** leave their text unchanged (recommended); the Outcome line gives the result in words only: H2.1 not supported on NASA total against linear regression, H2.2 consistent with the report for gradient boosting. Or leave H2.x out of the Outcome line.
3. **Lessons in `decisions.md`:** one row with the three lessons (recommended) or three rows.
4. **PRD "Changes during this stage" for Stage 2:** add lines for TAT-52 (final evaluation), TAT-53 (one-time test run) and TAT-54 (close-out), with the decisions rows as their reasons (recommended, per CLAUDE.md), or skip.
5. **Stage 2 explain-back:** the deferred learning-loop items (change-and-predict, explain-back answers for TAT-43 to TAT-53) are still open. "Stage 2 complete" in the README then means the work and the evaluation, not the learning loop. I recommend a separate sub-ticket for them (your ID) and a README/decisions note only once they are recorded. Should the status line say so now?
6. **Stage 1 status in the README** ("complete, pending release") is not touched, as it is yours to update at release.

## Changes after your answers (2026-12-19)

1. Part 1: the lessons are **three rows**, one per lesson.
2. Part 3: the Outcome line says in words: H2.1 supported on RMSE, not on NASA total against linear regression; H2.2 supported (errors largest on short observed histories). The hypotheses themselves are unchanged. The "Changes during this stage" list gets **one line, for TAT-54 only** (TAT-52 and TAT-53 were planned at the start).
3. **New part 5, "Stage 2 explain-back"**, inside TAT-54, no separate ticket: before I draft it I give the questions for TAT-43 to TAT-53 and the deferred change-and-predict items; you paste your answers into `docs/decisions.md` before the release (as in Stage 1, with the authorship line). The README status "complete" then covers the learning loop too. Suggested message: `TAT-54: Decision log: add Stage 2 explain-back answers`. The final `ruff` and `pytest` run moves to after part 5.
4. Question 6 stays as it was: the Stage 1 status line is untouched.

