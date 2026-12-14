# Plan: Stage 1 release fixes (TAT-42)

Parent: TAT-42 (GitHub #58, Stage 1), branch `TAT-42-stage1-release-fixes`. No sub-tickets: every commit uses `TAT-42`, titled `TAT-42: <Short title>: <description>`. One part at a time; after each I stop, list the files changed, suggest a commit message and wait for "next". Commit of this plan: `TAT-42: Plan: add Stage 1 release fixes plan`.

## Goal

Close the issues from the Stage 1 review so `dev` can be released as `stage-1`. The exit criterion already passed; nothing here changes code that produced a result, scores any file, or touches `data/splits/`, `configs/` or the frozen test run. I never run `scripts/final_eval_skab.py` and never open SKAB test files.

## Parts

### 1. README status and results wording; header note in the report
Files: `README.md`, `reports/stage1_test_results.md`.
- Project status: "Stage 1 complete, pending release." (Stage 0 line: tagged `stage-0`, no longer "pending release".)
- Results section: state that the test results come from Ganesh's one-time run at commit `79894d7`, with code and configs unchanged since (the only later code change is the print-only `scripts/posthoc_failure_analysis.py`), and that the run cannot be rerun (the script refuses once the report exists). "12 settings were chosen on 7 validation files" becomes "chosen from 12 settings".
- Add: `other/3` falls below flag-every-row (0.388 against 0.555, plain F1, from the report).
- Add the limitation from PRD section 4: the window length was chosen after exploring all files, including those now in test.
- `reports/stage1_test_results.md`: a header note with the same reproduction statement, placed above the generated text; no generated line or number is edited.
- No new numbers; everything is copied from the report.

### 2. Failure analysis wording
File: `docs/stage1-failure-analysis.md`.
- Post hoc numbers reproduced by Ganesh on 14 Dec 2026; remove "unreproduced" from that section (intro and the "Post hoc" heading are already worded this way; I will check every remaining occurrence).
- The validation figure 0.734 stays labelled unreproduced unless you reproduce it (open question 2).

### 3. Decision log
File: `docs/decisions.md`.
Rows (date 2026-12-14 unless you say otherwise):
- Isolation Forest design: `window-v1` features, 40 per row (8 raw, plus mean, std, slope and deviation over the previous k rows for each of 8 sensors; deviation added because a tree cannot form a difference from separate columns); fit on 296 normal scored rows per training file, drawn without replacement with seed 2026, so no file outweighs another; 12-setting grid (k in 10/30/100, trees 100/300, max_samples 256/1024); choice by best pooled plain F1 on validation, ties to the smaller k, fewer trees, smaller max_samples. Alternatives and reasons from the Isolation Forest plan.
- One-time test-run protocol: refusal checks (clean tree, frozen hashes, config hashes, report absent, floor/sklearn/seed checks, validation reproduction of the thresholds), `--rehearse` on validation, report written with exclusive create, MLflow `skab-final-test` with `final_test=true`, post hoc description allowed after the run (Option B).
- Outcome: Stage 1 exit criterion PASS. No numbers beyond the PASS line; the numbers stay in `reports/stage1_test_results.md`.
- TAT-42 itself (CLAUDE.md rule for tickets added after the plan): why it was added.
- New "Stage 1" section under Explain-back, with your answers. I add the questions and a placeholder; you paste the answers; I do not draft them unless you ask (the Stage 0 note says Claude-drafted answers were proofread by you, so say which you want).

### 4. Synthetic results (waits for your rerun)
File: `docs/stage1-synthetic.md`, plus a link line in the README.
- You rerun `uv run python scripts/run_synthetic.py` (validation files only) and paste or point me to the output. Before you run it I ask for your prediction.
- I write the document from that output only: heading label "synthetic, validation files only, not part of the headline", recovery by type (spike, shift, drift, burst) and magnitude for the three detectors, skipped files named, what it says about H1.3 (z-score catches spikes well, slow drifts poorly), and what it cannot say. Every number marked as from your rerun with its date.
- PRD: no change except H1.3 wording if the result needs it, which I would propose first.
- If you rerun at a dirty tree the runs will be tagged dirty (the review's provenance point); commit first.

### 5. `tracked_run` logs config file hashes
Files: `src/telltale/eval/tracking.py`, `tests/test_tracking.py`, and the callers listed in open question 3.
- New keyword-only argument `config_files: Sequence[Path] = ()` on `tracked_run`. Each file's SHA-256 (the existing `sha256_file`) is logged as param `config_sha256.<file name>` next to the manifest hashes. A missing file raises before any run is created. A caller param that uses the reserved prefix `config_sha256.` is refused, as for `manifest_sha256.`. Two files with the same name are refused.
- Tests (no raw data): hash param equals the file's SHA-256; several files; none given logs nothing extra; missing file raises and creates no run; reserved key clash; changing a file changes the logged hash; test-split and dirty-tree guards unchanged.
- Learning loop: this is non-boilerplate. I give a short concept brief first, ask you to predict the effect of the tests before I run them, and afterwards walk through the code and pose the explain-back questions. Per the saved note, steps 4 and 5 for it can join the Stage 1 explain-back list.
- Existing runs are not rewritten; only future runs carry the hashes. `scripts/final_eval_skab.py` is not run again.

### 6. PRD Stage 2 carry-overs, and the PRD change list
File: `docs/PRD.md`.
- Stage 2 gets "Carried over from the Stage 1 review": (a) choose hyperparameter grids so the best setting is not at an edge; widen and rerun on validation if it is; (b) a final-scoring-only entry point for FD001 test data, so no other code path loads it (this joins the existing Stage 0 carry-over line, which I keep in one place and do not duplicate); (c) a trivial baseline (constant RUL; the PRD's constant training-mean RUL already is one) shown in every Stage 2 results table from the start, as flag-every-row is in Stage 1.
- Stage 1 "Changes during this stage": one line for TAT-42 (release fixes: documentation, synthetic report, config hashes in MLflow), reason in `decisions.md`.

## Tests and checks

- Part 5 adds tests; everything else is documentation.
- At the end: `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest -rs`, output shown.
- Docs never gain a metric that Ganesh has not reproduced; any number I show is stated as unreproduced.

## Decisions (Ganesh, 2026-12-14)

Plan and order approved. 1: TAT-42 is #58, no sub-tickets, every commit `TAT-42:`. 2: Ganesh reruns `select_iforest.py` (validation only, no `--force`) and says whether it matches; then the "unreproduced" label on 0.734 goes. 3: selection scripts and `run_synthetic.py` pass their config files to `tracked_run`; `log_final` and `final_eval_skab.py` stay unchanged. 4: the report note is added by hand, marked "Note added 14 Dec 2026, not generated by the script", with the same statement in the README. 5: the explain-back section covers all of Stage 1: Ganesh pastes 14 answers (TAT-26, 27, 30, 31, 33, 34, 35, 39, 40); I draft none and use his as given under the existing authorship line. 6: order as proposed.

**Change during part 5 (2026-12-14):** `configs/*.json text eol=lf` added to `.gitattributes`, because `git ls-files --eol` showed the configs as LF in the index but CRLF in the Windows working copy (autocrlf), so a byte hash would differ between machines. Same approach as for `data/splits/*.json`. After it is committed, the working copies of `configs/` are refreshed so they become LF. `tracked_run` also refuses a caller param starting with `config_sha256.`, and a missing config raises before any run or store is created.

## Open questions (resolved, kept for the record)

1. **GitHub issue number** for TAT-42 (the PR description needs `Closes #…`), and confirm no sub-tickets, so every commit is `TAT-42: …`.
2. **Validation F1 0.734** in the failure analysis: leave as "unreproduced", or will you rerun `select_iforest.py` (validation only) so I can drop the label?
3. **Which callers pass `config_files`.** Recommended: `select_zscore.py`, `select_zscore_fixed.py`, `select_iforest.py` and `run_synthetic.py` (through `log_result` in `report.py`, one added argument), so future selection runs record the config they compared against. `final_eval.py`'s `log_final` stays unchanged: its code is frozen at the commit the test run used, and the script must not run again. Agree?
4. **Header note in the generated report.** Editing `reports/stage1_test_results.md` by hand is the only change to a file the script wrote. I add one clearly separated note and edit nothing generated. OK, or would you rather keep the note in the README only?
5. **Explain-back answers.** You paste them, as you said. Should I also list the deferred steps 4–5 questions per sub-ticket (TAT-26 to TAT-35) in that section, or only the Isolation Forest, protocol and `tracked_run` ones?
6. **Order.** Proposed: 1, 2, 3, 5, 6, then 4 when your rerun is done (it is the only part that waits on you). OK?
