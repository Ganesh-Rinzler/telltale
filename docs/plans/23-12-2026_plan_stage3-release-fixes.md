# Plan: Stage 3 release fixes (TAT-69)

Parent: TAT-69 (Stage 3), branch `TAT-69-stage3-release-fixes`, created from `dev` by Ganesh. Sub-tickets in order: TAT-70 validation intervals report, TAT-71 API fixes, TAT-72 Stage 3 close-out docs. GitHub issue numbers: to be given by Ganesh (not invented here). Commit of this plan, under the parent: `TAT-69: Plan: add Stage 3 release fixes plan`.

No code is written until Ganesh approves this plan. Nothing here reads FD001 or SKAB test data. Not touched: `reports/stage3_test_coverage.md` and every other one-time test report, anything in `data/splits/`, `scripts/final_eval_*.py`, `scripts/select_rul_intervals.py`.

## Goal

Close the findings of the Stage 3 review that can be fixed without new evaluation on held-out data: put validation coverage next to the test figure (a committed report), stop the API from reporting internal errors as client errors, and bring PRD, README, CLAUDE.md and decisions.md in line with what Stage 3 did.

## Data roles

| Data | Use here |
| --- | --- |
| 60 fit engines | refit of the point and quantile models (TAT-70) |
| 20 validation engines | the 100 frozen validation cuts, scored (TAT-70) |
| 20 calibration engines | one cut each, only to recompute and check `split_q` and `cqr_q` |
| official test set (FD001), SKAB test files | not loaded, anywhere (script, tests, docs) |

## TAT-70: validation intervals report  [core: learning loop]

**Files**
- `src/telltale/rul/validation_intervals.py`: the check-then-score sequence and the report text.
- `scripts/eval_rul_validation_intervals.py`: thin wrapper. The name does not start with `final_eval_`, so the existing source scan (`tests/test_final_test.py`) forbids it from importing the test entry point, which is wanted.
- `tests/test_validation_intervals.py`.
- Output (written by Ganesh's run, not by me): `reports/stage3_validation_intervals.md`, exclusive create.

**Approach**
1. Mirror the check order of `select_rul_intervals.py` and `serving/build.py`, calling the same `telltale` functions (no copy of selection logic): `verified_hashes`, `fe.check_hashes`, `fe.check_settings`, `conformal.check_calibration_cuts`, refit of the point model on fit engines, `fe.check_features`, `fe.selection_rmse` and `fe.check_reproduction` (refit validation RMSE equals the selection-time value).
2. Read `configs/rul_intervals.json` (`lower_bound.check_intervals_config`). Recompute `split_q` and `cqr_q` from the 20 calibration cuts and refuse unless they equal the config (`coverage_eval.check_quantiles`). No Q is chosen here and no config is written.
3. Score split conformal and CQR at the 100 frozen validation cuts, with the Stage 3 conventions (both bounds clipped at 0, raw quantiles sorted, uncapped truth). Report, for each method: pooled coverage, mean width, interval score, late and early misses, and the same band rows as the test report, using `coverage_eval.interval_rows` so the two reports have identical columns.
4. Header: "validation only, not a held-out result; these cuts chose the point model and the interval method, so coverage is probably flattered"; date; git commit; scikit-learn version; SHA-256 of `rul_intervals.json`, `rul_gbm.json`, `rul_baselines.json`, the FD001 manifest, the validation cuts file and the calibration cuts file; `split_q` and `cqr_q`; "nothing was chosen or changed in this run". The choice rule is not applied; the report only states which method the config says was chosen.
5. The report is written with exclusive create, last. The script refuses on a dirty git tree when it would write (so the commit in the header is the code that ran), and has `--print` to show the report without writing.
6. One MLflow run per method, experiment `fd001-validation-intervals`, split `validation`, config files logged through `tracked_run`. Seeds are those of the configs (2026); nothing random is added.

**Tests** (synthetic world from `tests/conftest.py`; no real data, so they run in CI)
- No test data is loaded: `telltale.data.final_test.load_final_test` and `load_cmapss(..., "test", ...)` are monkeypatched to raise, the whole run is executed, nothing raises. A second test parses the module and script with `ast` and asserts that neither imports `final_test` nor names the test files or the `"test"` split. The synthetic raw folder contains no test files.
- The report text contains "validation only", the config hashes, the commit and both methods; coverage, width and score equal `interval_metrics` on hand-made arrays.
- A report that already exists is not overwritten; a dirty tree refuses; a changed `cqr_q` in the config refuses with the recomputed value named.
- `--print` writes nothing.

**Learning loop.** Concept brief before coding (why validation numbers belong beside the test number, and why they are flattered). Prediction before Ganesh runs it: which method has the higher coverage and the smaller width on validation, and how far the CQR coverage is from the test 0.97. Walk-through after. Change-and-predict: one input to change (for example alpha 0.2 on a scratch copy, printing only). Two or three explain-back questions into `docs/decisions.md`, answered by Ganesh.

## TAT-71: API fixes

**Files**
- `src/telltale/serving/errors.py` (new): `class InputError(ValueError)`.
- `src/telltale/serving/rul.py`, `src/telltale/serving/anomaly.py`: raise `InputError` for problems with the caller's data that the schema cannot see; reword `SHORT_HISTORY_NOTE`.
- `services/api/telltale_api/main.py`: `except InputError` at the two call sites (now `main.py:163` and the anomaly endpoint); a handler for any other exception that logs the traceback server-side and answers 500 with the fixed body `{"detail": "internal error"}`.
- `pyproject.toml`, `uv.lock`: `uv add joblib`.
- `docs/decisions.md`: row for `httpx`.
- Tests: `tests/test_api.py`, `tests/test_serving_rul.py`, `tests/test_serving_anomaly.py`.

**Approach**
- Today any `ValueError` from the offline functions becomes a 422 with its message, so a bug inside scikit-learn or the feature code would be reported to the caller as bad input. The plan: first list every `ValueError` reachable from `RulService.predict` and `AnomalyService.score` after the Pydantic schema has passed (from my read: `features.py` lines 96, 103, 108, 140, 153, 179; `preprocess.py` 32 to 49). For each, decide: caller error, which becomes an explicit `InputError` check in the service before the offline call (for example "history shorter than 1 cycle"), or internal, which stays a plain `ValueError`/other and ends as a 500. The offline functions are not edited.
- The 422 for "too many cycles / rows" and the anomaly "needs more rows than the window" checks stay as they are (they are already explicit `HTTPException`s).
- The 500 body carries no exception text. The traceback goes to the server log only.
- `SHORT_HISTORY_NOTE` becomes: "short history: on validation, interval coverage for histories of up to 60 cycles was lower than for longer ones; the one-time test run did not show this pattern". Wording to be confirmed by Ganesh. The 60-cycle constant is unchanged. No number is added to the note.
- `joblib` is already imported in `serving/rul.py` and `serving/anomaly.py` and arrives through scikit-learn; `uv add joblib` makes it a declared dependency. Approved by Ganesh in the ticket.
- httpx row: 2026-12-23, "`httpx` added as a dev dependency (TAT-67): FastAPI's `TestClient` needs it. Alternatives: no API tests; `requests`. Reason: tests of the endpoints without a running server". Dated when it was added (TAT-67); the row says it records it after the fact.

**Tests**
- A history or recording that the schema accepts but the service rejects as input gives 422 with a message and no traceback.
- An internal failure (a service method monkeypatched to raise `ValueError("secret detail")`, and another test with `RuntimeError`) gives 500, body exactly `{"detail": "internal error"}`, and the text "secret detail" is not in the response. The `TestClient` is built with `raise_server_exceptions=False` for these.
- An internal failure writes nothing to the database.
- The existing 422 and 503 tests still pass unchanged.
- The note text appears for histories of 60 cycles or fewer and not for longer ones; the reworded text contains the word "validation".

**Learning loop.** Concept brief (client error against server error, and why internal detail must not leak). Prediction before running: which of the listed `ValueError`s end up as `InputError`. Walk-through, one change-and-predict, explain-back questions to `decisions.md` for Ganesh.

## TAT-72: Stage 3 close-out docs

Documents only. Nothing is retuned, no report is edited.

**`docs/PRD.md`**
- Stage 3: add **Changes during this stage** (tickets added after the plan was set; reasons in decisions.md): the lower-bound rule also scored on the test set, declared before the run (row 72) and used for no choice, so "on calibration and validation data only" was widened for reporting; the PostgreSQL "datasets" table dropped (row 77); TAT-69 release fixes.
- Stage 3: add **Outcome**: exit criterion PASS under the rule fixed on 21 Dec 2026, on the upper edge of the band; H3.1 and H3.2 verdicts (below); pointer to the reports.
- Line 182: "datasets" struck from the database list, with a pointer to the Changes list.
- Repository tree (lines ~255-276): add `configs/`, `reports/`, `services/api/`, `models/` (gitignored, built), `src/telltale/` `serving/`, and update "Added later".

**`README.md`**
- Stage 3 status line in "Project status" (work in progress, API released to `dev`, not yet tagged; Ganesh tags).
- Validation figures next to the test row (see numbers list: only after Ganesh reproduces them).
- API quickstart: `uv run python scripts/build_models.py`; set `TELLTALE_DATABASE_URL` (PostgreSQL URL, or a SQLite URL for development; see `.env.example`); `uv run uvicorn telltale_api.main:app --app-dir services/api`; endpoints; the service refuses to start without models, a matching manifest or a database URL. The exact uvicorn command is verified by Ganesh before it goes in.
- Known limitations: PostgreSQL integration test is skipped in CI (needs `TELLTALE_TEST_DATABASE_URL`); request size limits are applied after the body is parsed; no migrations (`create_all` only, row 75); alarm segments are fragmented (an alarm run is cut wherever one row falls below the threshold, so one fault can appear as several events); the Stage 3 PASS is marginal and over-covering (97 of 100 against a 90% target; one more covered engine would have failed). The existing README wording on the test result is kept.

**`CLAUDE.md`**: repo layout block gets `serving/` under `src/telltale/`, `services/api/`, `reports/`, `models/` (gitignored). The sentence about folders created only in the stage that needs them is updated, since `services/api/` now exists. Current-stage line stays "Stage 3" until Ganesh closes it.

**`docs/decisions.md`** (rows, dated 2026-12-23 unless Ganesh says otherwise)
1. Lower-bound rule decision: not adopted in Stage 3; the API reports it only as `lower_bound`, a copy of `interval.lower`; which number to act on needs a stated cost of a late failure against a wasted cycle; carried to Stage 4/5.
2. The FD001 test set has been used twice (Stage 2 point metrics; Stage 3 intervals and the lower-bound rule); a third claim must say so; no further evaluation on it is planned.
3. Run `b26fb548` (clean tree, commit `ab6e754`) is the clean twin of `2f1f7803` (dirty tree, commit `2c7506d`), which `reports/stage3_test_coverage.md` cites; identical metrics and config hashes; the report is not edited because it is a one-time report.
4. The PRD sentence "on calibration and validation data only" for the lower-bound rule was widened to include the declared test analysis (pointing to row 72); same ticket as the PRD change.
5. `httpx` row (from TAT-71).
6. Line 237 ("Answers as Ganesh gave them in the session, re-wrapped only; …") is changed to the wording of line 79: "Answers drafted with Claude's help and reviewed by Ganesh." The "re-wrapped only" sentence is dropped from that line, the caption sentence is kept.
- The TAT-68 explain-back is left for Ganesh. I add no heading and no placeholder text for it unless asked.

## Numbers I will put into README or PRD, and where each comes from

| Number | Where it goes | Source | Status |
| --- | --- | --- | --- |
| CQR 97 of 100 = 0.97, width 82.78, interval score 90.00; split 0.97, 103.76, 108.90 | README (already there); PRD Outcome by pointer only | `reports/stage3_test_coverage.md` | existing, Ganesh's one-time run |
| H3.1: width in the true-RUL 0 to 30 band, CQR 55.47 against split 77.33 (test, second use) | PRD Outcome | same report, band rows | existing; the split figure is shortened by clipping at 0, said in the text |
| H3.2: coverage by observed-history band, CQR 100.0% (1 to 60), 88.9% (61 to 100), 100.0% (101 to 150), 97.2% (over 150) | PRD Outcome | same report | existing |
| Validation coverage, width and interval score for both methods | README beside the test row | `reports/stage3_validation_intervals.md`, written by TAT-70 | **not written until Ganesh runs the script and confirms the numbers**; until then the README row has no figures. (I saw earlier figures in the MLflow DB; I will not use them.) |
| 0.80 and 0.97 band; 90% target; simulation "about 21%" | README, PRD | decisions rows 71, 31; existing README text | existing |
| Anything else | not written | n/a | I write no new metric |

H3.1 and H3.2 verdicts are stated in words from those rows: H3.1 (same width everywhere for split conformal; narrower near failure for CQR): supported in direction on the test bands and on validation per the TAT-61 answer, with the clipping caveat; H3.2 (coverage uneven across bands): supported (88.9% in one observed band against 100% in two others, n of 12 to 36 per band, so noisy). Ganesh confirms or edits both before they go in.

## Order of work and commits

Sub-ticket by sub-ticket, stopping after each for Ganesh's commit and "next":
1. TAT-70: module, script, tests; Ganesh runs the script; report committed under TAT-70; explain-back answers by Ganesh.
2. TAT-71: errors, handlers, note, joblib, httpx row.
3. TAT-72: docs, after the TAT-70 report exists, so the README validation row can be filled.

## Open questions for Ganesh

1. GitHub issue numbers for TAT-69 to TAT-72, for the plan header and the PR text.
2. TAT-70: should the report also be checked against the figures logged in MLflow (the script then skips that check where `mlruns/` is missing, as in a clean checkout), or stay independent of MLflow for the check?
3. TAT-70: refuse on a dirty tree when writing (my proposal, so the header commit is meaningful), or write regardless and record the dirty flag?
4. TAT-71: exact wording of the short-history note (proposed above), and whether the 60-cycle limit should stay.
5. TAT-71: on 500, is a fixed `{"detail": "internal error"}` body what you want, or a request id the log can be searched by? A request id would be new behaviour, so I default to no id.
6. TAT-72: one or two decisions rows for the test set and lower-bound rule (I propose separate rows, as listed). Date the httpx row 2026-12-23 or the date of TAT-67?
7. TAT-72: README alarm-segment limitation: I describe it from `serving/events.py` (maximal runs of consecutive alarmed rows); tell me if you want a figure from a real recording, which would need a run you reproduce first.

## Changes to this plan

None yet.
