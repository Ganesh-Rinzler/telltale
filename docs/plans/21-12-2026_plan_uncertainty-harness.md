# Plan: uncertainty harness (TAT-55)

Parent: TAT-55 (GitHub #77, Stage 3), branch `TAT-55-uncertainty-harness`. Sub-tickets in order: TAT-56 (#78) Stage 3 housekeeping, TAT-57 (#79) interval metrics, TAT-58 (#80) frozen calibration cut points. After each sub-ticket I stop, list the files, suggest a commit message and wait for "next". Commit of this plan, under the parent: `TAT-55: Plan: add uncertainty harness plan`.

## Goal

Put in place what the interval methods need before any interval exists: the recorded Stage 3 decisions, the interval metrics, and the frozen calibration cut points. No model is fitted, no interval is computed and no dependency is added. Nothing here reads FD001 test data.

## Data roles in this ticket

| Data | Use here |
| --- | --- |
| 60 fit engines | nothing |
| 20 validation engines | nothing (their cuts file stays untouched) |
| 20 calibration engines | cut points only, from lifetimes (no sensor values) |
| official test set | nothing |

## Stage 3 decisions (from Ganesh, recorded in TAT-56)

1. Coverage on held-out data is measured once on the official FD001 test set, as a disclosed second use (point metrics were reported in Stage 2). Nothing in Stage 3 is chosen with it. Validation coverage is reported beside it.
2. Calibration cut points: one per calibration engine, stratified uniform, minimum history 30, seed 2026, in a new hashed file.
3. Interval methods: split conformal (reference) and conformalized quantile regression (candidate), chosen on validation by interval score, with coverage required near 90%.
4. fastapi, uvicorn, sqlalchemy, psycopg and Docker Desktop (local PostgreSQL) are approved for TAT-66 only.

## Limitation, stated up front

Calibration and validation cuts are uniform between cycle 30 and failure. The test recordings stop by a rule we do not know, and Stage 2 recorded that validation cuts should resemble the intended use. The conformal coverage guarantee assumes calibration and scored points are exchangeable, so it holds for points cut this way and is not guaranteed for the test engines. Validation coverage is also optimistic: the validation engines chose the Stage 2 model and will choose the interval method.

## TAT-56 (#78): Stage 3 housekeeping  [boilerplate]

- `CLAUDE.md`: "Current stage: Stage 3 — uncertainty, API and persistence." The waiver line stays.
- `README.md`, Project status only: Stage 1 is released and tagged `stage-1`; Stage 2 is released and tagged `stage-2` with the exit criterion not met. (Both tags exist locally.)
- `docs/decisions.md`: one row per decision 1–4, and one row: "PR #76 was merged into `main` instead of `dev`; treated as the Stage 2 release (tag `stage-2`); `dev` synced afterwards."
- `docs/PRD.md`, Stage 3: the Evaluation line says coverage is measured once on the official FD001 test set, a disclosed second use with nothing chosen from it, with validation coverage beside it. "Last updated" date bumped.

## TAT-57 (#79): interval metrics  [core: learning loop]

**Files**
- `src/telltale/eval/interval_metrics.py` (new).
- `src/telltale/eval/bands.py` (new): `TRUE_BANDS`, `OBSERVED_BANDS`, `band_label`, `in_band`, moved unchanged from `rul/final_eval.py`.
- `src/telltale/rul/final_eval.py`: imports those four names instead of defining them. No behaviour change.
- `tests/test_interval_metrics.py` (new).

**Definitions** (alpha = 0.1; inputs `lower`, `upper`, `true`, with `true` the uncapped true RUL)
- Coverage: share of points with `lower <= true <= upper` (bounds included).
- Mean width: mean of `upper - lower`.
- Interval score (Gneiting & Raftery, 2007), mean over points, lower is better: `upper - lower`, plus `(2/alpha)(lower - true)` if `true < lower`, plus `(2/alpha)(true - upper)` if `true > upper`.
- Misses: a **late** miss has the truth below the lower bound (the engine fails sooner than the whole interval says); an **early** miss has the truth above the upper bound. Report the number of misses and the late and early shares of them. With no misses the shares are undefined and print as `-`.
- Inputs: 1-D, same length, non-empty, finite, `lower <= upper`, else `ValueError`.

**Interface**
- `interval_metrics(lower, upper, true, alpha=0.1) -> IntervalMetrics` (n, coverage, mean width, interval score, misses, late share, early share).
- `metrics_by_band(values, bands, lower, upper, true, alpha=0.1)`: one entry per band; an empty band has no metrics; a point that falls in no band raises.
- `interval_table(...)`: Markdown, pooled row first, then the true-RUL bands, then the observed-history bands. n, coverage, width and score always appear together.

**Tests (hand-checkable):** three points (inside, below, above) with coverage, width and score worked by hand; truth exactly on a bound counts as covered; a late and an early miss of the same size cost the same in the score but are counted separately; no misses; a different alpha changes only the penalty; band edges 30/31 and 60/61; empty band; a point outside every band; each bad input. The existing `test_rul_final_eval.py` must pass unchanged.

**Learning loop:** concept brief on why coverage alone can be gamed by width, and what the score trades off. Before the tests run you predict a small case (which of a narrow and a wide interval set scores lower). Then walkthrough, one change with a prediction (alpha), and explain-back.

## TAT-58 (#80): frozen calibration cut points  [core: learning loop]

**Files**
- `src/telltale/data/cuts.py`: `CALIBRATION_CUTS_FILENAME = "cmapss_fd001_calibration_cuts.json"`, `CALIBRATION_CUTS_PER_ENGINE = 1`. The builder and validator already take `split="calibration"`.
- `scripts/make_cuts.py`: `--split {validation,calibration}`, default `validation`. The split sets the file name and cuts per engine. It still refuses before building if the file exists.
- `data/splits/cmapss_fd001_calibration_cuts.json`: written by your run (`uv run python scripts/make_cuts.py --split calibration --seed 2026`), never by me.
- `data/splits/manifest_hashes.json`: you add the hash.
- `tests/test_split_manifests.py`: the new name joins `HASHED_FILES`.
- `tests/test_cuts.py`: calibration builder, validator and script cases, and the real-file checks.

The dataset field stays `cmapss_fd001_cuts`; the split key inside `cuts` tells the two files apart. The validation cuts file and its hash do not change.

**Tests:** one cut per calibration engine inside 30..lifetime; no fit or validation engine accepted; script writes once, never overwrites either file, and the calibration run leaves the validation file alone; real file (fails, not skips, when missing) has seed 2026, split `calibration`, one cut per engine, exactly the manifest's engines, the manifest hash, and rebuilds from training lifetimes (this one skips without raw data).

The real-file tests and the hash test fail until your run and the hash line exist. All of it goes in one commit, so `dev` never sees that state.

**Learning loop:** concept brief on why conformal needs one point per engine. Before you run the script you predict the lowest and highest calibration cut and how many of the 20 leave a true RUL above 125. Then walkthrough, one change with a prediction, and explain-back.

## Cross-cutting

- No new dependency. No MLflow runs (no model, no result).
- At the end: `uv run ruff check .` and `uv run pytest -rs`, output shown. Any number stays marked unreproduced until you rerun it.

## Open questions

1. **Band constants.** Move them to `eval/bands.py` (recommended: one definition, and `eval/` need not import `rul/`), or leave `rul/final_eval.py` untouched because it produced the Stage 2 report, and copy them with a test that the two are equal?
2. **"Coverage near 90%"** (decision 3) needs a number, for example at least 88% on validation. It is not needed in this ticket, but it must be fixed before the first interval is computed. I suggest settling it in the plan for the interval-method ticket.
3. **Crossed bounds.** Conformalized quantile regression can produce `lower > upper`. The metrics here raise on that; how the method repairs it belongs to that later ticket. OK?
4. **Learning loop timing.** All steps per sub-ticket (recommended), or defer change-and-predict and explain-back to the end of Stage 3 as before?
