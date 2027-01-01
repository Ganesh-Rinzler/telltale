# Telltale

Anomaly detection, remaining-useful-life (RUL) prediction, uncertainty and explanations on public sensor benchmarks.

## Results

**Stage 1, anomaly detection on SKAB.** Scored once on the 7 held-out test files (7,017 scored rows, 2,605 anomalous). These results come from Ganesh's one-time run at commit `79894d7`; the code and configs are unchanged since (the only later code change is the print-only post hoc script `scripts/posthoc_failure_analysis.py`). The run cannot be rerun: the script refuses once the report exists. Plain F1 is the headline. Point-adjusted F1 counts a whole segment as found after one hit and inflates scores, so it is shown beside it.

| Detector | Plain F1 | Point-adjusted F1 | Average precision | Plain precision / recall |
| --- | --- | --- | --- | --- |
| Isolation Forest | **0.695** | 0.818 | 0.719 | 0.633 / 0.770 |
| Rolling z-score (window 30) | 0.541 | 0.542 | 0.385 | 0.371 / 0.997 |
| Fixed z-score (extra, not in the exit criterion) | 0.594 | 0.695 | 0.667 | 0.475 / 0.795 |
| Flag every row (reference) | 0.541 | 0.541 | 0.371 | 0.371 / 1.000 |

**Exit criterion: PASS.** Isolation Forest's plain F1 is above the rolling z-score by 0.1536 and above flag-every-row by 0.1533. The rolling z-score alarms on 99.7% of rows, so it is no better than flagging every row (-0.0003). It is a floor, not a working detector.

Isolation Forest is not better than flag-every-row on every file: on `other/3` its plain F1 is 0.388, below flag-every-row's 0.555.

Settings were chosen from 12 settings on 7 validation files, and k = 100 is the largest window allowed (the 100-row unscored prefix). Thresholds and settings were fixed before the test run, which happened once.

**Limitation.** The 100-row standardization window was chosen after exploring all files, including those now in the test split ([stage 0 findings](docs/stage0-findings.md), [PRD section 4](docs/PRD.md)). Source: [reports/stage1_test_results.md](reports/stage1_test_results.md). Where it fails: [docs/stage1-failure-analysis.md](docs/stage1-failure-analysis.md). Controlled tests with injected anomalies, on validation files only and not part of the headline: [docs/stage1-synthetic.md](docs/stage1-synthetic.md).

**Stage 2, RUL prediction on NASA C-MAPSS FD001: exit criterion not met.** Scored once on the 100 official test engines, at the last recorded cycle of each, against the official true RUL (not capped). These results come from Ganesh's one-time run at commit `4ada697`; the run cannot be repeated, because the script refuses once the report exists. The exit criterion was fixed before the run: gradient boosting strictly below both baselines on RMSE and on the NASA score (total over engines, lower is better), compared unrounded. Differences are the model minus the constant reference; negative is better. Gradient boosting's settings (cap 200, k 50; learning rate 0.1, 31 leaves) are from `configs/rul_gbm.json`; the report also shows them.

| Model | RMSE | NASA total | NASA mean | RMSE vs reference | NASA total vs reference | NASA mean vs reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant (cap 130), reference | 43.59 | 40,208.4 | 402.08 | - | - | - |
| Linear regression (cap 140) | 23.08 | **2,085.5** | 20.86 | -20.51 | -38,122.9 | -381.23 |
| Gradient boosting (cap 200, k 50, learning rate 0.1, 31 leaves) | **21.76** | 3,582.9 | 35.83 | -21.82 | -36,625.5 | -366.25 |

**Exit criterion: FAIL.** Gradient boosting is below both baselines on RMSE (-1.315496 against linear regression) but above linear regression on the NASA total (+1497.376502). It is the best of the three on RMSE and not on the NASA score.

**Where it fails** (from the saved report only; diagnostic, nothing was changed after seeing it):

| True RUL | n | Constant RMSE | Linear regression RMSE | Gradient boosting RMSE |
| --- | ---: | ---: | ---: | ---: |
| 0 to 30 | 25 | 71.32 | 25.71 | 5.08 |
| 31 to 60 | 14 | 39.77 | 25.38 | 10.48 |
| 61 to 100 | 28 | 10.10 | 22.53 | 29.54 |
| over 100 | 33 | 33.85 | 20.23 | 25.07 |

| Cycles observed | n | Constant RMSE | Linear regression RMSE | Gradient boosting RMSE |
| --- | ---: | ---: | ---: | ---: |
| 1 to 60 | 12 | 30.75 | 13.84 | 30.55 |
| 61 to 100 | 18 | 28.97 | 23.78 | 32.16 |
| 101 to 150 | 34 | 41.98 | 28.33 | 18.07 |
| over 150 | 36 | 53.64 | 19.36 | 13.39 |

- Gradient boosting is best near failure (true RUL up to 60) and for engines observed for more than 100 cycles. On engines observed for up to 100 cycles it is worse than linear regression.
- Its largest errors are late predictions on short histories: unit 67 (71 cycles observed, +74.6), unit 15 (76 cycles, +65.3) and unit 2 (49 cycles, +57.2), where positive means too much life predicted. A late error costs more in the NASA score than an early one.
- The NASA total is concentrated: the single most costly engine is 48.5% of gradient boosting's total (unit 67), 31.3% of linear regression's (unit 41) and 8.8% of the constant's (unit 34).
- Hypothesis, not tested here: early in an engine's life the sensors barely move, so the model cannot tell a high RUL from a very high one.

**Limits.** The RUL cap was chosen on uniform validation cuts, which may not match where the test engines stop. Gradient boosting was chosen from 54 settings in step 1 plus 8 in step 2 (counts from the grids in `configs/rul_gbm.json`, `grids_searched`: 9 caps x 6 window lengths, then a 3 x 3 grid with the step-1 winner reused), after two widenings of the grids, so its validation numbers are optimistic. There was one test run on 100 engines, and the margin on RMSE against linear regression is small; no interval was computed. The test set is now spent for Stage 2 decisions. Proceeding to Stage 3 is a recorded waiver, not a pass: see [docs/decisions.md](docs/decisions.md). Source: [reports/stage2_test_results.md](reports/stage2_test_results.md).

**Stage 3, 90% prediction intervals on FD001 (second use of the test set): exit criterion PASS, on its upper edge.** Scored once on the 100 official test engines, from Ganesh's one-time run at commit `a0abc88`. The rule was fixed before the run: coverage of the chosen intervals (conformalized quantile regression, CQR) between 0.80 and 0.97 inclusive. They covered 97 of 100, so one more covered engine would have been a FAIL.

| Intervals (second use of the test set) | Coverage | Mean width (cycles) | Interval score | Late / early misses |
| --- | ---: | ---: | ---: | ---: |
| CQR (chosen) | 97.0% | 82.78 | 90.00 | 2 / 1 |
| Split conformal (reference) | 97.0% | 103.76 | 108.90 | 3 / 0 |

Both methods cover well above the 90% target on this second use of the test set, so the intervals are wider than that target needs.

The same two methods on the 100 frozen validation cuts, recomputed from the committed configs. These are not held-out results: those cuts chose the point model and the interval method, so coverage here is probably flattered. They are shown beside the test table, not combined with it.

| Intervals (validation, not held-out) | Coverage | Mean width (cycles) | Interval score | Late / early misses |
| --- | ---: | ---: | ---: | ---: |
| CQR (chosen) | 92.0% | 79.74 | 115.07 | 3 / 5 |
| Split conformal (reference) | 98.0% | 104.67 | 129.46 | 0 / 2 |

Source: [reports/stage3_validation_intervals.md](reports/stage3_validation_intervals.md). Its header records the commit, config hashes and that an optional comparison with the logged runs agreed.

Lower-bound rule (second use of the test set; report only, no verdict): acting on the CQR lower bound instead of the point prediction cut late engines from 71 to 2 and the largest late error from 74.6 to 19.8 cycles. Mean wasted life when early rose from 10.4 cycles (29 engines) to 27.3 (98 engines).

**Limits (second use of the test set).** The point model's test errors were already known from Stage 2, and the verdict rule was written after seeing that result; only the CQR intervals and the lower-bound rule were new. The calibration cuts may not resemble where the test recordings stop, so the conformal guarantee may not apply. A valid 90% method would fail this band about 21% of the time (simulation on assumptions, not a result). Source: [reports/stage3_test_coverage.md](reports/stage3_test_coverage.md).

**Known limitations (Stage 3).**

- The PASS is marginal and over-covering: 97 of 100 test engines against a 90% target, with one more covered engine a FAIL. It is a pass on a band, not evidence that coverage is 90%.
- Request size limits (1,000 cycles, 50,000 rows) are checked after the body has been parsed, so an oversized body is still read first.
- Alarm events are runs of consecutive alarmed rows, so one fault can appear as several events when a single row falls below the threshold.
- Very large finite anomaly inputs are either rejected with 422 (when standardizing them overflows, which needs a scale below 1) or scored with 200 and a saturated score: the same score as any reading beyond the range the forest was fitted on, which may or may not exceed the alarm threshold. No magnitude bound was added. An out-of-training-range flag on the response is a Stage 4/5 candidate, to be designed on validation data.
- The API's short-history note rests on validation only.

**Known limitations (Stage 4).**

- Explanations are computed on request and not stored, so the caller must send the history or recording again (it is checked against the recorded hash). The Compose stack is verified by hand, not in CI (CI only checks that the file parses): the models need raw data that CI does not have. Faithfulness of the SHAP rankings was checked on validation data at column level and is weaker at sensor level (see [reports/stage4_validation_faithfulness.md](reports/stage4_validation_faithfulness.md)).
- Migrations run inside the API process at startup. With several API replicas each would run them, so that needs a separate migration step first; the stack here runs one replica.
- The API image is about 1 GB because `mlflow` (with `pyarrow`) is installed although the API never imports it; a separate dependency group for it is the Stage 5 option. A database password with an `@` or other URL characters must be percent-encoded (with Compose, letters and digits only); the service refuses such a URL at startup with a message that does not echo it.

## API

Stage 3 serves the two frozen models (RUL with a 90% CQR interval, Isolation Forest alarms) from one FastAPI service and records every prediction and anomaly run in a database. The service refuses to start unless the model folder matches its manifest, and it needs a database URL, because a result that cannot be recorded is not returned.

```bash
uv run python scripts/build_models.py      # refits and checks the models, writes models/ (needs the downloaded data)
export TELLTALE_DATABASE_URL="sqlite://"   # PowerShell: $env:TELLTALE_DATABASE_URL = "sqlite://"
uv run uvicorn telltale_api.main:app --app-dir services/api
```

The database schema is managed by Alembic migrations in `services/api/migrations`; the API applies them itself at startup (and refuses a database it cannot trust), and `uv run alembic -c services/api/alembic.ini upgrade head` does the same by hand with `TELLTALE_DATABASE_URL` set. A development database made by the Stage 3 code (before migrations) is refused with instructions: mark it once with `uv run alembic -c services/api/alembic.ini stamp 0001`, or drop its tables.

`sqlite://` is an in-memory database for trying it out (it is lost on exit). For PostgreSQL, use a `postgresql+psycopg://` URL as in [.env.example](.env.example), with your own password set in your shell; nothing reads `.env` for you. Endpoints: `GET /health`, `POST /rul/predict`, `POST /anomaly/score`, `GET /predictions/{id}`, `GET /anomaly/runs/{id}`, `POST /predictions/{id}/explain`, `POST /anomaly/runs/{id}/explain`, `POST /predictions/{id}/narrative`, `POST /anomaly/runs/{id}/narrative`; the interactive description is at `/docs`.

**Explanations.** The two explain endpoints return TreeSHAP contributions (`tree_path_dependent`) for a stored prediction or for chosen rows of a stored run, plus the sensor-deviation view for the anomaly rows. They are computed on request and not stored, and the service keeps no histories, so the caller sends the same history or recording again: its SHA-256 must equal the recorded one (otherwise 409, with the first 12 characters of both hashes), and the record must come from the model version being served (otherwise 409). `row_indexes` (1 to 20 distinct positions in the rows sent, each a scored row, so not among the first 100) is required for runs. Every response says what the contributions do and do not show, and points to `reports/stage4_validation_faithfulness.md` for how far they were checked; read that report, not this paragraph, for the numbers. RUL contributions explain the point model only, not the interval. The normal ranges behind the deviation view are built from the SKAB training files by `build_models.py` and stored as `models/deviation_ranges.json` (listed in the manifest), so rerun `build_models.py` after updating.

**Narratives.** The two narrative endpoints take the same history or recording as explain, with the same checks and error order (422, 404, 409), and return a short text built from the same evidence, plus that evidence. The text is a template with fixed wording and `source` is always `"template"`: no language model is used and the service makes no network call for it. An LLM narrator was evaluated twice on validation data and did not pass; the response points to both reports (`reports/stage4_validation_narratives.md`, `reports/stage4_validation_narratives_round2.md`). Nothing is stored. A narrative names the top three drivers only, so there is no `top_n`; for the full table use explain. A request whose evidence cannot be built (a top feature with a contribution of exactly zero) gets 422 from the narrative endpoint while explain still answers it.

### Docker Compose

One command runs the API and PostgreSQL together:

```bash
uv run python scripts/build_models.py        # once, on the host: writes models/ (needs the downloaded data)
cp .env.example .env                         # then set POSTGRES_PASSWORD (URL-safe, e.g. openssl rand -hex 16)
docker compose up --build
curl http://127.0.0.1:8000/health
```

`db` is `postgres:17` with a named volume; `api` is built from [services/api/Dockerfile](services/api/Dockerfile) with the repository root as context. The image holds the code, `configs/` and the frozen `data/splits/` but no data and no models: `./models` is mounted read-only and the service checks it against its manifest at startup (it stops with the list of differences if the mount is missing or stale). The API waits for the database to be healthy, applies the migrations itself, and runs one worker as a non-root user with a read-only root filesystem and a 1 GB memory limit (the database 512 MB). The port is published on `127.0.0.1` only. The password lives in `.env`, which is gitignored; the container environment holds the database URL, which is acceptable for a local stack and not for a shared one. There is no restart policy on the API, so a refusal to start stays visible in `docker compose logs api`. `docker compose down -v` also deletes the database volume.

## How it works

The plan, stages, evaluation rules and architecture are in [docs/PRD.md](docs/PRD.md).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python scripts/download_skab.py     # SKAB, pinned to one upstream commit
uv run python scripts/download_cmapss.py   # NASA C-MAPSS
uv run pytest
```

Without the downloaded data, the tests that need it are skipped. The frozen split files in `data/splits/` are committed and checked by the tests.

`scripts/make_splits.py` and `scripts/make_skab_source.py` write those frozen files. They are already run and committed, and they refuse to overwrite an existing file, so you do not need to run them.

## Data

The datasets are not included in this repository. They are downloaded by the scripts in `scripts/` into `data/raw/`, which git ignores. Each dataset remains under its own terms:

- **SKAB** (Skoltech Anomaly Benchmark), GPL v3.0: https://github.com/waico/SKAB
- **NASA C-MAPSS** (turbofan engine degradation simulation): https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data

## Project status

Stage 0 (data audit and frozen splits) is complete and tagged `stage-0`. Stage 1 (anomaly detection on SKAB) is released and tagged `stage-1`. Stage 2 (RUL prediction on C-MAPSS FD001) is released and tagged `stage-2` with the exit criterion not met; work proceeds to Stage 3 under a recorded waiver (see [docs/decisions.md](docs/decisions.md)). Stage 3 (uncertainty, API and persistence) is released and tagged `stage-3`, with its exit criterion passed on a band's upper edge (see above). Stage 4 (explanations) is released and tagged `stage-4`: the faithfulness half of the exit is met and the narrative half is not met after two rounds, so the API is template-only and Stage 5 proceeds under a waiver (see [docs/decisions.md](docs/decisions.md)).

In both narrative rounds the checker accepted narratives that hand labels marked inconsistent. The API therefore shows the template narrative, built from the evidence, and never calls an LLM at runtime. The LLM narrator, its cache and both evaluation reports are kept as the evaluated attempt: `reports/stage4_validation_narratives.md` (round 1) and `reports/stage4_validation_narratives_round2.md` (round 2). Round 2 is reproduced with `uv run python scripts/eval_narratives.py --show-labels --rater2 data/labels/narratives_round2_rater2.json`. No narrative metric is quoted here; the reports give them with their intervals.

## Reproducing the round-1 narrative evaluation

Stage 4's first narrative evaluation (round 1) is tagged `stage4-narratives-r1`. Round 2's code is at the head of the branch, so reproduce round 1 from the tag in a separate worktree. `models/` and `data/raw/` are not committed, so point the worktree at the main folder's copies:

```bash
git worktree add ../telltale-r1 stage4-narratives-r1
cd ../telltale-r1
uv sync
export TELLTALE_MODELS_DIR=<main folder>/models TELLTALE_RAW_DATA_DIR=<main folder>/data/raw
uv run python scripts/check_dev_narratives.py
uv run python scripts/eval_narratives.py --print-report
```

The round-1 report is `reports/stage4_validation_narratives.md`.

## License

The code in this repository is released under the MIT License; see [LICENSE](LICENSE). The MIT License does not cover the datasets.
