# Plan: API and persistence (TAT-66)

Parent: TAT-66 (GitHub #88, Stage 3), branch `TAT-66-api-persistence`. Sub-tickets in order: TAT-67 (#89) FastAPI service, TAT-68 (#90) PostgreSQL schema and persistence. Commit of this plan, under the parent: `TAT-66: Plan: add API and persistence plan`.

No code is written until Ganesh approves this plan. Nothing here uses test data: no FD001 test file, no SKAB test file, anywhere (build script, API, tests). Raw FD001 training files and SKAB training and validation files are read by the build script only, for the same roles the configs already record.

## Goal

Serve the two frozen models (RUL with 90% CQR interval, Isolation Forest alarms) from one FastAPI service that refuses to start on any artifact or config that is not the one validated, and store every prediction and anomaly run in PostgreSQL.

## Dependencies (approved)

- Runtime: `fastapi`, `uvicorn`, `sqlalchemy` (2.x), `psycopg`. Pydantic arrives with FastAPI.
- Dev only: `httpx` (needed by `TestClient`).
- Nothing else. No Alembic, no `python-dotenv` (so `.env` is not read by code; see Settings), no auth library.
- `uv add fastapi uvicorn sqlalchemy psycopg` and `uv add --dev httpx` are run at the start of TAT-67 (psycopg at the start of TAT-68). Open question 1 on the `psycopg` extra.

## Design decisions made in this plan

- **Where the code lives.** Reusable logic goes in the package, `src/telltale/serving/`; the web layer goes in `services/api/telltale_api/`, as the PRD says. `scripts/build_models.py` is a thin wrapper.
- **Build re-implements the load-and-check sequence, it does not import it.** `scripts/select_rul_intervals.py` and `select_iforest.py` are scripts, and they stay untouched (they are the reproduction path for reported numbers). `telltale.serving.build` calls the same `telltale` functions in the same order (`fe.check_hashes`, `check_settings`, `refit_models`, `check_features`, `selection_rmse`, `check_reproduction`, `conformal.fit_quantile_models`, `calibrate_cqr`, the logged-interval-metrics reader and `check_interval_reproduction` from `lower_bound.py`; for SKAB `fit_std_floor`, `prepare_files`, `fit_iforest`, `evaluate_iforest`). This costs about 60 lines of orchestration that mirror the scripts.
- **Same code path as offline.** The API calls `telltale.rul.features.transform`, the saved models and `conformal.sort_quantiles` / `cqr_intervals`; it computes nothing of its own. The equality test below is what proves it.
- **Pickles are loaded only after their SHA-256 matches the manifest.** The manifest sits next to the artifacts, so this guards against a stale or swapped file, not against an attacker with write access to `models/`. Said plainly in the docs.

## Artifacts and manifest (TAT-67)

`scripts/build_models.py [--models-dir DIR]` writes, under `models/` (gitignored; folder from `telltale.config.MODELS_DIR`, overridable with `TELLTALE_MODELS_DIR`):

| File | Contents |
| --- | --- |
| `rul_point.joblib` | gradient boosting point model |
| `rul_quantile_low.joblib`, `rul_quantile_high.joblib` | the two quantile models |
| `rul_spec.joblib` | `FeatureSpec` (kept columns, mean, std) |
| `iforest.joblib` | fitted `IsolationForest` and its feature column names |
| `manifest.json` | SHA-256 of each file above; SHA-256 of each config the models came from (`rul_baselines.json`, `rul_gbm.json`, `rul_intervals.json`, `iforest.json`) and of the two split manifests (`cmapss_fd001.json`, `skab.json`); sklearn version; Python version; git commit and dirty flag; `model_version` per model (see below) |

`model_version` = first 16 hex characters of SHA-256 over the model's artifact hashes plus the config hashes it depends on, in a fixed order. The API returns it, and TAT-68 stores it. The full hashes stay in the manifest and in `/health`.

Build order, and what stops it (nothing is written to `models/` unless every check passes; files are written to a temp folder and moved in at the end):

1. `verified_hashes()` (frozen split files unchanged); config hashes and library version against the configs (`check_hashes`, `check_settings`).
2. RUL: load FD001 **train** only; refit point model exactly as `rul_gbm.json` says; kept columns and constant check; refit validation RMSE equal to the selection-time value in MLflow (`check_reproduction`). Refit the two quantile models; recompute split `q` and CQR `Q` on the 20 calibration cuts and compare to `rul_intervals.json`; CQR validation coverage, mean width and interval score equal to the logged `fd001-intervals` run (`check_interval_reproduction`).
3. Anomaly: load SKAB **train** and **validation** files only; fit the std floor on training files; refit the forest with `iforest.json` settings; the std floor equals the config's; the threshold re-selected on validation equals the config's (`rel_tol 1e-9`).
4. Pickle each model, hash each file, write the manifest, log one MLflow run per model family (`fd001-build-models`, `skab-build-models`, split `validation`, with `tracked_run`, so params carry config hashes, data version and git commit).

If a check fails the script prints the problems and exits non-zero. Printed numbers are unreproduced until Ganesh reruns the script.

Machine note: a refit depends on the sklearn version and, for HistGradientBoosting, on thread count not at all (deterministic), but the check in step 2 is the real proof, not this note.

## TAT-67: FastAPI service

### Files

- `pyproject.toml`, `uv.lock`: dependencies; `[tool.pytest.ini_options] pythonpath = ["services/api"]` so tests import `telltale_api` (settings only; no new tool).
- `.gitignore`: add `models/`.
- `src/telltale/config.py`: add `MODELS_DIR` (env `TELLTALE_MODELS_DIR`).
- `src/telltale/serving/__init__.py`
- `src/telltale/serving/manifest.py`: `write_manifest`, `read_manifest`, `verify_manifest(models_dir, configs_dir, splits_dir)` returning a list of problems (missing file, hash mismatch, sklearn version mismatch, config hash mismatch). Pure and testable.
- `src/telltale/serving/build.py`: the build sequence above; takes paths, so tests can run it on synthetic data.
- `src/telltale/serving/rul.py`: `RulService` (loaded models; `predict(history: pd.DataFrame) -> RulResult`), same features and clipping as offline.
- `src/telltale/serving/anomaly.py`: `AnomalyService` (`score(frame) -> AnomalyResult`: scores, alarms, not-scored count).
- `scripts/build_models.py`: argument parsing and a call to `build`.
- `services/api/telltale_api/__init__.py`, `settings.py` (paths and limits from environment, one place), `schemas.py` (Pydantic request/response models), `main.py` (`create_app(settings)` and the module-level `app`; lifespan loads and verifies; endpoints).
- Tests: `tests/test_manifest.py`, `tests/test_serving_rul.py`, `tests/test_serving_anomaly.py`, `tests/test_api.py`, `tests/test_build_models.py` (synthetic data end to end).

### Endpoints

`GET /health` returns `{status: "ok", models: {rul: {version, artifact_sha256: {...}}, anomaly: {...}}, configs_sha256: {...}, sklearn_version}`. It only exists once startup verification has passed (the app does not start otherwise).

`POST /rul/predict`

Request: `{"cycles": [{"cycle": 1, "setting_1": ..., "setting_2": ..., "setting_3": ..., "sensor_1": ..., ... "sensor_21": ...}, ...]}`. Validation (422 on failure, with the field and row in the message):
- at least 1 cycle, at most `max_cycles` (default 1000; the longest FD001 engine has fewer than 400 cycles in training; the cap is only there to bound request size);
- every one of the 24 columns present, no extras;
- every value a finite number (JSON has no NaN; also reject strings and booleans);
- `cycle` whole numbers, **strictly consecutive and starting at 1**, so `cycles_observed` equals the number of rows and the window logic of the offline pipeline holds (it requires consecutive cycles). Open question 2.

Response: `{point, interval: {lower, upper, level: 0.9}, lower_bound, method: "cqr", cycles_observed, model_version, config_version, notes: [...]}`.
- `point` is the unclipped model prediction, as in the Stage 2 scoring (so it can be below 0); the interval is sorted, corrected and clipped at 0 exactly as `conformal.py` does.
- `lower_bound` is the same number as `interval.lower`, named for the quantity the lower-bound rule acts on. The rule has not been adopted; the field says so in its description.
- `notes`: `"short history"` when `cycles_observed` is 60 or fewer (the edge of the lowest observed-cycles band in the Stage 2 and 3 reports), because interval coverage on the shortest histories was weaker on validation. No number goes in the note.
- The engine is predicted at its last submitted cycle, from the rows up to it.

`POST /anomaly/score`

Request: `{"rows": [{"datetime": "...", "accelerometer1_rms": ..., ... 8 sensors}, ...]}`. Validation (422): at least 101 rows (see open question 3), at most `max_rows` (default 50,000); all 8 sensors present, no extras; finite values; `datetime` ISO 8601 and strictly increasing.

Processing: standardize with the file's own first 100 rows and the stored std floor (`standardize_file`, protocol C), window features at the stored `k`, score = `-score_samples`, alarm = `score >= threshold`.

Response: `{n_rows, rows_not_scored: 100, threshold, scores: [{datetime, score, alarm}, ...] for scored rows only, n_alarms, model_version, config_version}`.

### Startup refusal

The lifespan handler runs `verify_manifest`; any problem raises `StartupError` listing every problem, so uvicorn exits before accepting requests. Tests cover: a changed config byte, a changed artifact byte, a missing artifact, a missing manifest, a different sklearn version in the manifest.

### Tests (TAT-67)

All on **small synthetic artifacts** built in `tmp_path` by the same `build` code (a synthetic 12-engine frame with the C-MAPSS columns; a synthetic SKAB-like set of files), with small configs written alongside. No real data, so they run in CI.

- 422s: empty cycles, missing column, extra column, NaN or `inf` (sent as a Python float through `json=` raises client-side, so these are sent as raw text too), a string value, non-consecutive cycles, cycles not starting at 1, over `max_cycles`; anomaly: 100 rows, unsorted datetimes, missing sensor, bad datetime.
- **Equality with the offline pipeline:** on a synthetic engine, the API prediction at the last cycle equals `fe.predict_models`-style batch scoring on a frame holding many engines, for the point, both quantiles and the interval, `==` to float equality or `rel 1e-12` where a different array shape may change summation. Also at several truncation points (the history cut at cycle c gives the prediction at c). For anomaly: API scores equal `iforest_scores` on the same file prepared by `prepare_files`.
- **Look-ahead check:** changing a cycle after c does not change the prediction at c (history is truncated; this also guards the window code).
- Startup refusal on each mismatch listed above.
- `/health` returns the manifest hashes.
- Build refuses (writes nothing to `models/`) when a reproduction check fails, using a tampered synthetic config.
- Raw-data tests, if any, skip with a reason when data is absent, as in CI.

### Learning loop (TAT-67, core)

1. Concept brief before the code, two short ones: (a) why an artifact needs a hash and what the startup check protects against; (b) why a one-engine history must give the same answer as the batch offline pipeline, and what "backwards-only windows" means for a service.
2. Before the first `build_models.py` run on real data: Ganesh predicts whether all checks pass, which one is most likely to fail, and what `/health` will show for `model_version` when a config file gains a trailing newline.
3. After it runs: walkthrough of `build.py`, `rul.py`, and the endpoint; his questions.
4. Change and predict: send the same engine with 30 cycles instead of 150: what happens to the interval width and the `notes`? (Validation or synthetic engine only, never a test engine.)
5. Explain-back questions, drafted at the end of the sub-ticket, answered by Ganesh into `docs/decisions.md`.

Boilerplate with a one-line summary only: `pyproject.toml` and lock changes, `.gitignore`, `settings.py`, `scripts/build_models.py`.

## TAT-68: PostgreSQL schema and persistence

### Files

- `services/api/telltale_api/db.py`: engine and session factory from `TELLTALE_DATABASE_URL`; `create_all` call.
- `services/api/telltale_api/tables.py`: SQLAlchemy 2 models (declarative, typed `Mapped`).
- `services/api/telltale_api/repository.py`: small functions that write and read rows; endpoints do not touch SQL.
- `services/api/telltale_api/main.py`, `schemas.py`: write results; add the two GET endpoints and their response models.
- `src/telltale/serving/events.py`: `alarm_segments(times, alarms, scores)` returning maximal runs of consecutive alarm rows (reusing the idea of `eval.metrics.segments`), pure and testable.
- `.env.example` (committed, placeholder values only); `.gitignore` already ignores `.env`.
- `docs/decisions.md`: row "tables created with `create_all`, no migrations yet" (Ganesh approves wording).
- Tests: `tests/test_tables.py`, `tests/test_events.py`, `tests/test_api_persistence.py`, `tests/test_api_postgres.py`.

### Schema

- **model_versions**: `id` (int pk), `kind` (`rul` / `anomaly`), `version` (the 16-hex `model_version`), `artifact_sha256` (JSON), `config_sha256` (JSON), `sklearn_version`, `git_commit`, `created_at`. Unique on (`kind`, `version`). One row is inserted at startup if absent.
- **rul_predictions**: `id` (UUID pk), `created_at` (UTC, timezone-aware), `model_version_id` (FK), `cycles_observed`, `last_cycle`, `input_sha256` (hash of the canonical request, not the raw history), `point`, `interval_lower`, `interval_upper`, `level`, `method`, `notes` (JSON list). The request summary is the count, last cycle and hash; the full history is not stored (open question 4).
- **anomaly_runs**: `id` (UUID pk), `created_at`, `model_version_id` (FK), `input_sha256`, `n_rows`, `rows_not_scored`, `n_scored`, `n_alarm_rows`, `n_events`, `threshold`, `first_time`, `last_time`.
- **anomaly_events**: `id` (int pk), `run_id` (FK, indexed), `position` (0-based order in the run), `start_time`, `end_time`, `start_row`, `end_row` (inclusive row indices in the request), `n_rows`, `max_score`. One event is a maximal run of consecutive alarm rows among the scored rows.

Per-row scores are not stored (open question 4).

### Behaviour

- URL only from `TELLTALE_DATABASE_URL` (PostgreSQL form `postgresql+psycopg://user:password@host:port/db`). No default, no credentials in code, tests, docs or config files. The app refuses to start if it is unset (open question 5); to run without PostgreSQL locally use a SQLite URL.
- `create_all` at startup after verification; tables are created if missing and never altered (consequence: a schema change needs a manual drop in development until migrations exist; logged in decisions).
- `POST /rul/predict` and `POST /anomaly/score` add `id` to their responses. Each request is one transaction: if the write fails the endpoint returns 503 and no result, so nothing is ever returned that is not stored (open question 6).
- `GET /predictions/{id}`: the stored row with the model version and hashes; 404 for an unknown id, 422 for a malformed one.
- `GET /anomaly/runs/{id}`: the run and its events ordered by `position`.
- Sync endpoints (`def`) with a session per request via a dependency; FastAPI runs them in its thread pool, which suits the CPU-bound scoring.

### Tests (TAT-68)

- Most on **SQLite in memory** (`StaticPool`, so every session sees one database): tables created; a prediction round-trips through POST then GET with equal values; two identical requests give two rows with the same `input_sha256`; anomaly run with a synthetic file that has two alarm bursts gives two events with the right start, end and counts; no alarms gives a run with zero events; unknown id 404; bad id 422; write failure (a session factory that raises on commit) gives 503 and writes nothing; the model_versions row is inserted once across two app starts.
- `test_events.py`: segments at the start, at the end, single-row, adjacent bursts, none, all.
- **One PostgreSQL integration test**, `tests/test_api_postgres.py`: runs only if `TELLTALE_TEST_DATABASE_URL` is set (`pytest.mark.skipif`, reason printed by `-rs`); it skips in CI because the variable is not set there. It creates its tables in a schema named per run (`search_path`) and drops it afterwards, so it never touches data in the development database. It repeats the POST then GET round trip for both endpoints, checks the UUID and timezone-aware timestamp round trip, and checks the unique constraint on `model_versions`.

### Local PostgreSQL (development)

Docker Desktop is running. The password is not written anywhere in the repo: choose one and put it in an environment variable. In PowerShell:

```powershell
$env:POSTGRES_PASSWORD = "<choose a password>"
docker run --name telltale-pg -d `
  -e POSTGRES_USER=telltale -e POSTGRES_PASSWORD=$env:POSTGRES_PASSWORD -e POSTGRES_DB=telltale `
  -p 127.0.0.1:5432:5432 -v telltale-pgdata:/var/lib/postgresql/data postgres:17

$env:TELLTALE_DATABASE_URL = "postgresql+psycopg://telltale:$($env:POSTGRES_PASSWORD)@127.0.0.1:5432/telltale"
# for the integration test, a separate database so it never touches development data:
docker exec telltale-pg createdb -U telltale telltale_test
$env:TELLTALE_TEST_DATABASE_URL = "postgresql+psycopg://telltale:$($env:POSTGRES_PASSWORD)@127.0.0.1:5432/telltale_test"
```

Later: `docker stop telltale-pg` / `docker start telltale-pg`; `docker rm -f telltale-pg` and `docker volume rm telltale-pgdata` to wipe it. The port is bound to 127.0.0.1 only. Docker Compose replaces this in Stage 4.

### Learning loop (TAT-68, core)

1. Concept brief: what the four tables hold and why the full history and per-row scores are not stored; what an "alarm segment" is and how it differs from alarmed rows; what `create_all` does and does not do.
2. Before running: Ganesh predicts, for a 400-row file with two bursts of alarms, how many `anomaly_events` and what `n_alarm_rows` relative to the sum of event `n_rows`; and how many `rul_predictions` rows exist after the same request is sent twice.
3. After it runs: walkthrough of `tables.py`, `repository.py`, `events.py`; questions.
4. Change and predict: raise the threshold above every score of the file: how many events and what do `/anomaly/runs/{id}` and `n_alarm_rows` return?
5. Two or three explain-back questions into `docs/decisions.md`.

Boilerplate with a one-line summary only: `db.py`, `.env.example`, the test fixtures.

## Out of scope

Explanations, what-if, a dashboard, Docker Compose, authentication, rate limiting, background jobs, batch endpoints, migrations, storing training data or datasets in the database (the PRD lists "datasets" among Stage 3 tables; this ticket stores only what the endpoints produce, and I recommend we record that in decisions).

## Checks at the end of each sub-ticket

`uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest -rs`; the sub-ticket's files listed; a suggested commit message; then I stop and wait for "next". I never run `git add`, `commit` or `push`. No metric is written into README or docs; numbers I print are marked unreproduced.

## Open questions (my recommendation first)

1. **`psycopg` needs a bundled libpq on Windows and in CI.** Recommend `psycopg[binary]` (same package, prebuilt libpq; the integration test is skipped in CI but the import must not fail). Plain `psycopg` would need PostgreSQL client libraries installed. OK to add the `binary` extra?
2. **Cycles must be consecutive and start at 1.** Recommended: the offline pipeline requires consecutive cycles, and `cycles_observed` is then the row count as in the evaluation. Alternative: allow any start and set `cycles_observed` to the row count. OK with start at 1?
3. **Anomaly minimum is 101 rows, not 100.** `standardize_file` refuses a file of 100 or fewer rows because nothing would be scored, so exactly 100 rows would only return an error. Your brief says "at least the 100-row window"; I read it as "more than". OK?
4. **Stored detail.** Recommended: request summary and hash only for RUL; run summary plus alarm segments for anomaly; no per-row scores and no raw histories (size, and they are the user's input). Alternative: store the full request JSON. OK?
5. **Database URL required at startup after TAT-68.** Recommended: refuse to start without it, so the service can never silently run without persistence. Developers without PostgreSQL set a SQLite URL. Alternative: persistence off when unset. OK?
6. **A failed database write returns 503 and no prediction.** Recommended for consistency (every response has a stored id). Alternative: return the prediction with `id: null` and log the failure. OK?
7. **MLflow runs from the build script.** Recommended: one run per model family under split `validation` (CLAUDE.md asks for MLflow on every run), which also records the config hashes and git commit. These are provenance runs and carry no new metrics except the reproduced ones. OK?
8. **Decisions.md rows to add** (you approve wording): `create_all`, no migrations; artifacts loaded only after hash check; datasets table not part of Stage 3 persistence. Fine to draft them at the end of TAT-68?

## Changes to this plan during TAT-67

- The response has `model_version` only; the separate `config_version` is dropped, because the model version already hashes the configs (full hashes are in `/health`).
- The real-data checks (`build_rul`, `build_anomaly`) are not unit-tested end to end: they need the raw data, the frozen splits and the local MLflow store. The tests cover the pure parts (manifest, `write_models` including a failed write, the iforest config check) and everything the service does on synthetic artifacts. The end-to-end check is you running `scripts/build_models.py`.
- A validation-error handler returns `loc`, `msg` and `type` only. FastAPI's default echoes the rejected value, and a NaN or infinity cannot be written back as JSON, so the default turned that 422 into a 500 (found by a test).
- The build also checks that the served point predictions equal the Stage 2 refit's at the validation cuts, and that the anomaly service's scores on the validation recordings equal the offline scores.

## Changes to this plan during TAT-68

- Times that come from a recording (run first and last time, event start and end) are stored without a time zone; a recording sent with a zone is converted to UTC first. Only the service's own `created_at` is timezone-aware UTC.
- `Settings` reads `TELLTALE_DATABASE_URL` when it is made; the app raises `StartupError` after the manifest check if it is unset.
- The PostgreSQL test uses a schema of its own (`search_path`), so it runs in `TELLTALE_TEST_DATABASE_URL` without touching development tables; it adds a restart-idempotence test.
- The three `decisions.md` rows are drafted (dated 2026-12-23) for your wording.
