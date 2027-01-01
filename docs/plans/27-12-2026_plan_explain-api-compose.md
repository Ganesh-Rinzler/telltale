# Plan: explain API and Docker Compose (TAT-78)

Parent: TAT-78 Explain API and Compose (#108), branch `TAT-78-explain-api-compose` (created from `dev` by Ganesh). Sub-tickets in order: TAT-79 Alembic migrations (#109), TAT-80 explain endpoints (#110), TAT-81 Docker Compose (#111), TAT-82 PostgreSQL tests in CI (#112). Commit of this plan, under the parent: `TAT-78: Plan: add explain API and Compose plan`.

**Approved by Ganesh on 2026-12-27 with the answers below; they are frozen. The sections below have been updated where the answers change them, and "Changes to this plan" lists what moved.**

Frozen answers to the open questions:
- Q1: explanations are computed on request, no table. A decisions row and a PRD Stage 4 "Changes during this stage" line record the departure from PRD line 272.
- Q3: `row_indexes` is required, 1 to 20 distinct integers; each must be a scored row (not among the first `window_rows` = 100 unscored rows, and inside the recording); otherwise 422.
- Q4: `deviation_ranges.json` from training files only, hashed in the manifest and verified at startup; `build_models.py` checks it against an offline recomputation. Ganesh reruns `build_models.py` after TAT-80. The decisions row says the anomaly model version changes because the artifact set changed, not the model.
- Q5: migrations run in the API process at startup. Limitation recorded: several API replicas would need a separate migration step.
- Image size: report the API image size after TAT-81; if `mlflow` makes it large, propose options instead of changing dependencies.
- Alembic: dry-run the resolve first; stop if any existing package changes version.
- All other open questions take the defaults stated in the plan.

No code is written until the plan is approved (done for this version). No FD001 or SKAB test data is read anywhere in this parent: no code path, script or test touches `final_test`, `load_cmapss(..., "test", ...)` or the SKAB test files (the existing source scan in `tests/test_final_test.py` covers every new file). The running service reads no dataset at all: the container has the code, `configs/`, `data/splits/` (hashed at startup) and the read-only `models/` folder, and no `data/raw/`. Not touched: `data/splits/`, one-time reports, `scripts/final_eval_*.py`, any model or threshold.

## Goal

Serve the Stage 4 explanations through the API for predictions and runs that are already recorded, put the database schema under Alembic migrations, run API and PostgreSQL together with one `docker compose up`, and run the PostgreSQL tests in CI instead of skipping them.

## Frozen decisions (from Ganesh, 2026-12-27)

1. Alembic is approved. The baseline migration reproduces the current four tables exactly. Startup stops using `create_all`.
2. Explain by id: the caller resends the history; the API checks its SHA-256 against the stored record and refuses with a clear 4xx on mismatch. No histories or features are stored.
3. SHAP mode is `tree_path_dependent` for both models (TAT-74). Responses say that faithfulness was shown at column level on validation and is weaker at sensor level, naming `reports/stage4_validation_faithfulness.md`, and copy no numbers from it.
4. Compose: API + `postgres:17`, `models/` mounted read-only (built on the host with `build_models.py`), password from a gitignored `.env`, migrations on start, health checks, small memory use (Docker is capped at 6 GB).
5. No new dependency other than `alembic` without asking.

## Findings that shape the plan

- **`alembic` is already in the environment** (1.20.1, with `mako`), pulled in by `mlflow`. `uv add alembic` therefore declares it and should change no existing version. As in TAT-74, I dry-run the resolve first and stop if any existing package would change version.
- **The deviation view needs training-file ranges at serving time**, but the container has no raw data. So the ranges must be built by `build_models.py` and stored with the models (see "Deviation ranges" below). This changes the anomaly family's file list, so the anomaly model version changes and Ganesh reruns `build_models.py` once.
- **The API cannot reach the features of a stored prediction**: only the hash, count and outputs are stored. That is what frozen decision 2 solves (resend, check the hash, recompute). Same model version and same history give the same features and the same SHAP values, so the explanation is the explanation of the stored prediction.
- **PRD line 272 lists "explanations" among the things the database stores.** My recommendation below is to compute them on request, which departs from that line; if Ganesh agrees it needs a decisions.md row and a line in the PRD Stage 4 "Changes during this stage" list (written in TAT-82).

## Data roles

| Data | Use here |
| --- | --- |
| FD001 training files (fit and validation engines), SKAB training and validation files | read only by `scripts/build_models.py` (existing), plus the new deviation ranges from the 21 SKAB training files |
| FD001 and SKAB test files | not read, anywhere |
| `data/raw/` in the container | absent |
| Histories sent to the explain endpoints | used for one computation, never stored or logged |

## Decision 1: are explanations persisted?

**Decided (Q1): computed on request, not persisted. No new table, so the only migration in this parent is the baseline.**

- An explanation is a pure function of (model version, history). Frozen decision 2 already makes the caller supply the history and proves it is the recorded one, so a stored copy would add nothing a recomputation does not give, and the test "two calls return identical bodies" shows it.
- A stored explanation would need the history at write time anyway, would add a table (64 or 40 contributions as JSON per row) and a second place that can disagree with the model, and would keep derived values that reveal the inputs.
- Traceability is kept: the response carries the prediction or run id, the model version and the stored interval or threshold, and the explain call writes nothing and so cannot fail the "every result is recorded" rule.
- Departure from PRD line 272, recorded in TAT-82 (PRD Stage 4 "Changes during this stage") and in a decisions row written in TAT-80.
- Cost of being wrong: if the narrative parent later wants cached evidence, it adds a table through migration 0002, which is exactly what Alembic is for. LLM responses have their own cache by design.

(Alternative not taken: a table `explanations` (id, `prediction_id` or `run_id`, `model_version_id`, `shap_mode`, `base_value`, `contributions` JSON, `created_at`) as migration 0002, written in the same request as the computation.)

## Response schemas (TAT-80)

Both endpoints are `POST` because the body carries the history, and neither writes to the database.

**`POST /predictions/{id}/explain`**, request: the `RulRequest` fields (`cycles`) plus `top_n` (integer, default 10, 1 to 64). Extra fields are rejected, as everywhere. The input hash is taken over `RulRequest(cycles=...)` only, the same function that wrote the stored hash, so `top_n` cannot change it.

| Field | Meaning |
| --- | --- |
| `prediction_id`, `model_version` | the stored record explained and the version that made it |
| `method`, `units` | "TreeSHAP, tree_path_dependent"; "cycles, capped-target scale; point model only" |
| `point` | recomputed point prediction (equals the stored one; checked) |
| `base_value` | the explainer's expected value |
| `features` | the `top_n` window features by absolute contribution: `name`, `sensor`, `statistic`, `value` (standardized window feature), `contribution` |
| `other_contribution`, `n_other` | the sum and count of the remaining features, so `base_value + sum(features) + other_contribution = point` (to 1e-6, tested) |
| `sensors` | all 16 sensors, each statistic added, sorted by absolute contribution |
| `interval` | the stored interval, shown for context and **not explained** |
| `notes` | see below |

**`POST /anomaly/runs/{id}/explain`**, request: the `AnomalyRequest` fields (`rows`), `row_indexes` (1 to 20 distinct integers; 0-based positions in the sent rows; each must be a scored row, i.e. at or after `rows_not_scored`) and `top_n` (default 5, 1 to 40). Hash over `AnomalyRequest(rows=...)` only.

| Field | Meaning |
| --- | --- |
| `run_id`, `model_version`, `threshold`, `base_score`, `method`, `units` | as above; units "score units, a proportional rescaling of path-length SHAP values, not exact SHAP on the score; positive = more anomalous" |
| `rows[]` | one entry per requested row (in the order asked): `row_index`, `datetime`, `score`, `alarm`, `rescale_flag`, `features` (top_n by absolute value: `name`, `sensor`, `group`, `value`, `contribution`, `path_length_contribution`), `other_contribution`, `sensors` (all 8: `contribution`, `importance`), `deviation` (`outside`: sensors beyond their normal range with the signed deviation in range widths, `n_inside`) |
| `deviation_convention` | "normal range = 0.5th to 99.5th percentile of the normal training rows, standardized units; deviation in range widths outside it" |
| `notes` | see below |

Identity per row (tested): `base_score + sum(features) + other_contribution = score`, except where `rescale_flag` is true, which is reported and not divided (TAT-76).

**Notes (both endpoints), without numbers.** A fixed text, tested to contain the report file name and no decimal number: "Faithfulness of these rankings was checked on validation data, replacing one model input column at a time; it held at that column level and is weaker when features are grouped by sensor, so read the sensor view with more caution (see reports/stage4_validation_faithfulness.md). It shows that the model's output depends on these inputs, not that they cause the failure or the alarm." The RUL endpoint adds "The interval comes from other models and is not explained" and the existing short-history note when it applies; the anomaly endpoint adds the sign and rescaling note and the deviation convention.

## Error cases (TAT-80)

Order of checks: the body is validated first (422, as everywhere), then the record is looked up, then the model version, then the hash, and only then is anything computed.

| Case | Status | Detail |
| --- | --- | --- |
| Id not a UUID, unknown field, `top_n` or `row_indexes` out of range, too many cycles or rows, a row index that is not a scored row, duplicate indexes | 422 | where and why, no echoed values (existing handler) |
| Unknown id | 404 | "no such prediction" / "no such run" (as the GETs) |
| The record was made by another model version than the one served now | 409 | "this prediction was made by model version X; this service serves Y, so it cannot be explained here" |
| The history sent is not the recorded one | 409 | "the history sent is not the one recorded for this prediction (recorded hash a1b2c3d4e5f6…, sent hash …)", first 12 hex characters of each |
| The recomputed point (RUL) or alarm count (anomaly) differs from the stored value although version and hash match | 500 `{"detail": "internal error"}` | logged with the traceback; this would be a bug or a changed environment, not the caller's fault |
| Database read fails | 500 | as the existing GET endpoints |

409 rather than 422 for the two record conflicts: the request is well formed, it conflicts with the stored state. Why version before hash: if the version differs, no history can make the explanation right.

## How the endpoints reuse the explainers

The logic lives in `src/telltale/serving/explain.py` (library, tested without the API); `main.py` only checks the record, calls it and maps to schemas.

- `RulService` gets a `features(history)` method, holding the standardization guard and window-feature code that `predict` runs today; `predict` calls it, so the two cannot drift (a test compares `predict` before and after the refactor on the same history). `RulExplainService(rul_service, RulExplainer(bundle.point))` explains `features(history)`.
- `AnomalyService` gets a `prepare(recording)` method returning the standardized frame and the scored mask (today inside `score`), and `features(...)` using `window_features`; `score` calls them. `AnomalyExplainService` uses `AnomalyExplainer(fitted)` on the chosen rows and `deviation()` with the stored ranges. A test checks that the score it reports for a row equals the one `score` returns.
- Both explainers are built once in the lifespan, after the manifest check (construction is fast; they hold only the trees and their cover counts).
- The explain functions return plain dataclasses; contributions come straight from `explain()` (which already raises if additivity fails).

## Deviation ranges (TAT-80)

- `build_anomaly` already has the prepared training files, so it computes `fit_ranges_from_training(train, k, SENSORS)` and `build_models.py` writes it as **`models/deviation_ranges.json`** (plain JSON: per sensor `lo`, `hi`, plus percentiles and row count; no pickle).
- `serving/manifest.py`: add the file to the anomaly family's `artifacts`. The manifest hashes it, so the anomaly **model version changes** and `verify_manifest` refuses an older folder: Ganesh reruns `scripts/build_models.py` after TAT-80. The RUL version is unchanged. Records written under the old anomaly version then answer 409 "wrong model version" on explain, which is the correct behaviour and a natural test.
- Nothing is fitted in the API process. The percentiles stay a fixed convention (0.5 / 99.5), stated in the response.
- **Check in the build (frozen answer Q4):** after writing the file, `build_anomaly` reads it back and compares it with an offline recomputation from the SKAB training files (the same files, standardized again from the raw recordings with the config's std floor, ranges refitted with `fit_ranges`); the build refuses on any difference beyond 1e-12. At startup the existing manifest check hashes the file, so a changed or missing file stops the service. The decisions row states that the anomaly version changes because the artifact set changed, not the model (the forest file is byte-identical to the rebuilt one only if the refit is deterministic; the row says what was observed).

## TAT-79: Alembic migrations  [core: learning loop]

**Files**
- `pyproject.toml`, `uv.lock`: `uv add alembic` (resolve checked first; no existing version may change).
- `services/api/alembic.ini`, `services/api/migrations/env.py`, `services/api/migrations/script.py.mako`, `services/api/migrations/versions/0001_baseline.py`.
- `services/api/telltale_api/migrate.py` (new): the Alembic `Config` built in code with an absolute script location; `upgrade_to_head(engine)`; refusals for a legacy or unknown database.
- `services/api/telltale_api/db.py`: `init_db` no longer calls `create_all`; it calls `upgrade_to_head` and returns the session factory. `tables.py`: docstring now says tables change only through a migration.
- `services/api/telltale_api/main.py`: the lifespan reports a refused database as a `StartupError`.
- `tests/test_migrations.py`; the existing API tests are unchanged and now run on the migrated schema.
- `docs/decisions.md` rows, `README.md` (migrations section; the "no database migrations" limitation is removed), `CLAUDE.md` layout line (`services/api/` gains `migrations/`).

**Approach**
- The baseline is written by hand from `tables.py`, using plain SQLAlchemy types (`sa.Uuid`, `sa.JSON`, `sa.DateTime(timezone=True)`) and not the app's `UtcDateTime`, because a migration must not change when app code does. It creates the four tables with the same columns, nullability, primary keys, foreign keys, the unique constraint on `(kind, version)` and the index on `anomaly_events.run_id`, with no server defaults (the defaults are Python-side today). `downgrade` drops them in reverse order. `env.py` sets `target_metadata = Base.metadata`, `compare_type=True` and `render_as_batch=True` (needed for later `ALTER` on SQLite, harmless on PostgreSQL), reads `TELLTALE_DATABASE_URL`, and uses a connection passed in by the app when there is one (so in-memory SQLite works).
- **Startup (proposed):** the app runs `upgrade head` itself through `migrate.upgrade_to_head`, so Compose needs no separate step and every API test exercises the real migration. The CLI `uv run alembic -c services/api/alembic.ini upgrade head` stays available. Several API replicas would each run the upgrade at start; that needs a separate migration step first (recorded as a limitation in the README).
- **Existing databases made by `create_all`** (tables present, no `alembic_version`): the app refuses to start with the message to run `alembic stamp 0001` once (or drop the development tables). It never stamps on its own. A database at a revision this code does not know is refused too.

**"Exactly" is tested, not eyeballed.** `schema_signature(engine)` (tests helper) reflects tables, columns (name, compiled type, nullable), primary keys, foreign keys, unique constraints and indexes. The test builds one database with `Base.metadata.create_all` and one with `upgrade head` and asserts equal signatures; it also asserts Alembic's `compare_metadata` against `Base.metadata` is empty (so a future change to `tables.py` without a migration fails). Both run on SQLite always and on PostgreSQL when `TELLTALE_TEST_DATABASE_URL` is set (in CI after TAT-82; locally against a throwaway container).

**Tests**
- Upgrade on an empty database gives the four tables, `alembic_version` at `0001`, a single head; downgrade removes the four tables; upgrade twice is a no-op.
- Signature equality and empty `compare_metadata` (above).
- Legacy database refused with the stamp instruction; after `alembic stamp 0001` the app starts and keeps its rows; unknown revision refused.
- `Base.metadata.create_all` is monkeypatched to raise and the app still starts and serves (no `create_all` at startup).
- The 20-odd existing persistence tests (round trips, 503 on a failed write, two starts insert each version once) pass unchanged.

**Learning loop.** Concept brief before coding: what a migration and the `alembic_version` table are, why a baseline, why a legacy database is stamped and not recreated. Prediction before the first run of `test_migrations.py`: whether the two schemas compare equal on the first try, and what the app does on a `create_all` database. Walk-through; change-and-predict on a scratch copy: add a nullable column in a throwaway `0002`, predict what `upgrade`, `downgrade` and `compare_metadata` do on SQLite; explain-back questions into decisions.md.

## TAT-80: explain endpoints  [core: learning loop]

**Files**
- `src/telltale/serving/explain.py` (new): `RulExplainService`, `AnomalyExplainService`, the result dataclasses and the fixed notes.
- `src/telltale/serving/rul.py`, `src/telltale/serving/anomaly.py`: the `features` / `prepare` refactors above (behaviour unchanged).
- `src/telltale/serving/build.py`, `src/telltale/serving/anomaly.py` (save/load of the ranges), `src/telltale/explain/deviation.py` (read/write JSON), `src/telltale/serving/manifest.py` (file list): the deviation-ranges artifact.
- `services/api/telltale_api/schemas.py`: the four new request and response models; `settings.py`: `MAX_EXPLAIN_ROWS = 20`; `repository.py`: lookups that load the record with its model version; `main.py`: the two endpoints and the explainers in `app.state`.
- Tests: `tests/test_serving_explain.py`, `tests/test_api_explain.py`, updates to `tests/test_serving_rul.py`, `tests/test_serving_anomaly.py`, `tests/test_build_models.py`, `tests/test_manifest.py`, `tests/test_deviation.py`.
- `docs/decisions.md` rows (computed on request; 409 for record conflicts; ranges as an artifact and the new anomaly version), README API section.

**Tests** (synthetic world from `tests/conftest.py`; SQLite; no real data)
- RUL round trip: predict, then explain with the same history. `base + sum(features) + other = point`; `point` and `interval` equal the stored ones; `sensors` sum to the same total; `top_n` is honoured; the response has no field that reproduces the history.
- Anomaly round trip: score, then explain chosen rows. Each row's `score` equals the score endpoint's for that row; the identity above holds except on flagged rows; `deviation.outside` lists exactly the sensors the library function does; the burst rows in the synthetic recording have a larger score than the base.
- Errors: unknown id 404; malformed id 422; a changed value or a dropped cycle 409 with the hash prefixes; wrong model version 409 (after the stored version row is changed); `top_n` 0 and 65, 21 row indexes, duplicate indexes, an unscored index, an index past the end, an extra field: 422; too many cycles: 422.
- The explain call writes nothing (row counts and table list unchanged, still the four tables plus `alembic_version`) and is repeatable (two calls, identical bodies).
- The notes contain `stage4_validation_faithfulness.md`, "column", "sensor" and "validation", and no decimal number.
- A recomputed value that differs from the stored one (monkeypatched) gives 500 with the fixed body and no detail.
- Library level: `features` / `prepare` refactors leave `predict` and `score` outputs identical; the build writes `deviation_ranges.json` and the manifest lists it; ranges equal `fit_ranges_from_training` on the training files; an old manifest without the file is refused.
- The source scan finds no path to test data in any new file.

**Learning loop.** Concept brief: explain by id, why the hash check, why POST. Prediction before running the API tests: which status each of the three conflict cases (wrong id, wrong history, wrong version) returns and in which order the checks run. Walk-through; change-and-predict: send the history with one sensor value changed by a tiny amount (one scratch call) and predict status and message; explain-back questions into decisions.md.

## TAT-81: Docker Compose  [boilerplate: one-line summaries, no learning-loop steps 1, 2, 4, 5]

**Files** (all new unless noted)
- `services/api/Dockerfile`, `.dockerignore` (repo root), `docker-compose.yml` (repo root), `.env.example` (extended), `README.md` (Compose quickstart), `CLAUDE.md` (layout: `docker-compose.yml`, `Dockerfile`), `docs/decisions.md` (rows below).

**Image.** Multi-stage, build context is the repo root. Stage 1 uses the `uv` image to run `uv sync --locked --no-dev`; stage 2 is `python:3.12-slim` with the virtualenv, `src/`, `services/api/`, `configs/` and `data/splits/` copied in, running as a non-root user, with `PYTHONDONTWRITEBYTECODE=1`. `configs/` and `data/splits/` are needed because the startup check hashes them against the manifest. `.dockerignore` excludes `.git`, `.venv`, `data/raw`, `mlruns`, `models`, `notebooks`, `reports`, `tests`, `docs`, `.env`. The image holds no data and no models. Image tags (python, uv) are pinned to a version, not `latest`. `uv sync --no-dev` still installs `mlflow` (a runtime dependency today, used by scripts, not imported by the API), so the image is larger than it needs to be; trimming it means regrouping dependencies in `pyproject.toml` and is not done here without Ganesh (open question).

**Compose services**

| | `db` | `api` |
| --- | --- | --- |
| Image | `postgres:17` | built from `services/api/Dockerfile` |
| Config | user and database `telltale`, password `${POSTGRES_PASSWORD:?set it in .env}` | `TELLTALE_DATABASE_URL=postgresql+psycopg://telltale:${POSTGRES_PASSWORD}@db:5432/telltale`, `TELLTALE_MODELS_DIR=/app/models` |
| Storage | named volume `telltale-pgdata` | `./models:/app/models:ro`; root filesystem read-only with a tmpfs `/tmp` |
| Ports | none published | `127.0.0.1:8000:8000` (local only) |
| Health check | `pg_isready -U telltale -d telltale` | Python one-liner fetching `/health` (the slim image has no curl) |
| Memory | `mem_limit: 512m` | `mem_limit: 1g`, one uvicorn worker (each worker would load every model and explainer) |
| Restart | `unless-stopped` | none, so a refusal to start is visible rather than looping |

Total limits 1.5 GB of the 6 GB Docker cap.

**Startup order.** `db` starts and becomes healthy; `api` has `depends_on: db: condition: service_healthy`. In the API lifespan: verify the model folder against the manifest (stops if the mount is missing or does not match), connect and run `upgrade head`, record the model versions, build the explainers, then uvicorn accepts requests and the health check turns green (`start_period` 60 s). Models are built on the host first: `uv run python scripts/build_models.py`.

**Secrets.** `.env` is already gitignored; `.env.example` keeps only a placeholder and a note that the password must be URL-safe because Compose puts it in a URL (for example `openssl rand -hex 16`). The compose file contains no password. The container environment holds the database URL, which is acceptable for a local stack; stated in the README.

**Verification.** I run `docker compose config`, build the image and start the stack locally with the real `models/` (Docker 29 and Compose v5 are installed here), then check `/health`, one prediction, one explain call and a restart that keeps the data, and report; Ganesh repeats the steps. Compose is not run end to end in CI (the models need raw data that CI does not have).

## TAT-82: PostgreSQL tests in CI  [boilerplate]

**Files:** `.github/workflows/ci.yml`; `tests/test_api_postgres.py` (additions); `tests/test_migrations.py` (the PostgreSQL variants from TAT-79 run here); `.env.example` (comment); `README.md` (the "PostgreSQL integration test is skipped in CI" limitation is removed; new limitations below); `docs/PRD.md` (Stage 4 "Changes during this stage" list); `docs/decisions.md`.

- The `check` job gets a `services: postgres:17` container (same major version as Compose) with a health check, and `TELLTALE_TEST_DATABASE_URL` set for the Test step, so the existing PostgreSQL tests, the migration signature tests and the explain round trip run instead of skipping. The password is a literal marked CI-only in the workflow (a throwaway container reachable only from the job); a decisions row says so.
- **A skip must not pass silently in CI:** a test in `test_api_postgres.py` fails when the `CI` environment variable is set and `TELLTALE_TEST_DATABASE_URL` is not, so a broken service container cannot turn the tests back into skips.
- A step `cp .env.example .env && docker compose config --quiet` checks that the Compose file parses and interpolates.
- `tests/test_api_postgres.py` adds: explain round trips on PostgreSQL for both endpoints, and a migration test (upgrade on an empty schema, signature equal to `create_all`'s, downgrade, legacy refusal).
- PRD: under Stage 4, a "Changes during this stage" list recording TAT-78 to TAT-82 as tickets added after the stage plan was set (Alembic, explain endpoints, Compose as already listed, PostgreSQL in CI) and the departure from PRD line 272 if Ganesh agrees explanations are computed, not stored. No metric is written.
- README limitations updated (no number copied): explanations are computed on request and need the history resent; the Compose stack is verified by hand, not in CI; faithfulness holds at column level and is weaker at sensor level; migrations run in the API process on one instance.

## Order of work and commits

One sub-ticket at a time; I stop after each, list the files, suggest a commit message, and wait for "next".
1. TAT-79: dependency, migration, `migrate.py`, tests. For PostgreSQL checks before CI exists I start a throwaway `postgres:17` container on a spare port, run the tests with `TELLTALE_TEST_DATABASE_URL` pointing at it, and remove the container.
2. TAT-80: refactors, ranges artifact, explainers, endpoints, tests. **Ganesh reruns `scripts/build_models.py`** (new anomaly version); numbers I print are unreproduced until he reruns.
3. TAT-81: Dockerfile, `.dockerignore`, compose file, docs; local verification.
4. TAT-82: CI, guard test, PRD and README updates.

## Open questions for Ganesh

1. **Persist explanations?** Proposed: no, compute on request (no table, only the baseline migration). Alternative: table `explanations` as migration 0002. Also: OK to depart from PRD line 272 with a decisions row and a PRD Stage 4 changes line?
2. **Conflict status:** 409 for "wrong model version" and "history does not match" (proposed), or 422? And may the error show the first 12 hex characters of the two hashes?
3. **Which anomaly rows:** `row_indexes` required, up to 20 (proposed), or a default (for example the peak row of each alarm event)?
4. **Deviation ranges as a new artifact** `models/deviation_ranges.json`, which changes the anomaly model version and needs a `build_models.py` rerun (proposed); or leave the deviation view out of the API?
5. **Migrations in the API process at startup** (proposed) or a separate step in Compose; and refuse-and-stamp for old `create_all` databases (proposed)?
6. **Image size:** install the locked dependencies as they are, including `mlflow` (proposed), or regroup `pyproject.toml` so the image skips it (a change to the dependency layout, no new package)?
7. **CI scope:** `docker compose config` only (proposed), or also build the image (slower, a few more minutes per run)?
8. **CI database password** as a literal CI-only value in the workflow (proposed).
9. **Local Docker use:** may I start throwaway containers (a PostgreSQL for tests, the Compose stack for verification) on this machine and remove them afterwards? Proposed: yes.
10. **Container hardening:** non-root user and read-only root filesystem for the API (proposed). Dockerfile at `services/api/Dockerfile` with the repo root as build context (proposed) rather than a root `Dockerfile`. Base images pinned by tag, not digest.

## Changes to this plan

Version 2, 2026-12-27, after Ganesh's approval:
- Open questions closed with the answers listed at the top; the questions section is kept for the record, with Q1, Q3, Q4 and Q5 now decided.
- The ranges artifact gets a build-time check against an offline recomputation (Q4).
- The README limitation about several replicas is explicit (Q5).
- Image size is reported after TAT-81, with options if `mlflow` makes it large.
