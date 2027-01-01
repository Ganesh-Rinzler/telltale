# CLAUDE.md — Telltale

Instructions for Claude Code working in this repo. Read `docs/PRD.md` for the full plan; this file holds the rules.

## Project

Telltale: anomaly detection (SKAB), remaining-useful-life prediction (NASA C-MAPSS), calibrated uncertainty, explanations and what-if, as one system. Portfolio project; the real product is honest evaluation.

**Current stage: Stage 4 — explanations.** Do not start work from a later stage. A stage begins only after Ganesh confirms the previous stage met its exit criterion (see PRD section 5).

Stage 3 is released (tag `stage-3`; exit criterion passed under the rule fixed on 21 Dec 2026). Stage 2 closed with exit criterion not met and proceeded under a recorded waiver (see docs/decisions.md).

## Roles

- Claude writes the code, including core logic.
- Ganesh owns ground truth: split manifests in `data/splits/`, labels, rubrics. He verifies every result and reproduces every reported number.

## Plans

Before writing code for a parent ticket, write the plan to `docs/plans/dd-mm-yyyy_plan_<two-or-three-word-description>.md` (words joined by hyphens, e.g. `02-12-2026_plan_data-download-loaders.md`). Cover: goal, files per sub-ticket, approach, tests, open questions. Wait for Ganesh's OK before coding. If the plan changes, update the file and say what changed. The plan is committed under the parent ticket ID.

## Learning loop (for every new piece of non-boilerplate code)

1. Before writing it: a short concept brief (what and why, in plain terms).
2. Before running it: ask Ganesh to predict the result. Wait for the prediction.
3. After it runs: walk through the code; answer his questions.
4. Suggest one parameter or input to change and ask him to predict the effect.
5. Pose two or three explain-back questions; he records answers in `docs/decisions.md`.

Boilerplate (configs, Dockerfiles, CI, test scaffolding) skips steps 1–2 and 4–5 but still gets a one-line summary.

## Evaluation integrity (non-negotiable)

- Never modify files in `data/splits/`. Propose changes; Ganesh makes them.
- Never use test data for tuning, threshold selection, feature selection, early stopping, the RUL cap or conformal calibration. Do not open or summarize test-set contents to inform modelling choices.
- Roles of the data. Training files: fitting (scalers, models). Validation files: selection (thresholds, hyperparameters, RUL cap). Test files: final scoring only. FD001 calibration engines: conformal calibration only.
- Exception (SKAB, protocol C): each file is standardized with statistics from its own first 100 rows; those rows are never scored. No other statistic may come from a validation or test file. Choosing thresholds on validation files, as the PRD states, is selection and stays allowed.
- Rolling and window values computed from a file's current and earlier rows only (never later rows) are model inputs, not fitted statistics. Window lengths and other settings are chosen on validation files. Anything learned once and reused (scalers, model parameters, thresholds) comes from training files, or for thresholds and settings, validation files, never test files.
- Split SKAB by file and C-MAPSS by engine unit; never by row or cycle.
- Every model is compared against its baseline on the same frozen split.
- Report plain F1 before point-adjusted F1; report interval width with coverage; keep synthetic results separate from real ones.
- Never write a metric into README.md or docs. Results go there only after Ganesh reproduces them. When you show a number, say it is unreproduced.
- Fix random seeds; log parameters, metrics, data version and git commit to MLflow for every run.

## Scope

- Ask before adding any dependency, framework or service not listed in the PRD stack.
- No queues, microservices or extra frameworks unless the PRD stage calls for them.
- Gradient boosting before any PyTorch sequence model; C-MAPSS FD001 before FD002–FD004.
- Licensing: this repo is MIT. Never copy code from the SKAB repository (GPL v3.0) or other copyleft sources; write our own implementations. Never commit dataset files; they stay under their own terms.
- LLM calls (stage 4 onward): provider-agnostic interface, cache every response, record model ID and date. Never use the Anthropic API; `ANTHROPIC_API_KEY` must not be set. Send only public data.

## Repo layout

```
src/telltale/   data/ (loaders, splits) · eval/ (metrics, harness) · anomaly/ · rul/ · serving/ (model build, manifest, services, explanation services) · explain/ (SHAP, deviation view, faithfulness) · narrative/ (LLM interface and cache, evidence, checker)
services/api/   FastAPI app and persistence (telltale_api); Alembic migrations in migrations/; Dockerfile
tests/          pytest; includes split-overlap and manifest-hash tests
scripts/        dataset download scripts; thin wrappers that run selection and evaluation
configs/        small JSON settings chosen on validation (e.g. zscore.json); settings only, no metrics
reports/        one-time test reports and validation reports; never edited after the run
models/         gitignored; built by scripts/build_models.py for the API
llm_cache/      eval/ committed (cached LLM responses of the evaluation); runtime/ gitignored
notebooks/      stage 0 exploration only; commit with outputs cleared; no logic that tests depend on
data/raw/       gitignored
data/splits/    committed, frozen (Ganesh only)
data/labels/    committed, hand labels (Ganesh only)
docker-compose.yml  API + PostgreSQL (docker compose up); .env.example, .dockerignore at the root
docs/           PRD.md, decisions.md, plans/ (one approved plan per parent ticket)
```

Folders for later stages (`frontend/`, `infra/`) are created only in the stage that needs them.

## Commands

```
uv sync                     # install
uv run pytest               # tests
uv run ruff check .         # lint
uv run ruff format .        # format
uv add <pkg>                # add a dependency (ask first)
```

## Code style

- Python 3.12, type hints on public functions, short docstrings.
- Small, testable functions in `src/`; scripts are thin wrappers.
- Paths from a single config module, not hard-coded.
- Tests for metrics and splitting logic before they are used for results.

## Git

- **Tickets:** `TAT-NN`, one shared counter, increasing, never reused. GitHub Issues titled `TAT-NN: <title>`, in a milestone per stage (Setup, Stage 0, Stage 1, …).
    - A **parent ticket** = one branch = one PR.
    - Its **sub-tickets** (GitHub sub-issues) take the next numbers and are the units of work on that branch. The next parent takes the next free number after them (e.g. parent TAT-01, sub-tickets TAT-02…05, next parent TAT-06).
    - Ganesh creates tickets and assigns IDs. Ask for them before starting; never invent one. Work outside the planned sub-tickets needs a new ID from Ganesh.
- **Branches:** `main` (stage-complete, reviewed only) ← `dev` (integration) ← parent-ticket branches named `TAT-NN-short-kebab-title`, always created from `dev`.
- **Ganesh makes every commit.** Never run `git add`, `git commit`, `git push`, `git merge` or switch branches. Work one sub-ticket at a time; when it is done, stop, list the files changed, suggest a commit message, and wait for Ganesh to say "next".
- **Commit messages:** `TAT-NN: <Short title>: <brief description>`, where TAT-NN is the **sub-ticket** being worked on. Subject ≤ 72 characters, imperative mood ("add", not "added"). Optional body after a blank line explains why. A sub-ticket may have several commits. Example: `TAT-03: Decision log: add decisions table and explain-back section`.
- **PRs:** into `dev`, titled with the **parent** ticket (`TAT-01: Docs and architecture setup`), description lists `Closes #…` for the parent and each sub-ticket. Merged with a **merge commit** (not squash), so sub-ticket commits stay in history. Never commit or push to `main`. Merge a PR only after its CI run has passed. If CI did not run, re-run it before merging.
- **Changes to a stage's plan:** Tickets added to a stage after its plan was set get a decisions.md row (why) and a line in that stage's "Changes during this stage" list in the PRD.
- **Releases:** `dev` → `main` once per stage after review, as a merge commit `Release stage N: <name>`, tagged `stage-N`. Ganesh does this.
- Never commit raw data, `mlruns/`, `.venv/` or secrets.