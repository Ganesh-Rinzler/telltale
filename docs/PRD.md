# Telltale — Project Requirements Document

Last updated: 2026-12-21 · Owner: Ganesh

This file is the master copy of the PRD. Edit it here, in the repo. (An earlier Claude Doc version exists but is no longer maintained.)

## 1. Problem statement

Telltale turns raw multivariate sensor data into five honest answers: is something wrong, how long until failure, how sure are we, why, and what if. It is the first of three portfolio projects and the ML-engineering one, so its real product is evaluation rigor, not the dashboard.

**Who has the problem.** A reliability or maintenance engineer watching equipment with many sensors. Unplanned failures are expensive, and so is replacing parts that still had life left.

**The questions they need answered:**

1. Is the machine behaving abnormally right now?
2. How many operating cycles does it have left (remaining useful life, RUL)?
3. How confident is that estimate?
4. Which sensors drive the alarm or the estimate?
5. If a reading had stayed in a different range, how would the estimate change?

**Why typical tools fall short.** Threshold dashboards alarm on single sensors and miss changed relationships between them. Many ML demos report one inflated number (often point-adjusted F1), give point estimates with no uncertainty, and wrap results in LLM stories that are not checked against the model. Telltale's answer is to measure every layer against a simple baseline on held-out data, report intervals with their width, test explanations for faithfulness, and label what-if output as a model estimate, not a cause.

## 2. Goals and non-goals

The goal is a defensible, end-to-end ML system on public benchmarks: every claimed number beats a simple baseline on held-out data and can be reproduced with one command. Stages 0–3 alone make a complete project; stages 4–5 add value.

**Goals**

- Detect anomalies on SKAB and beat a rolling z-score baseline on held-out files.
- Predict RUL on NASA C-MAPSS and beat a baseline on RMSE and the benchmark scoring function, on held-out engines.
- Attach calibrated prediction intervals to RUL, reporting coverage and width together.
- Explain predictions with feature contributions that pass a faithfulness test; an LLM narrates only checked evidence.
- Answer what-if questions with uncertainty and stated assumptions.
- Ship it as a product: FastAPI, PostgreSQL, React dashboard, Docker Compose, CI, and an AWS deployment within the free credit window.

**Non-goals**

- Causal claims. What-if output shows what the model believes, not what the machine would do.
- Cross-dataset transfer. No model trained on SKAB is applied to C-MAPSS or the reverse.
- Real-time streaming. Data is scored in batches; no message queue.
- Production guarantees (uptime, multi-tenant scale, security hardening beyond basic auth).
- Beating published state of the art. Papers use different protocols; the comparison that counts is baseline versus model on our frozen splits.
- NAB, wearable or sports data in v1. Each could later become its own task with its own evaluation.

## 3. System overview

Telltale has two data tracks that never share a model: SKAB for anomaly detection and C-MAPSS for RUL. They meet in the explanation and what-if layers and in one API and dashboard.

```mermaid
flowchart LR
    S0["Stage 0<br/>Data audit<br/>frozen splits"]
    S1["Stage 1<br/>Anomaly detection<br/>SKAB"]
    S2["Stage 2<br/>RUL prediction<br/>C-MAPSS"]
    S3["Stage 3<br/>Uncertainty<br/>intervals, API, DB<br/>(minimum complete project)"]
    S4["Stage 4<br/>Explanations<br/>SHAP, checked LLM"]
    S5["Stage 5<br/>What-if<br/>dashboard, deploy"]
    S0 --> S1
    S0 --> S2
    S1 -. harness only .-> S2
    S1 --> S4
    S2 --> S3
    S2 --> S4
    S3 --> S4
    S3 --> S5
    S4 --> S5
```

Solid arrows pass models or outputs; the dashed arrow passes only the harness. Stage 1 gives stage 2 its harness (splits, metrics, MLflow, CI), not its model. Stage 3 wraps the stage 2 model with intervals, stage 4 explains both models, and stage 5 combines the RUL model, its intervals and its explanations into scenarios.

## 4. Data

Two public datasets from different sensor environments, each with its own loader, model and evaluation script, plus synthetic injection for controlled tests. They are never merged into one training pipeline.

| Dataset | What it is | Used for | Split rule |
| --- | --- | --- | --- |
| [SKAB](https://github.com/waico/SKAB) (Katser & Kozitsin, 2020) | Water-circulation testbed; 8 sensors (accelerometers, current, pressure, temperature, thermocouple, voltage, flow rate) plus an anomaly label; 35 CSV files, each one experiment with one anomaly (valve closures, shaft imbalance, cavitation, and others) | Stage 1 anomaly detection | By file, never by row (protocol C, below). The normal-only file is always in training. |
| [NASA C-MAPSS](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) (Saxena et al., 2008) | Simulated turbofan run-to-failure data; 21 sensors and 3 operating settings per cycle; four subsets. FD001: 100 train and 100 test engines, one condition, one fault mode. FD004: 248 / 249 engines, six conditions, two fault modes | Stages 2–5 (RUL, uncertainty, explanations, what-if) | By engine unit, never by row or cycle. Validation and calibration engines are carved from the training set (FD001 split below). |
| Synthetic injection | Known anomalies (spike, level shift, drift, noise burst) inserted into clean series at set magnitudes | Stage 1 controlled analysis | Applied to normal data only; reported separately, never as the headline |

**Rules that apply to every dataset**

- No file or engine appears in more than one split.
- Training data is for fitting (scalers, models). Validation data is for selection (thresholds, hyperparameters, RUL cap). Test data is for final scoring only. FD001 calibration engines are for conformal calibration only. The one exception is the SKAB standardization window (protocol C).
- Test sets are frozen in stage 0 and recorded in split manifests checked into the repo (`data/splits/`), with their SHA-256. Nothing is tuned on them.
- C-MAPSS's official test trajectories stop before failure, and the true RUL is given only for their last cycle. They are the final held-out set; validation comes from training engines.
- Start with FD001. FD002–FD004 are added only after FD001 meets its exit criterion.
- SKAB is GPL v3.0 and C-MAPSS is a public NASA dataset; raw data is downloaded by a script, not committed.

**SKAB split (protocol C)**

- Files are assigned to train, validation and test, stratified by folder with a fixed seed: `valve1` 10/3/3, `valve2` 2/1/1, `other` 8/3/3. The `anomaly-free` file is always in train. Assignment uses folder and file id only, never sensor values or labels.
- Each file is standardized with statistics from its own first 100 rows; no labels are used. Those rows are never scored, for any method. No other statistic may come from a validation or test file. Choosing thresholds on validation files is selection and stays allowed.
- Rolling and window values computed from a file's current and earlier rows only (never later rows) are model inputs, not fitted statistics. Window lengths and other settings are chosen on validation files. Anything learned once and reused (scalers, model parameters, thresholds) comes from training files, or for thresholds and settings, validation files, never test files.
- One detector is trained across the training files on standardized data.
- Limitation: the window length was chosen after exploring all files, including those now in test ([stage 0 findings](stage0-findings.md)).

**FD001 split**

- The 100 training engines are split into 60 fit, 20 validation and 20 calibration, stratified by lifetime: engines are sorted by cycles to failure and cut into 20 bands of 5, and each band gives 3 / 1 / 1 with a fixed seed.
- The official test set (100 engines) is untouched and is the final test. The manifest records its files by SHA-256.

## 5. Stages

Six gated stages, about 8–9 weeks. A stage starts only when the previous one meets its exit criterion. Expected outcomes are written as hypotheses to test, not target numbers; no number goes in this doc until Ganesh has reproduced it.

### Stage 0 — Data audit and frozen splits (week 0–1)

- **Purpose:** know the data before modelling it, and lock the test sets before any tuning can touch them.
- **Builds on:** nothing. **Passes on:** the split manifest and loaders every later stage uses.
- **Work:** download scripts; repo skeleton; exploration notebook for SKAB (sensor plots per fault type, anomaly share, segment lengths) and C-MAPSS FD001 (sensor trends per engine, flat sensors, lifetime distribution).
- **Ganesh owns:** the split manifest (which SKAB files and C-MAPSS engines go where), frozen and hashed.
- **Exit:** manifest committed; a test asserts no file or engine overlaps between splits; Ganesh can describe both datasets in two minutes.
- **Findings to record:** anomaly share per file, typical segment length, which sensors move for each fault type, which C-MAPSS sensors are constant.

### Stage 1 — Anomaly detection on SKAB (weeks 1–2)

- **Purpose:** answer "is something wrong right now?" and build the evaluation harness the rest of the project reuses.
- **Builds on:** stage 0 splits. **Passes on:** the harness (loaders, metrics, MLflow conventions, CI) to stage 2; the detector and its scores to stage 4.
- **Methods:**
    - Preprocessing (protocol C, section 4): every file is standardized with statistics from its own first 100 rows, and those rows are never scored, for the baselines and the model alike.
    - Baseline: rolling z-score per sensor, max |z| across sensors as the score; a fixed z-score variant (statistics from normal training data, after standardization) for comparison.
    - Model: one Isolation Forest (Liu, Ting & Zhou, 2008) trained across the training files, on windowed multivariate features of the standardized data.
    - Thresholds chosen on validation files only.
    - Later comparison (optional): a small PyTorch autoencoder scored by reconstruction error.
    - Synthetic injection harness for controlled tests.
    - MLflow tracking (local), pytest, GitHub Actions.
- **Evaluation:** precision, recall and F1, plain and point-adjusted, on held-out files. Point adjustment counts a whole segment as found after one hit, which inflates scores (Kim et al., 2022), so plain F1 is the headline. Every results table also shows a flag-every-row reference (alarm on every scored row: recall 1, precision equal to the anomaly share), and average precision is reported as a threshold-free secondary metric. Synthetic recovery is reported by anomaly type and magnitude, separately.
- **Exit:** Isolation Forest beats both the rolling z-score and the flag-every-row reference on pooled plain F1 on the held-out test files; average precision is reported for all three.
- **Carried over from the Stage 0 review:**
    - Stage 1: add a minimum-spread guard to the 100-row standardization, so a near-constant sensor cannot produce huge values. Set the guard on training and validation files only.
    - Stage 2: give FD001 test data a final-scoring-only entry point, so no other code path loads it.
- **Changes during this stage** (tickets added after the plan was set; reasons in [decisions.md](decisions.md)):
    - TAT-38: CI fix. The workflow pinned a `setup-uv` tag that does not exist; now pinned to an exact release, with a rule to merge only after CI passes.
    - TAT-39: Evaluation fix. The rolling z-score's best validation threshold flags almost every row; added a flag-every-row reference, average precision, and a new exit criterion.
    - TAT-40: Fixed z-score variant. Listed in the methods but not ticketed; added to test whether the collapse was specific to the rolling window. Reported in every results table, not part of the exit criterion.
    - TAT-41: Post hoc failure analysis. A print-only script that describes where Isolation Forest fails on the test files, read after the one-time test run; nothing is tuned from it.
    - TAT-42: Stage 1 release fixes, after the review of this stage: README status and wording, reproduction statement, decision-log rows and Stage 1 explain-back, a separate synthetic report (validation files only, not part of the headline), SHA-256 of config files logged by `tracked_run`, and the carry-overs to Stage 2 below. No result changed.
- **Hypotheses:**
    - H1.1 The rolling z-score flags anomaly onsets, then loses them as the window absorbs the new level: low plain recall, and a large gap between plain and point-adjusted F1.
    - H1.2 Isolation Forest wins on plain F1 because it sees changed relationships between sensors.
    - H1.3 On synthetic data, z-score catches spikes well and slow drifts poorly.

### Stage 2 — RUL prediction on C-MAPSS (weeks 3–4)

- **Purpose:** answer "how long until failure?"
- **Builds on:** the stage 1 harness, not its model (different data). **Passes on:** the trained model and feature pipeline to stages 3, 4 and 5.
- **Methods:**
    - Target: cycles to failure, capped at a maximum (about 125–130 cycles, chosen on validation), because early-life sensors carry no failure signal (Heimes, 2008).
    - Baselines: constant training-mean RUL; linear regression on the latest cycle's sensors.
    - Model: gradient boosting on window features (last value, mean, slope and spread over the last k cycles), constant sensors dropped.
    - Sequence model (1D CNN or LSTM in PyTorch; Babu et al., 2016; Zheng et al., 2017) only if gradient boosting plateaus and the gain justifies it.
- **Evaluation:** RMSE and the NASA scoring function (Saxena et al., 2008) on the last cycle of each held-out test engine. With d = predicted RUL − true RUL, late predictions cost more than early ones:

$$
s = \sum_i \begin{cases} e^{-d_i/13} - 1 & d_i < 0 \\ e^{d_i/10} - 1 & d_i \ge 0 \end{cases}
$$

- **Exit:** the model beats both baselines on RMSE and the scoring function on held-out engines.
- **Carried over from the Stage 1 review:**
    - Choose hyperparameter grids so the best setting is not at an edge. In Stage 1 the chosen window k = 100 was the largest value the grid allowed. If a Stage 2 selection lands on an edge, widen the grid and rerun the selection on validation engines before any test scoring.
    - A final-scoring-only entry point for FD001 test data, so no other code path loads it. This is the item already listed under "Carried over from the Stage 0 review" in Stage 1; it is still open.
    - A trivial baseline in every results table from the start: the constant training-mean RUL, shown as a reference row with each model's difference to it, as flag-every-row is in Stage 1. In Stage 1 the rolling z-score turned out to be no better than the trivial reference, and only that reference made it visible.
- **Changes during this stage** (tickets added after the plan was set; reasons in [decisions.md](decisions.md)):
    - TAT-54: Stage 2 close-out. Records that the exit criterion was not met and the waiver to proceed to Stage 3, the README results and failure analysis, the lessons below, and the Stage 2 explain-back. Documents only; nothing is retuned.
- **Hypotheses:**
    - H2.1 Gradient boosting beats both baselines on both metrics.
    - H2.2 Errors are largest for engines with short observed histories and near the cap.
- **Outcome:** exit criterion not met. Gradient boosting is below both baselines on RMSE but not on the NASA total against linear regression. H2.1 is supported on RMSE, not on NASA total against linear regression; H2.2 is supported (errors largest on short observed histories). Ganesh approved proceeding to Stage 3 on 19 Dec 2026 under a recorded waiver; the criterion is not reworded. See [decisions.md](decisions.md) and `reports/stage2_test_results.md`.
- **Carried into Stage 3** (lessons, forward-looking; not applied to Stage 2):
    - Validation cuts should resemble the intended use and be fixed before any test data is considered.
    - When the scoring metric is asymmetric, selection should guard against large late errors on validation.
    - Check the RUL cap for plausibility against the training lifetimes, not only against validation RMSE.
    - The FD001 test set is spent for Stage 2 decisions: any later claim on it must say so.

### Stage 3 — Uncertainty, API and persistence (week 5)

- **Purpose:** answer "how sure are we?" and expose the validated models as a service.
- **Builds on:** the stage 2 model. **Passes on:** intervals to stages 4 and 5; the API and database to everything after.
- **Methods:**
    - Split conformal prediction on the 20 FD001 calibration engines frozen in stage 0 (Vovk et al., 2005; Angelopoulos & Bates, 2021), one prediction per engine so calibration points stay independent. These engines are used for nothing else.
    - Alternative: quantile gradient boosting (Koenker & Bassett, 1978) made calibrated with conformalized quantile regression (Romano et al., 2019), giving intervals whose width varies.
    - FastAPI with Pydantic schemas for scoring and prediction; PostgreSQL storing model versions, predictions with their intervals, anomaly runs and their alarm events (no datasets table; see Changes during this stage).
    - Report intervals with particular attention to short observed histories, where the Stage 2 model's late errors were largest.
    - Evaluate whether a lower-bound decision rule (acting on the lower end of the interval) reduces late, costly errors, on calibration and validation data only. (Widened for reporting: the rule was also scored once on the test set as a declared, report-only secondary analysis; nothing was chosen with it. See Changes during this stage.)
- **Evaluation:** empirical coverage at a 90% target on held-out engines, reported with mean interval width and an interval score; coverage also broken down by RUL band. Held-out coverage is measured once, on the official FD001 test set, as a disclosed second use of that set (its point metrics were reported in Stage 2). Nothing in Stage 3 is chosen with it, and validation coverage is reported beside it.
- **Exit:** coverage close to the target on held-out data, with width reported and not inflated to get there. Refined on 21 Dec 2026, before the run: PASS if the coverage of the chosen intervals on the 100 official FD001 test engines (second use of the test set) is between 0.80 and 0.97 inclusive, unrounded; mean width and interval score are reported beside it, with split conformal as a reference.
- **Hypotheses:**
    - H3.1 Split conformal hits the target overall but gives the same width everywhere; the quantile version gives narrower intervals near failure.
    - H3.2 Coverage is uneven across RUL bands even when the overall number looks right.
- **Changes during this stage** (reasons in [decisions.md](decisions.md)):
    - The lower-bound rule was also scored on the official test set, as a secondary analysis declared before the run, report only, and used for no choice (decisions: "Secondary analysis declared before the run"). The sentence in Methods that limits the rule to calibration and validation data is widened accordingly.
    - The PostgreSQL "datasets" table is dropped from this stage: the database stores what the endpoints produce (decisions: "Stage 3 persistence stores what the endpoints produce").
    - TAT-69, release fixes after the Stage 3 review: TAT-70 validation intervals report, TAT-71 API error handling, TAT-72 close-out documents. No model is retuned and nothing new is evaluated on held-out data.
- **Outcome:** exit criterion PASS under the rule fixed on 21 Dec 2026, on the upper edge of its band: CQR covered 97 of 100 test engines (0.97, band 0.80 to 0.97 inclusive), so one more covered engine would have been a FAIL. Both methods covered above the 90% target on the test set, so this is a pass on a band, not evidence that coverage is 90%. Every figure under "Test" is from the **second use of the test set** (its point metrics were reported in Stage 2). Validation figures are beside them, not combined with them and not subtracted; they are not held-out results, because those cuts chose the point model and the interval method. Sources: `reports/stage3_test_coverage.md` and `reports/stage3_validation_intervals.md`.

    | Method | Test (second use of the test set): coverage, mean width, interval score | Validation (not held-out): coverage, mean width, interval score |
    | --- | --- | --- |
    | CQR (chosen) | 97.0%, 82.78, 90.00 | 92.0%, 79.74, 115.07 |
    | Split conformal (reference) | 97.0%, 103.76, 108.90 | 98.0%, 104.67, 129.46 |

    - **H3.1: supported.** Split conformal covered at or above the 90% target overall (the table), and it adds the same half-width to every point, so its width differs only where its lower bound is clipped at 0. CQR was narrower near failure, in the true-RUL 0 to 30 band, on both sets (mean width in cycles):

        | Band: true RUL 0 to 30 | Test (second use of the test set) | Validation (not held-out) |
        | --- | ---: | ---: |
        | CQR | 55.47 | 48.51 |
        | Split conformal | 77.33 | 72.72 |

      Caveat: split conformal's width near failure is itself shortened by the clipping at 0, so the comparison is between CQR and an already clipped interval.
    - **H3.2: inconclusive.** CQR coverage differs between observed-history bands in both reports, but the per-band counts are small (12 to 36 on test, 16 to 32 on validation) and the two reports disagree on which band is weakest. The true-RUL bands in the same two reports also disagree on the weakest band.

        | CQR coverage (n), by cycles observed | Test (second use of the test set) | Validation (not held-out) |
        | --- | ---: | ---: |
        | 1 to 60 | 100.0% (12) | 81.2% (16) |
        | 61 to 100 | 88.9% (18) | 82.6% (23) |
        | 101 to 150 | 100.0% (34) | 100.0% (32) |
        | over 150 | 97.2% (36) | 96.6% (29) |

    - The API's short-history note rests on validation only.

### Stage 4 — Explanations (week 6)

- **Purpose:** answer "why?" with evidence a reviewer can check.
- **Builds on:** stage 1 and 2 models, stage 3 intervals. **Passes on:** feature contributions to the what-if layer and the dashboard.
- **Methods:**
    - SHAP feature contributions (Lundberg & Lee, 2017), using TreeSHAP for both gradient boosting and Isolation Forest; for anomalies, each sensor's deviation from its normal training range as a simpler second view.
    - An LLM receives structured evidence only (scores, top features, deviations, interval) through a provider-agnostic interface (local Ollama or a free tier), with every response cached and the model ID and date recorded.
    - A checker compares every number and sensor name in the narrative with the evidence and rejects mismatches.
    - Docker Compose for API and database.
- **Evaluation:**
    - Faithfulness: replacing the top-k features with their training median should move the score more than replacing k random features.
    - Narrative consistency: share of narratives where every number and name matches the evidence, before and after the checker.
- **Exit:** perturbing top-ranked features changes the score as claimed; published narratives match the evidence. **Outcome (2026-12-31):** faithfulness met; narrative half not met after two rounds; the API is template-only; Stage 5 proceeds under a waiver (decisions.md).
- **Hypotheses:**
    - H4.1 The top-3 SHAP features move the RUL prediction several times more than random features.
    - H4.2 Unchecked LLM narratives sometimes misstate numbers; the checker catches them. Not supported in both rounds. In round 2 the first condition (the checker's raw rate below 5%) decided it, which is a design flaw: see decisions.md. Had the 5% gate passed, round 2 would have been "inconclusive" (5 inconsistent labels, 10 needed), not "supported".
- **Changes during this stage** (tickets added after the plan was set; reasons in [decisions.md](decisions.md)):
    - TAT-78 Explain API and Compose, with TAT-79 Alembic migrations (the database schema is now changed only by migrations), TAT-80 explain endpoints, TAT-81 Docker Compose for the API and PostgreSQL, TAT-82 PostgreSQL tests in CI instead of skipping them. Docker Compose was already in the methods above; the others were added.
    - Two narrative rounds: round 1 TAT-83 (sub-tickets TAT-84 to TAT-87), round 2 TAT-89 (TAT-90 to TAT-94); TAT-88, the narrative endpoint, under TAT-89, built template-only.
    - Explanations are computed on request and not stored (decisions: "Explanations are computed on request, not stored"), which departs from the Database row of the components table, where explanations are listed among the stored things. If a later stage needs cached evidence it adds a table through a migration.
    - TAT-95, release fixes after the Stage 4 review: documents and records only. Nothing is retuned and nothing new is evaluated.
- **Open for Stage 5:**
    - Which RUL number to act on, the point prediction or the lower bound. Not decided in Stage 4 (decisions, 2026-12-24).
    - There is no RUL training-range artifact, which what-if needs for clamping and for the distance-to-training-data check. The stored ranges cover SKAB only.
    - Sensor-level explanations are weaker than column-level ones (`reports/stage4_validation_faithfulness.md`), so the dashboard should lead with features or say so.
    - The template passes the checker but was never hand-labelled, so it must not be presented as verified.
    - An out-of-range input flag, not built in Stage 4 (logged in TAT-71, decisions 2026-12-24): a very large anomaly input gets a saturated score, which may not alarm. To be designed on validation data.
    - AWS gaps: no authentication; no CORS setup; request size limits are checked only after the body is parsed; the models to deploy must be built from a clean tree.

### Stage 5 — What-if and product polish (weeks 7–8)

- **Purpose:** answer "what if?" and ship the whole system.
- **Builds on:** stages 2, 3 and 4 together. **Passes on:** the finished product.
- **Methods:**
    - The user changes one or more sensor values or recent trends; values are clamped to the training range; window features are recomputed; the model and conformal interval re-run.
    - Output: change in predicted RUL, with interval, the SHAP view of the change, and stated assumptions.
    - A distance-to-training-data check flags scenarios the model has not seen, since C-MAPSS sensors move together and changing one alone can create impossible combinations.
    - React + TypeScript dashboard with ECharts; recorded demo; README led by results; AWS deployment via Terraform with billing alerts, then teardown.
- **Evaluation:** outputs stay bounded and repeatable; out-of-range scenarios are flagged; every scenario shows its assumptions.
- **Exit:** scenarios return changes with uncertainty and clear assumptions; the whole system runs locally with one command and is documented.
- **Hypotheses:**
    - H5.1 Single-sensor changes often trigger the unseen-scenario flag, which shows why what-if is a model estimate and not a cause.

## 6. Evaluation integrity

A number goes in the README only if it came from a frozen test set, beats a stated baseline, and Ganesh has reproduced it from a clean checkout.

- **Ownership:** Ganesh owns ground truth, split manifests and rubrics. Claude writes the code, including core logic, but never writes, inspects for tuning, or tunes on test data.
- **Frozen tests:** test sets are fixed in stage 0, before any model exists. Hyperparameters, thresholds, the RUL cap and conformal calibration use training, validation or calibration data only.
- **Reproducibility:** one script per task runs baseline and model and writes a results table; MLflow records parameters, metrics, data version and git commit for every run; random seeds are fixed.
- **Honest reporting:** plain F1 leads, point-adjusted beside it; coverage always with width; synthetic results kept apart from real ones; failures documented in the README.
- **Stage review:** each stage is checked against its exit criterion in a fresh session before the next begins.
- **Learning loop per piece of code:** concept brief, prediction, walkthrough, one change with a predicted effect, then two or three explain-back answers in the decision log.

## 7. Architecture and stack

A Python ML package sits behind a FastAPI service, with PostgreSQL for state and a React dashboard on top; everything runs locally with Docker Compose and on CPU.

| Component | Responsibility | Technology |
| --- | --- | --- |
| ML package | Loaders, features, models, evaluation scripts, synthetic injection | Python 3.12, NumPy, Pandas, scikit-learn, PyTorch (only if justified), SHAP |
| Environment | Dependencies and lockfile | uv |
| Experiment tracking | Parameters, metrics, artifacts per run | MLflow, local file or SQLite backend |
| API service | Dataset, scoring, prediction, explanation and what-if endpoints; request and response validation | FastAPI, Pydantic |
| Database | Datasets, series, runs, model metadata, predictions, intervals, anomaly events, explanations | PostgreSQL |
| Background work | Training and batch scoring | FastAPI background tasks or a job table; a queue only if these prove insufficient |
| LLM narration | Plain-language text from structured evidence, checked before display | Provider-agnostic interface; Ollama or a free tier; cached |
| Dashboard | Charts with anomaly highlights, RUL with interval, explanation panel, what-if controls | React, TypeScript, ECharts |
| Infrastructure | Reproducible local stack, CI, one cloud deployment | Docker Compose, GitHub Actions, AWS (ECS or EC2, RDS or a Postgres container, S3) via Terraform |

**Build order** (from the portfolio plan; stages map onto it):

1. ML pipeline and evaluation script (stages 0–2)
2. Tests and CI (stage 1 onward)
3. FastAPI (stage 3)
4. PostgreSQL persistence (stage 3)
5. Docker Compose (stage 4)
6. React dashboard (stage 5)
7. Background workers, only if needed
8. AWS deployment, last (stage 5)

**Repository** (public on GitHub; grows stage by stage):

```
telltale/
├── CLAUDE.md
├── README.md
├── pyproject.toml          # uv-managed; ruff + pytest config
├── configs/                # small JSON settings chosen on validation (settings only)
├── docs/                   # PRD.md, decisions.md, plans/
├── reports/                # one-time test reports and validation reports
├── models/                 # gitignored; built by scripts/build_models.py for the API
├── data/raw/               # gitignored, filled by scripts/
├── data/splits/            # committed, frozen split manifests
├── scripts/                # dataset download scripts; thin wrappers for selection and evaluation
├── notebooks/              # stage 0 exploration only, outputs cleared
├── src/telltale/           # data/, eval/, anomaly/, rul/, serving/
├── services/api/           # FastAPI app and persistence (stage 3)
└── tests/
```

Added later: `.github/workflows/` (stage 1; present), `docker-compose.yml` (stage 4), `frontend/` and `infra/` (stage 5).

**Branching and tickets:** work is tracked as tickets `TAT-NN` on one shared counter (GitHub Issues, one milestone per stage, starting with a Setup milestone before stage 0). A parent ticket is one branch `TAT-NN-short-title` off `dev` and one pull request; its sub-tickets take the next numbers and are the commits on that branch, each commit prefixed with its sub-ticket ID: `TAT-NN: <Short title>: <brief description>`. PRs are merged into `dev` with a merge commit, so sub-ticket commits stay in history. `main` holds only stage-complete, reviewed work: `dev` is merged into `main` once per stage, when the stage meets its exit criterion, and tagged `stage-N`.

**Setup milestone (before stage 0):** TAT-01 docs and architecture setup (sub-tickets TAT-02 PRD, TAT-03 decision log, TAT-04 CLAUDE.md, TAT-05 .gitignore); TAT-06 project skeleton (uv project, `src/telltale/` layout, ruff and pytest config, one passing test; sub-tickets planned with its prompt).

AWS rules: open the account only when ready to deploy, set a zero-spend budget and billing alert on day one, avoid EKS, NAT gateways and GPU instances, record the demo, then tear down with one Terraform command.

## 8. Risks, open questions and glossary

### Risks

| Risk | Mitigation |
| --- | --- |
| Leakage through splits, scaling or threshold choice | Split manifest frozen in stage 0; fit-on-train enforced in code and tested |
| Inflated anomaly scores from point adjustment | Plain F1 as headline; both reported |
| Intervals that pass by being wide | Width and interval score always reported with coverage |
| What-if read as causal | Assumptions and unseen-scenario flag shown in the interface |
| LLM narratives drifting from evidence | Structured input only; automated number and name check |
| Scope creep (more datasets, deep models) | Gated stages; sequence model and FD002–FD004 only after exit criteria |
| Cloud cost | Local first; billing alerts; Terraform teardown |

### Open questions

- Hardware (RAM, GPU) is unknown; it decides which local LLM is practical in stage 4.
- Conformal method: plain split conformal or the quantile version. Decide in stage 3 on validation results.
- Whether to add the PyTorch autoencoder in stage 1 or defer it.
- The name Telltale is provisional.

### Glossary

| Term | Meaning |
| --- | --- |
| Anomaly score | A number per time step; higher means less like normal training data |
| Rolling z-score | (value − recent mean) / recent standard deviation |
| Isolation Forest | Random trees that isolate unusual points in fewer splits |
| Point-adjusted F1 | F1 after counting a whole anomaly segment as found once any point in it is flagged |
| RUL | Remaining useful life: operating cycles until failure |
| Piecewise-linear target | RUL capped at a maximum because early-life data shows no degradation |
| NASA scoring function | Asymmetric error measure that penalizes late (over-optimistic) RUL predictions more |
| Coverage | Share of true values that fall inside the predicted intervals |
| Conformal prediction | Turns a model's errors on calibration data into intervals with a coverage guarantee |
| SHAP | Splits a prediction into per-feature contributions |
| Faithfulness | Whether features an explanation ranks highest actually move the prediction |
| Leakage | Information from evaluation data reaching training or tuning |

### References

- Katser & Kozitsin (2020). Skoltech Anomaly Benchmark (SKAB). Kaggle / [GitHub](https://github.com/waico/SKAB).
- Saxena, Goebel, Simon & Eklund (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. PHM 2008. [Dataset](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).
- Liu, Ting & Zhou (2008). Isolation Forest. ICDM.
- Kim et al. (2022). Towards a rigorous evaluation of time-series anomaly detection. AAAI.
- Heimes (2008). Recurrent neural networks for remaining useful life estimation. PHM 2008.
- Babu, Zhao & Li (2016). Deep convolutional neural network based regression approach for estimation of remaining useful life. DASFAA.
- Zheng et al. (2017). Long short-term memory network for remaining useful life estimation. ICPHM.
- Koenker & Bassett (1978). Regression quantiles. Econometrica.
- Vovk, Gammerman & Shafer (2005). Algorithmic Learning in a Random World. Springer.
- Romano, Patterson & Candès (2019). Conformalized quantile regression. NeurIPS.
- Angelopoulos & Bates (2021). A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv.
- Lundberg & Lee (2017). A unified approach to interpreting model predictions. NeurIPS.

References without links are cited from standard literature and should be checked before the README quotes them.
