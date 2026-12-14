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

Stage 0 (data audit and frozen splits) is complete and tagged `stage-0`. Stage 1 (anomaly detection on SKAB) is complete, pending release.

## License

The code in this repository is released under the MIT License; see [LICENSE](LICENSE). The MIT License does not cover the datasets.
