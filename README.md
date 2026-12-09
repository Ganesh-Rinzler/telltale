# Telltale

Anomaly detection, remaining-useful-life (RUL) prediction, uncertainty and explanations on public sensor benchmarks.

## Results

No results yet.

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

Stage 0 (data audit and frozen splits) is complete, pending release. Stage 1 (anomaly detection on SKAB) has not started.

## License

The code in this repository is released under the MIT License; see [LICENSE](LICENSE). The MIT License does not cover the datasets.
