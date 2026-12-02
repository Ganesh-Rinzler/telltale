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
uv run pytest
```

## Data

The datasets are not included in this repository. They will be downloaded by scripts in `scripts/` (added in Stage 0) into `data/raw/`, which git ignores. Each dataset remains under its own terms:

- **SKAB** (Skoltech Anomaly Benchmark), GPL v3.0: https://github.com/waico/SKAB
- **NASA C-MAPSS** (turbofan engine degradation simulation): https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data

## Project status

Setup milestone: project skeleton. Stage 0 (data audit and frozen splits) has not started.

## License

The code in this repository is released under the MIT License; see [LICENSE](LICENSE). The MIT License does not cover the datasets.
