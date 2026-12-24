"""Tests for the interval config file, on made-up values."""

from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest

from telltale.rul.interval_config import (
    RulIntervalsConfig,
    intervals_config_differences,
    read_intervals_config,
    write_intervals_config,
)

CONFIG = RulIntervalsConfig(
    chosen_method="cqr",
    alpha=0.1,
    split_q=12.5,
    cqr_q=-1.25,
    quantiles=[0.05, 0.95],
    quantile_model_params={"loss": "quantile"},
    cap=None,
    k=10,
    learning_rate=0.1,
    max_leaf_nodes=7,
    sklearn_version="1.0",
    kept_columns=["a"],
    clip_rule="c",
    crossing_rule="x",
    coverage_threshold=0.8,
    late_share_flag=0.1,
    choice_rule="r",
    selected_on="validation",
    manifest_sha256="m",
    cuts_sha256="c",
    calibration_cuts_sha256="k",
    baselines_config_sha256="b",
    gbm_config_sha256="g",
)


def test_round_trip_and_no_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "rul_intervals.json"
    write_intervals_config(CONFIG, path)
    assert b"\r" not in path.read_bytes()
    assert read_intervals_config(path) == CONFIG
    with pytest.raises(FileExistsError):
        write_intervals_config(replace(CONFIG, k=20), path)
    write_intervals_config(replace(CONFIG, k=20), path, force=True)
    assert read_intervals_config(path).k == 20


def test_missing_or_extra_keys_raise(tmp_path: Path) -> None:
    path = tmp_path / "rul_intervals.json"
    path.write_text('{"alpha": 0.1}', encoding="utf-8")
    with pytest.raises(ValueError, match="keys"):
        read_intervals_config(path)


def test_differences_name_the_fields_and_tolerate_float_noise() -> None:
    assert intervals_config_differences(CONFIG, replace(CONFIG, split_q=12.5 + 1e-12)) == []
    changed = replace(CONFIG, split_q=12.6, chosen_method="split_conformal")
    assert intervals_config_differences(CONFIG, changed) == ["chosen_method", "split_q"]


def test_the_config_holds_no_metric() -> None:
    names = {f.name for f in fields(RulIntervalsConfig)}
    assert set(asdict(CONFIG)) == names
    assert not names & {"coverage", "mean_width", "interval_score", "n_misses", "rmse"}
