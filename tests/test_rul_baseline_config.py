"""Tests for the baselines config file."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from telltale.rul.baseline_config import (
    RulBaselinesConfig,
    baselines_config_differences,
    read_baselines_config,
    write_baselines_config,
)

CONFIG = RulBaselinesConfig(
    cap_grid=[80, 90, None],
    chosen_cap={"constant": 90, "linear_regression": None},
    constant_value=75.5,
    kept_columns=["sensor_2", "sensor_3"],
    drop_modal_share=0.95,
    objective="validation RMSE",
    selected_on="validation",
    tie_break="smaller cap; no cap last",
    manifest_sha256="a" * 64,
    cuts_sha256="b" * 64,
    cut_protocol={
        "rule": "stratified_uniform",
        "min_history": 30,
        "cuts_per_engine": 5,
        "seed": 2026,
    },
)


def test_round_trip_and_none_means_no_cap(tmp_path: Path):
    path = tmp_path / "cfg.json"
    write_baselines_config(CONFIG, path)
    assert read_baselines_config(path) == CONFIG
    assert b"\r" not in path.read_bytes()
    assert json.loads(path.read_text(encoding="utf-8"))["chosen_cap"]["linear_regression"] is None


def test_never_overwrites_without_force(tmp_path: Path):
    path = tmp_path / "cfg.json"
    write_baselines_config(CONFIG, path)
    with pytest.raises(FileExistsError):
        write_baselines_config(replace(CONFIG, constant_value=1.0), path)
    write_baselines_config(replace(CONFIG, constant_value=1.0), path, force=True)
    assert read_baselines_config(path).constant_value == 1.0


@pytest.mark.parametrize("change", ["extra", "missing", "bad_baselines"])
def test_keys_are_checked(tmp_path: Path, change: str):
    data = asdict(CONFIG)
    if change == "extra":
        data["rmse"] = 1.0
    elif change == "missing":
        data.pop("tie_break")
    else:
        data["chosen_cap"] = {"constant": 90}
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        read_baselines_config(path)


def test_differences_name_the_changed_fields():
    assert baselines_config_differences(CONFIG, CONFIG) == []
    other = replace(
        CONFIG, chosen_cap={"constant": 100, "linear_regression": None}, constant_value=2.0
    )
    assert baselines_config_differences(other, CONFIG) == ["chosen_cap", "constant_value"]


def test_the_config_holds_no_metric():
    names = set(asdict(CONFIG))
    assert not any(word in name for name in names for word in ("rmse", "nasa", "score", "f1"))
