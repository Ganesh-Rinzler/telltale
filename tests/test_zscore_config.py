"""Tests for the committed rolling z-score settings file."""

import json
from pathlib import Path

import pytest

from telltale.anomaly.zscore_config import (
    FixedZscoreConfig,
    ZscoreConfig,
    config_differences,
    read_config,
    read_zscore_config,
    write_zscore_config,
)

CONFIG = ZscoreConfig(
    window=30,
    threshold=4.25,
    zscore_floor=0.1,
    floor_fraction=0.1,
    window_rows=100,
    objective="pooled plain F1",
    selected_on="validation",
    manifest_sha256="0" * 64,
)


def test_round_trip(tmp_path: Path):
    path = tmp_path / "zscore.json"
    write_zscore_config(CONFIG, path)
    assert read_zscore_config(path) == CONFIG
    assert b"\r" not in path.read_bytes()  # LF endings


def test_creates_the_folder_if_missing(tmp_path: Path):
    path = tmp_path / "configs" / "zscore.json"
    write_zscore_config(CONFIG, path)
    assert read_zscore_config(path) == CONFIG


def test_refuses_to_overwrite_without_force(tmp_path: Path):
    path = tmp_path / "zscore.json"
    write_zscore_config(CONFIG, path)
    other = ZscoreConfig(**{**CONFIG.__dict__, "window": 60})
    with pytest.raises(FileExistsError):
        write_zscore_config(other, path)
    assert read_zscore_config(path) == CONFIG  # untouched
    write_zscore_config(other, path, force=True)
    assert read_zscore_config(path).window == 60


@pytest.mark.parametrize("change", [{"extra": 1}, {"window": None}])
def test_wrong_keys_raise(tmp_path: Path, change: dict):
    data = {**CONFIG.__dict__, **change}
    if change.get("window", 0) is None:
        del data["window"]
    path = tmp_path / "zscore.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="keys"):
        read_zscore_config(path)


def test_identical_settings_have_no_differences():
    assert config_differences(CONFIG, ZscoreConfig(**CONFIG.__dict__)) == []


def test_differences_name_the_changed_fields():
    other = ZscoreConfig(**{**CONFIG.__dict__, "window": 60, "threshold": 4.5})
    assert config_differences(other, CONFIG) == ["window", "threshold"]


FIXED = FixedZscoreConfig(
    mean={"a": 0.5, "b": -0.25},
    std={"a": 1.5, "b": 0.75},
    zscore_floor=0.1,
    std_floor={"a": 0.01, "b": 0.02},
    floor_fraction=0.1,
    threshold=3.5,
    window_rows=100,
    objective="pooled plain F1",
    selected_on="validation",
    manifest_sha256="0" * 64,
)


def test_fixed_config_round_trip_with_nested_values(tmp_path: Path):
    path = tmp_path / "zscore_fixed.json"
    write_zscore_config(FIXED, path)
    assert read_config(path, FixedZscoreConfig) == FIXED
    assert b"\r" not in path.read_bytes()


def test_fixed_config_refuses_to_overwrite_and_names_differences(tmp_path: Path):
    path = tmp_path / "zscore_fixed.json"
    write_zscore_config(FIXED, path)
    with pytest.raises(FileExistsError):
        write_zscore_config(FIXED, path)
    other = FixedZscoreConfig(**{**FIXED.__dict__, "std": {"a": 1.5, "b": 0.8}, "threshold": 4.0})
    assert config_differences(other, FIXED) == ["std", "threshold"]
    assert config_differences(FIXED, read_config(path, FixedZscoreConfig)) == []


def test_reading_the_wrong_kind_of_config_raises(tmp_path: Path):
    path = tmp_path / "zscore.json"
    write_zscore_config(CONFIG, path)
    with pytest.raises(ValueError, match="keys"):
        read_config(path, FixedZscoreConfig)
