"""Tests for the committed Isolation Forest settings file."""

import json
from dataclasses import replace

import pytest

from telltale.anomaly.iforest_config import (
    IForestConfig,
    iforest_config_differences,
    read_iforest_config,
    write_iforest_config,
)

CONFIG = IForestConfig(
    k=30,
    n_estimators=100,
    max_samples=256,
    random_state=2026,
    sampling_seed=2026,
    rows_per_file=296,
    contamination="auto",
    max_features=1.0,
    bootstrap=False,
    threshold=0.55,
    sklearn_version="1.10.0",
    std_floor={"a": 0.01, "b": 0.5},
    floor_fraction=0.1,
    window_rows=100,
    feature_set="window-v1",
    fit_rule="rule",
    objective="pooled plain F1",
    selected_on="validation",
    manifest_sha256="abc",
)


def test_round_trip_with_nested_dict(tmp_path):
    path = tmp_path / "iforest.json"
    write_iforest_config(CONFIG, path)
    assert read_iforest_config(path) == CONFIG
    assert "\r" not in path.read_text(encoding="utf-8")


def test_refuses_to_overwrite_without_force(tmp_path):
    path = tmp_path / "iforest.json"
    write_iforest_config(CONFIG, path)
    with pytest.raises(FileExistsError):
        write_iforest_config(replace(CONFIG, k=10), path)
    assert read_iforest_config(path).k == 30
    write_iforest_config(replace(CONFIG, k=10), path, force=True)
    assert read_iforest_config(path).k == 10


def test_missing_or_extra_keys_raise(tmp_path):
    path = tmp_path / "iforest.json"
    data = json.loads(json.dumps(CONFIG.__dict__))
    del data["k"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="keys"):
        read_iforest_config(path)
    path.write_text(json.dumps({**CONFIG.__dict__, "extra": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="keys"):
        read_iforest_config(path)


def test_differences_name_changed_fields_including_inside_dicts():
    assert iforest_config_differences(CONFIG, CONFIG) == []
    changed = replace(CONFIG, threshold=0.6, std_floor={"a": 0.01, "b": 0.6})
    assert iforest_config_differences(changed, CONFIG) == ["threshold", "std_floor"]
