"""Tests for the gradient-boosting config file."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from telltale.rul.gbm import FIXED_PARAMS
from telltale.rul.gbm_config import (
    RulGbmConfig,
    gbm_config_differences,
    read_gbm_config,
    write_gbm_config,
)

CONFIG = RulGbmConfig(
    cap=130,
    k=20,
    learning_rate=0.1,
    max_leaf_nodes=31,
    model_params=dict(FIXED_PARAMS),
    sklearn_version="1.10.0",
    feature_set="rul-window-v1",
    kept_columns=["sensor_2", "sensor_3"],
    drop_modal_share=0.95,
    fit_rule="every cycle of every fit engine",
    grids_searched={"step1_caps": [120, 130], "step1_ks": [10, 20]},
    objective="validation RMSE",
    selected_on="validation",
    tie_break="smaller cap",
    manifest_sha256="a" * 64,
    cuts_sha256="b" * 64,
    baselines_config_sha256="c" * 64,
    cut_protocol={"rule": "stratified_uniform", "seed": 2026},
)


def test_round_trip_keeps_none_and_false(tmp_path: Path):
    path = tmp_path / "cfg.json"
    write_gbm_config(CONFIG, path)
    assert read_gbm_config(path) == CONFIG
    saved = json.loads(path.read_text(encoding="utf-8"))["model_params"]
    assert saved["early_stopping"] is False and saved["max_depth"] is None
    assert saved["random_state"] == 2026 and saved["max_iter"] == 200
    assert b"\r" not in path.read_bytes()


def test_never_overwrites_without_force(tmp_path: Path):
    path = tmp_path / "cfg.json"
    write_gbm_config(CONFIG, path)
    with pytest.raises(FileExistsError):
        write_gbm_config(replace(CONFIG, cap=140), path)
    write_gbm_config(replace(CONFIG, cap=140), path, force=True)
    assert read_gbm_config(path).cap == 140


@pytest.mark.parametrize("change", ["extra", "missing"])
def test_keys_are_checked(tmp_path: Path, change: str):
    data = asdict(CONFIG)
    if change == "extra":
        data["rmse"] = 1.0
    else:
        data.pop("tie_break")
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="keys"):
        read_gbm_config(path)


def test_differences_name_the_changed_fields():
    assert gbm_config_differences(CONFIG, CONFIG) == []
    other = replace(CONFIG, k=30, max_leaf_nodes=15)
    assert gbm_config_differences(other, CONFIG) == ["k", "max_leaf_nodes"]


def test_the_config_holds_no_metric():
    names = set(asdict(CONFIG))
    assert not any(word in name for name in names for word in ("rmse", "nasa", "score", "f1"))


def test_no_cap_round_trips_as_null(tmp_path: Path):
    path = tmp_path / "cfg.json"
    write_gbm_config(replace(CONFIG, cap=None), path)
    assert json.loads(path.read_text(encoding="utf-8"))["cap"] is None
    assert read_gbm_config(path).cap is None
