"""Shared fixtures: a small synthetic world (engines, SKAB-like recordings) with model artifacts.

Everything is built in a temp folder by the same code the real build uses (fit_rul_bundle,
fit_iforest, write_models), on random data and tiny settings. No real data, so these tests run
in CI. A session-scoped fixture is read-only; tests that tamper with files copy it first.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from telltale_api.settings import Settings

from telltale.anomaly.iforest import FittedForest, IForestSettings, fit_iforest, iforest_scores
from telltale.anomaly.iforest_config import IForestConfig, write_iforest_config
from telltale.anomaly.prepare import prepare_files, sensors_only
from telltale.anomaly.preprocess import fit_std_floor
from telltale.data.cmapss import FEATURE_COLUMNS
from telltale.data.skab import SENSOR_COLUMNS
from telltale.explain.deviation import DeviationRanges, fit_ranges_from_training
from telltale.rul.gbm_config import RulGbmConfig, write_gbm_config
from telltale.rul.interval_config import RulIntervalsConfig, write_intervals_config
from telltale.serving import manifest as manifest_module
from telltale.serving.build import write_models
from telltale.serving.rul import RulBundle, fit_rul_bundle

LIVES = [70, 85, 100, 120, 75, 90, 110, 95, 80, 105, 115, 88]
K = 10
WINDOW_ROWS = 20
CQR_Q = 5.0
SENSORS = list(SENSOR_COLUMNS.values())


@dataclass(frozen=True)
class World:
    root: Path
    models_dir: Path
    configs_dir: Path
    splits_dir: Path
    frame: pd.DataFrame  # synthetic C-MAPSS-like engines, with rul
    bundle: RulBundle
    gbm: RulGbmConfig
    intervals: RulIntervalsConfig
    forest: FittedForest
    iforest: IForestConfig
    ranges: DeviationRanges  # fitted on the synthetic training files
    recording: pd.DataFrame  # a SKAB-like file: datetime index, 8 sensors

    @property
    def settings(self) -> Settings:
        return Settings(
            self.models_dir, self.configs_dir, self.splits_dir, database_url="sqlite://"
        )


def make_engines(lives=LIVES, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for unit, life in enumerate(lives, start=1):
        cycle = np.arange(1, life + 1)
        wear = cycle / life
        data = {"unit": unit, "cycle": cycle}
        for i, column in enumerate(FEATURE_COLUMNS):
            if column == "setting_3":
                data[column] = 100.0  # constant: dropped by the feature pipeline
            else:
                data[column] = (i % 5 - 2) * wear + rng.normal(scale=0.3, size=life) + i
        parts.append(pd.DataFrame(data).assign(rul=life - cycle))
    return pd.concat(parts, ignore_index=True)


def make_recording(rows: int, seed: int, shift_from: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = rng.normal(loc=10.0, scale=1.0, size=(rows, len(SENSORS)))
    if shift_from is not None:
        values[shift_from : shift_from + 15] += 8.0  # a burst the forest should find odd
    index = pd.date_range("2020-03-09 10:00:00", periods=rows, freq="s")
    return pd.DataFrame(values, index=index, columns=SENSORS)


def _write_json(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


@pytest.fixture(scope="session")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    root = tmp_path_factory.mktemp("world")
    models_dir, configs_dir, splits_dir = root / "models", root / "configs", root / "splits"
    configs_dir.mkdir()
    splits_dir.mkdir()

    # RUL: tiny settings; only the config fields the service reads matter.
    frame = make_engines()
    gbm = RulGbmConfig(
        cap=100,
        k=K,
        learning_rate=0.1,
        max_leaf_nodes=8,
        model_params={},
        sklearn_version="synthetic",
        feature_set="synthetic",
        kept_columns=[],
        drop_modal_share=0.95,
        fit_rule="synthetic",
        grids_searched={},
        objective="synthetic",
        selected_on="validation",
        tie_break="synthetic",
        manifest_sha256="0" * 64,
        cuts_sha256="0" * 64,
        baselines_config_sha256="0" * 64,
        cut_protocol={},
    )
    bundle = fit_rul_bundle(frame, sorted(frame["unit"].unique()), gbm)
    intervals = RulIntervalsConfig(
        chosen_method="cqr",
        alpha=0.1,
        split_q=9.0,
        cqr_q=CQR_Q,
        quantiles=[0.05, 0.95],
        quantile_model_params={},
        cap=gbm.cap,
        k=gbm.k,
        learning_rate=gbm.learning_rate,
        max_leaf_nodes=gbm.max_leaf_nodes,
        sklearn_version="synthetic",
        kept_columns=list(bundle.spec.columns),
        clip_rule="synthetic",
        crossing_rule="synthetic",
        coverage_threshold=0.8,
        late_share_flag=0.1,
        choice_rule="synthetic",
        selected_on="validation",
        manifest_sha256="0" * 64,
        cuts_sha256="0" * 64,
        calibration_cuts_sha256="0" * 64,
        baselines_config_sha256="0" * 64,
        gbm_config_sha256="0" * 64,
    )

    # Anomaly: three normal training files, standardized with their own first WINDOW_ROWS rows.
    frames = {
        f"x/{i}": make_recording(300, seed=i).assign(anomaly=0, changepoint=0) for i in range(3)
    }
    floor = fit_std_floor((sensors_only(f) for f in frames.values()), WINDOW_ROWS)
    prepared = prepare_files(frames, WINDOW_ROWS, floor)
    settings = IForestSettings(k=K, n_estimators=20, max_samples=64)
    forest = fit_iforest(prepared, settings)
    ranges = fit_ranges_from_training(prepared, K, SENSORS)
    standardized, scored, _ = prepared["x/0"]
    threshold = float(np.quantile(iforest_scores(forest, standardized, scored), 0.9))
    iforest = IForestConfig(
        k=K,
        n_estimators=20,
        max_samples=64,
        random_state=2026,
        sampling_seed=2026,
        rows_per_file=forest.rows_per_file,
        contamination="auto",
        max_features=1.0,
        bootstrap=False,
        threshold=threshold,
        sklearn_version="synthetic",
        std_floor={s: float(v) for s, v in floor.items()},
        floor_fraction=0.1,
        window_rows=WINDOW_ROWS,
        feature_set="synthetic",
        fit_rule="synthetic",
        objective="synthetic",
        selected_on="validation",
        manifest_sha256="0" * 64,
    )

    write_gbm_config(gbm, configs_dir / "rul_gbm.json")
    write_intervals_config(intervals, configs_dir / "rul_intervals.json")
    write_iforest_config(iforest, configs_dir / "iforest.json")
    _write_json(configs_dir / "rul_baselines.json", json.dumps({"synthetic": True}) + "\n")
    for name in (
        *manifest_module.FAMILIES["rul"]["splits"],
        *manifest_module.FAMILIES["anomaly"]["splits"],
    ):
        _write_json(splits_dir / name, json.dumps({"synthetic": name}) + "\n")

    write_models(
        models_dir, bundle, forest, ranges, configs_dir, splits_dir, "synthetic-commit", False
    )
    recording = make_recording(200, seed=99, shift_from=120)
    return World(
        root,
        models_dir,
        configs_dir,
        splits_dir,
        frame,
        bundle,
        gbm,
        intervals,
        forest,
        iforest,
        ranges,
        recording,
    )


@pytest.fixture
def tampered(world: World, tmp_path: Path) -> World:
    """A private copy of the world's folders that a test may change."""
    copies = {}
    for name in ("models", "configs", "splits"):
        copies[name] = tmp_path / name
        shutil.copytree(world.root / name, copies[name])
    return World(
        tmp_path,
        copies["models"],
        copies["configs"],
        copies["splits"],
        world.frame,
        world.bundle,
        world.gbm,
        world.intervals,
        world.forest,
        world.iforest,
        world.ranges,
        world.recording,
    )


@dataclass(frozen=True)
class NarrativeWorld:
    """Services, evidence and the pieces that made it, all from the synthetic world."""

    rul_result: object
    rul_explanation: object
    anomaly_rows: list  # AnomalyRowExplanation of two rows of the recording
    threshold: float
    base_score: float
    rul_evidence: dict
    anomaly_evidence: dict
    rul_explain: object
    anomaly_explain: object


@pytest.fixture(scope="session")
def narrative_world(world: World) -> NarrativeWorld:
    from telltale.narrative.evidence import TOP_N, anomaly_evidence, rul_evidence
    from telltale.serving.anomaly import AnomalyService
    from telltale.serving.explain import AnomalyExplainService, RulExplainService
    from telltale.serving.rul import RulService

    rul = RulService(world.bundle, world.gbm, world.intervals)
    rul_explain = RulExplainService(rul)
    anomaly = AnomalyService(world.forest, world.iforest)
    anomaly_explain = AnomalyExplainService(anomaly, world.ranges)
    engine = world.frame[(world.frame["unit"] == 1) & (world.frame["cycle"] <= 50)]
    history = engine[["cycle", *FEATURE_COLUMNS]].reset_index(drop=True)
    result, explanation = rul.predict(history), rul_explain.explain(history, TOP_N)
    explained = anomaly_explain.explain(world.recording, [125, 130], TOP_N)
    return NarrativeWorld(
        result,
        explanation,
        explained.rows,
        explained.threshold,
        explained.base_score,
        rul_evidence(result, explanation),
        anomaly_evidence(
            explained.rows[0], explained.threshold, len(SENSORS), explained.base_score
        ),
        rul_explain,
        anomaly_explain,
    )
