"""Isolation Forest alarms for one SKAB recording (protocol C).

The recording is standardized with its own first window_rows rows and the stored std floor, those
rows are never scored, and every later row gets a score (higher = more anomalous) and an alarm
when score >= the threshold chosen on validation. All of it through the offline functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from telltale.anomaly.iforest import FittedForest, iforest_scores
from telltale.anomaly.iforest_config import IForestConfig
from telltale.anomaly.preprocess import standardize_file
from telltale.data.skab import SENSOR_COLUMNS
from telltale.serving.errors import InputError

SENSORS: list[str] = list(SENSOR_COLUMNS.values())
FILE = "iforest.joblib"


def save_forest(fitted: FittedForest, models_dir: Path) -> None:
    joblib.dump(fitted, Path(models_dir) / FILE)


def load_forest(models_dir: Path) -> FittedForest:
    """Call only after verify_manifest passed: unpickling runs code."""
    return joblib.load(Path(models_dir) / FILE)


@dataclass(frozen=True)
class AnomalyResult:
    times: pd.DatetimeIndex  # of the scored rows
    scores: np.ndarray
    alarms: np.ndarray  # bool
    rows_not_scored: int
    threshold: float


class AnomalyService:
    def __init__(self, fitted: FittedForest, config: IForestConfig):
        if fitted.settings.k != config.k:
            raise ValueError("iforest.json and the fitted forest disagree on k.")
        self.fitted = fitted
        self.threshold = float(config.threshold)
        self.window_rows = config.window_rows
        self.std_floor = pd.Series(config.std_floor, dtype=float)

    def score(self, recording: pd.DataFrame) -> AnomalyResult:
        """recording: increasing datetime index, the 8 sensor columns, more rows than the window."""
        sensors = recording[SENSORS]
        if len(sensors) <= self.window_rows:
            raise InputError(
                f"a recording needs more than the {self.window_rows}-row window; got {len(sensors)}"
            )
        with np.errstate(over="ignore", invalid="ignore"):
            standardized, scored = standardize_file(sensors, self.window_rows, self.std_floor)
        if not np.isfinite(standardized.to_numpy(dtype=float)).all():
            raise InputError("a sensor value is too large to be standardized")
        scores = iforest_scores(self.fitted, standardized, scored)
        return AnomalyResult(
            times=pd.DatetimeIndex(recording.index[scored]),
            scores=scores,
            alarms=scores >= self.threshold,
            rows_not_scored=int((~scored).sum()),
            threshold=self.threshold,
        )
