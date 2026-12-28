"""Explanations of one RUL prediction or of chosen rows of one SKAB recording, for the API.

A thin layer over the Stage 4 explainers (telltale.explain): it takes the same inputs the
prediction and scoring services take, goes through their `features` / `prepare` steps (so the
features are exactly the ones that were scored), and returns plain dataclasses. Nothing is fitted
or stored here, and the training data is not needed: the deviation ranges come from a file the
build wrote from the training files.

Mode: tree_path_dependent TreeSHAP for both models (decided 2026-12-27; interventional mode is
not additive for the RUL model). The RUL contributions explain the point model only, in cycles on
the capped-target scale; the interval comes from two other models and is not explained. The
anomaly contributions are a proportional rescaling of path-length SHAP values (see
telltale.explain.anomaly_shap), positive = more anomalous.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from telltale.explain.anomaly_shap import AnomalyExplainer, sensor_of
from telltale.explain.deviation import DeviationRanges, deviation, inside, ranked_outside
from telltale.explain.rul_shap import SEPARATOR, RulExplainer, top_features
from telltale.serving.anomaly import SENSORS, AnomalyService
from telltale.serving.errors import InputError
from telltale.serving.rul import SHORT_HISTORY_CYCLES, SHORT_HISTORY_NOTE, RulService

RUL_METHOD = "TreeSHAP, tree_path_dependent"
RUL_UNITS = "cycles, capped-target scale; point model only"
ANOMALY_METHOD = "TreeSHAP, tree_path_dependent, on the Isolation Forest path length"
ANOMALY_UNITS = (
    "score units, a proportional rescaling of path-length SHAP values, not exact SHAP on the "
    "score; positive = more anomalous"
)
DEVIATION_CONVENTION = (
    "normal range = 0.5th to 99.5th percentile of the normal training rows, in standardized "
    "units; deviation in range widths outside it (0 = inside)"
)
# No numbers here on purpose: the numbers live in the report, which Ganesh reproduces.
FAITHFULNESS_NOTE = (
    "Faithfulness of these rankings was checked on validation data, replacing one model input "
    "column at a time; it held at that column level and is weaker when features are grouped by "
    "sensor, so read the sensor view with more caution (see "
    "reports/stage4_validation_faithfulness.md). It shows that the model's output depends on "
    "these inputs, not that they cause the failure or the alarm."
)
RUL_NOTE = "The interval comes from other models and is not explained."
ANOMALY_NOTE = (
    "Contributions are a proportional rescaling of path-length values to score units, which "
    "keeps their ranking and sign and makes them add up to the score; the sensor deviation "
    "view is a separate, model-free comparison with the normal training range."
)


@dataclass(frozen=True)
class RulFeature:
    name: str
    sensor: str
    statistic: str
    value: float  # the standardized window feature
    contribution: float  # cycles


@dataclass(frozen=True)
class RulExplanationResult:
    point: float
    base_value: float
    features: list[RulFeature]  # the top_n by absolute contribution
    other_contribution: float
    n_other: int
    sensors: list[tuple[str, float]]  # all sensors, statistics added, by absolute contribution
    notes: tuple[str, ...]


class RulExplainService:
    """Path-dependent TreeSHAP on the features a RulService predicts from."""

    def __init__(self, rul: RulService):
        self.rul = rul
        self._explainer = RulExplainer(rul.bundle.point)

    def explain(self, history: pd.DataFrame, top_n: int) -> RulExplanationResult:
        features = self.rul.features(history)
        explanation = self._explainer.explain(features)
        contributions = explanation.contributions.iloc[0]
        values = features.iloc[0]
        top = top_features(contributions, top_n)
        by_sensor = explanation.by_sensor().iloc[0]
        sensors = [(name, value) for name, value in top_features(by_sensor, len(by_sensor))]
        listed = []
        for name, contribution in top:
            sensor, statistic = name.rsplit(SEPARATOR, 1)
            listed.append(RulFeature(name, sensor, statistic, float(values[name]), contribution))
        notes = [FAITHFULNESS_NOTE, RUL_NOTE]
        if len(history) <= SHORT_HISTORY_CYCLES:
            notes.append(SHORT_HISTORY_NOTE)
        return RulExplanationResult(
            point=float(explanation.prediction[0]),
            base_value=explanation.base_value,
            features=listed,
            other_contribution=float(contributions.sum() - sum(f.contribution for f in listed)),
            n_other=len(contributions) - len(listed),
            sensors=sensors,
            notes=tuple(notes),
        )


@dataclass(frozen=True)
class AnomalyFeature:
    name: str
    sensor: str
    group: str  # raw, mean, std, slope or dev
    value: float
    contribution: float  # score units
    path_length_contribution: float


@dataclass(frozen=True)
class AnomalySensor:
    sensor: str
    contribution: float  # signed sum of its features, score units
    importance: float  # sum of the absolute contributions of its features


@dataclass(frozen=True)
class AnomalyRowExplanation:
    row_index: int  # position in the recording that was sent
    time: pd.Timestamp
    score: float
    alarm: bool
    rescale_flag: bool
    features: list[AnomalyFeature]  # the top_n by absolute contribution
    other_contribution: float
    n_other: int
    sensors: list[AnomalySensor]  # all sensors, by importance
    outside: list[tuple[str, float]]  # sensors beyond their normal range, signed range widths
    n_inside: int


@dataclass(frozen=True)
class AnomalyExplanationResult:
    base_score: float
    threshold: float
    n_alarm_rows: int  # over the whole recording, to check against the stored run
    rows: list[AnomalyRowExplanation]
    notes: tuple[str, ...]


def feature_group(name: str) -> str:
    """raw for a sensor column, else the group in sensor_group_k."""
    return "raw" if name in SENSORS else name.rsplit("_", 2)[1]


def check_row_indexes(row_indexes: list[int], n_rows: int, rows_not_scored: int) -> None:
    """Each index must be a distinct scored row of the recording. Raises InputError."""
    if len(set(row_indexes)) != len(row_indexes):
        raise InputError("row_indexes must be distinct")
    for index in row_indexes:
        if index < rows_not_scored:
            raise InputError(
                f"row {index} is one of the first {rows_not_scored} rows, which are never scored"
            )
        if index >= n_rows:
            raise InputError(f"row {index} is past the end of the recording ({n_rows} rows)")


class AnomalyExplainService:
    """Path-dependent TreeSHAP and the deviation view for chosen rows of one recording."""

    def __init__(self, anomaly: AnomalyService, ranges: DeviationRanges):
        if list(ranges.lo.index) != SENSORS:
            raise ValueError("The deviation ranges are not for the 8 SKAB sensors, in order.")
        self.anomaly = anomaly
        self.ranges = ranges
        self._explainer = AnomalyExplainer(anomaly.fitted)

    def explain(
        self, recording: pd.DataFrame, row_indexes: list[int], top_n: int
    ) -> AnomalyExplanationResult:
        """recording as for AnomalyService.score; row_indexes are positions in it."""
        prepared = self.anomaly.prepare(recording)
        check_row_indexes(row_indexes, len(recording), prepared.rows_not_scored)
        features = self.anomaly.features(prepared)
        scores = -self.anomaly.fitted.model.score_samples(features.to_numpy())
        alarms = scores >= self.anomaly.threshold
        offsets = [i - prepared.rows_not_scored for i in row_indexes]
        chosen = features.iloc[offsets]
        explanation = self._explainer.explain(chosen)
        if not np.allclose(explanation.score, scores[offsets], rtol=0.0, atol=1e-12):
            raise ValueError("The explained scores differ from the scores of the recording.")
        importance = explanation.sensor_importance(SENSORS)
        signed = explanation.by_sensor(SENSORS)
        deviations = deviation(prepared.standardized.iloc[row_indexes][SENSORS], self.ranges)
        rows = []
        for position, (row_index, offset) in enumerate(zip(row_indexes, offsets, strict=True)):
            units = explanation.score_units.iloc[position]
            lengths = explanation.path_length.iloc[position]
            values = chosen.iloc[position]
            listed = [
                AnomalyFeature(
                    name,
                    sensor_of(name, SENSORS),
                    feature_group(name),
                    float(values[name]),
                    contribution,
                    float(lengths[name]),
                )
                for name, contribution in top_features(units, top_n)
            ]
            ranking = top_features(importance.iloc[position], len(SENSORS))
            row_deviation = deviations.iloc[position]
            rows.append(
                AnomalyRowExplanation(
                    row_index=row_index,
                    time=pd.Timestamp(recording.index[row_index]),
                    score=float(scores[offset]),
                    alarm=bool(alarms[offset]),
                    rescale_flag=bool(explanation.rescale_flag[position]),
                    features=listed,
                    other_contribution=float(units.sum() - sum(f.contribution for f in listed)),
                    n_other=len(units) - len(listed),
                    sensors=[
                        AnomalySensor(name, float(signed.iloc[position][name]), value)
                        for name, value in ranking
                    ],
                    outside=ranked_outside(row_deviation),
                    n_inside=len(inside(row_deviation)),
                )
            )
        return AnomalyExplanationResult(
            base_score=explanation.base_score,
            threshold=self.anomaly.threshold,
            n_alarm_rows=int(alarms.sum()),
            rows=rows,
            notes=(FAITHFULNESS_NOTE, ANOMALY_NOTE),
        )
