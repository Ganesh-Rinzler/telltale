"""TreeSHAP contributions for the Isolation Forest, in path length and in score units.

Mode (decided 2026-12-27): tree_path_dependent, which uses the cover counts stored in the trees
(training rows only) and needs no background. What shap explains for an Isolation Forest is the
mean path length h, so the raw contributions add up to h, not to our score:
    base h + sum(raw) = h_x                    (checked on every row; raises beyond TOLERANCE)
Our score is S(h) = 2^(-h / c), with c = c(max_samples_): it FALLS as h rises. Sign: a positive
raw contribution (a longer path) means LESS anomalous.

Two views are returned:
  path_length  the raw contributions with the sign flipped, so positive = shortens the path =
               more anomalous. In path-length units; these add exactly: -sum = h_base - h_x.
  score_units  a PROPORTIONAL RESCALING of the raw values, not exact SHAP values on the score
               (Shapley values of the nonlinear S would differ and are not computed):
                   r = (S(h_x) - S(h_base)) / (h_x - h_base);   score_units = raw * r
               r is negative, so positive = more anomalous. By construction
               S(h_base) + sum(score_units) = S(h_x). r is one number per row, so the ranking and
               the sign of each value (after the flip) equal those of path_length.
Row with h_x equal to h_base (|h_x - h_base| < FLAT_TOLERANCE): no division. The row is flagged
(rescale_flag True) and r is the local slope dS/dh at the base, -ln(2)/c * S(h_base); the sum
identity then holds only approximately.
S(h_base) is the score of the cover-weighted mean path length stored in the trees, not the mean
score of the training rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

from telltale.anomaly.iforest import FittedForest
from telltale.explain.support import (
    TOLERANCE,
    average_path_length,
    path_length_from_score,
    score_from_path_length,
)

FLAT_TOLERANCE = 1e-6


def rescale_factor(h_x: np.ndarray, h_base: float, psi: int) -> tuple[np.ndarray, np.ndarray]:
    """r per row and a flag for rows where h_x equals the base (no division there)."""
    h_x = np.asarray(h_x, dtype=float)
    flat = np.abs(h_x - h_base) < FLAT_TOLERANCE
    c = average_path_length(psi)
    slope = -np.log(2.0) / c * float(score_from_path_length(h_base, psi))
    gap = np.where(flat, 1.0, h_x - h_base)  # placeholder only: flagged rows are replaced below
    secant = (score_from_path_length(h_x, psi) - score_from_path_length(h_base, psi)) / gap
    return np.where(flat, slope, secant), flat


@dataclass(frozen=True)
class AnomalyExplanation:
    """Contributions for several rows, one column per window feature."""

    h_base: float
    base_score: float  # S(h_base)
    score: np.ndarray  # our score of each row (higher = more anomalous)
    path_length: pd.DataFrame  # positive = shortens the path = more anomalous
    score_units: pd.DataFrame  # proportional rescaling; positive = more anomalous
    rescale_flag: np.ndarray  # True where h_x equals h_base and no division was done

    def by_sensor(self, sensors: list[str], table: str = "score_units") -> pd.DataFrame:
        """Contributions added per sensor (its five features), signed."""
        frame = getattr(self, table)
        names = [sensor_of(name, sensors) for name in frame.columns]
        return frame.T.groupby(names, sort=False).sum().T

    def sensor_importance(self, sensors: list[str]) -> pd.DataFrame:
        """Per sensor, the sum of the absolute contributions of its features (score units)."""
        names = [sensor_of(name, sensors) for name in self.score_units.columns]
        return self.score_units.abs().T.groupby(names, sort=False).sum().T


def sensor_of(feature: str, sensors: list[str]) -> str:
    """The sensor a feature column belongs to: the raw column, or sensor_group_k."""
    if feature in sensors:
        return feature
    sensor = feature.rsplit("_", 2)[0]
    if sensor not in sensors:
        raise ValueError(f"Feature {feature!r} does not belong to a known sensor.")
    return sensor


class AnomalyExplainer:
    """Path-dependent TreeSHAP for the fitted Isolation Forest."""

    def __init__(self, fitted: FittedForest):
        self.fitted = fitted
        self.model = fitted.model
        self.psi = int(self.model.max_samples_)
        self._explainer = shap.TreeExplainer(self.model, feature_perturbation="tree_path_dependent")
        self.h_base = float(np.ravel(self._explainer.expected_value)[0])
        self.base_score = float(score_from_path_length(self.h_base, self.psi))

    def explain(self, x: pd.DataFrame) -> AnomalyExplanation:
        """x holds window features in the fitted column order."""
        if list(x.columns) != self.fitted.columns:
            raise ValueError("Feature columns differ from the fitted model.")
        raw = np.asarray(self._explainer.shap_values(x.to_numpy(), check_additivity=False))
        score = -np.asarray(self.model.score_samples(x.to_numpy()), dtype=float)
        h_x = path_length_from_score(score, self.psi)
        gap = float(np.max(np.abs(self.h_base + raw.sum(axis=1) - h_x)))
        if gap > TOLERANCE:
            raise ValueError(f"Contributions do not add up to the path length (gap {gap:.3e}).")
        r, flag = rescale_factor(h_x, self.h_base, self.psi)
        return AnomalyExplanation(
            h_base=self.h_base,
            base_score=self.base_score,
            score=score,
            path_length=pd.DataFrame(-raw, index=x.index, columns=x.columns),
            score_units=pd.DataFrame(raw * r[:, None], index=x.index, columns=x.columns),
            rescale_flag=flag,
        )
