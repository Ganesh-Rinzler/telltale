"""TreeSHAP contributions for the RUL point model.

Mode (decided 2026-12-27): tree_path_dependent, which uses the cover counts stored in the trees
(fit rows only) and needs no background; shap's interventional mode is not additive for this
model type. Contributions are in cycles, on the capped-target scale of the point model, one per
window feature (sensor__statistic). For every row: base value + sum of contributions = the
model's prediction (not clipped); explain() raises if that is off by more than TOLERANCE.
This explains the point model only. The CQR interval comes from two other models and is not
explained.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingRegressor

TOLERANCE = 1e-6
SEPARATOR = "__"


@dataclass(frozen=True)
class RulExplanation:
    """Contributions for several rows: one column per window feature, in cycles."""

    base_value: float
    contributions: pd.DataFrame  # rows x features, same index as the explained rows
    prediction: np.ndarray  # model.predict of the same rows

    def by_sensor(self) -> pd.DataFrame:
        """The same contributions with each sensor's statistics added (coarser, same total)."""
        sensors = [name.rsplit(SEPARATOR, 1)[0] for name in self.contributions.columns]
        return self.contributions.T.groupby(sensors, sort=False).sum().T


class RulExplainer:
    """Path-dependent TreeSHAP for a fitted HistGradientBoostingRegressor."""

    def __init__(self, model: HistGradientBoostingRegressor):
        self.model = model
        self._explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        self.base_value = float(np.ravel(self._explainer.expected_value)[0])

    def explain(self, x: pd.DataFrame) -> RulExplanation:
        """Contributions of every row of x (window features in the model's column order)."""
        values = np.asarray(self._explainer.shap_values(x.to_numpy(), check_additivity=False))
        prediction = np.asarray(self.model.predict(x), dtype=float)
        gap = float(np.max(np.abs(self.base_value + values.sum(axis=1) - prediction)))
        if gap > TOLERANCE:
            raise ValueError(f"Contributions do not add up to the prediction (gap {gap:.3e}).")
        return RulExplanation(
            self.base_value, pd.DataFrame(values, index=x.index, columns=x.columns), prediction
        )


def top_features(contributions: pd.Series, n: int = 3) -> list[tuple[str, float]]:
    """The n largest contributions by absolute value, as (name, cycles); ties by name."""
    if n < 1:
        raise ValueError("n must be at least 1.")
    order = sorted(contributions.items(), key=lambda item: (-abs(item[1]), item[0]))
    return [(str(name), float(value)) for name, value in order[:n]]
