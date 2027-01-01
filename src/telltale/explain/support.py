"""Does shap's TreeExplainer accept our fitted models, and do its values add up?

Mode (decided 2026-12-27): tree_path_dependent TreeSHAP, which uses the cover counts stored in the
trees (fit rows only) and needs no background. shap 0.54.1's interventional mode is not additive
for HistGradientBoostingRegressor, so its values would not be SHAP values (see decisions.md).

Additivity is the minimum a SHAP value must satisfy: expected value + sum of a row's
contributions = the model output being explained. For the RUL model the output is
model.predict. For the Isolation Forest the output shap explains is the forest's mean path
length h; our score is -score_samples = 2^(-h / c(psi)), a decreasing nonlinear function of h
(sklearn: score_samples = -2^(-mean depth / c(max_samples_))). So the check compares the raw
sum with h, -h, the score and -score, and reports which (if any) it equals.

Sign: the raw output is the path length, so a positive raw contribution (a longer path) means
LESS anomalous; our score is higher for more anomalous rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import shap

EULER_GAMMA = 0.5772156649015329
TOLERANCE = 1e-6


def average_path_length(n: float) -> float:
    """c(n): the mean path length of an unsuccessful search in a binary tree of n points."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + EULER_GAMMA) - 2.0 * (n - 1.0) / n


def path_length_from_score(score: np.ndarray, psi: int) -> np.ndarray:
    """Mean path length h recovered from our score: score = 2^(-h / c(psi))."""
    return -average_path_length(psi) * np.log2(np.asarray(score, dtype=float))


def score_from_path_length(h: np.ndarray, psi: int) -> np.ndarray:
    """Our score from a mean path length."""
    return 2.0 ** (-np.asarray(h, dtype=float) / average_path_length(psi))


@dataclass(frozen=True)
class AdditivityResult:
    """One model. error is set (and the rest empty) if shap refused."""

    model: str
    n_rows: int = 0
    expected_value: float = float("nan")
    max_abs_diff: dict[str, float] = field(default_factory=dict)  # target name -> max |diff|
    error: str | None = None

    def matches(self) -> list[str]:
        """Targets the raw sum equals within TOLERANCE."""
        return [name for name, diff in self.max_abs_diff.items() if diff <= TOLERANCE]

    @property
    def passed(self) -> bool:
        return self.error is None and bool(self.matches())


def _raw_sum(model, x: pd.DataFrame) -> tuple[np.ndarray, float]:
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    values = explainer.shap_values(x.to_numpy(), check_additivity=False)
    expected = float(np.ravel(explainer.expected_value)[0])
    return expected + np.asarray(values).sum(axis=1), expected


def check_rul(model, x: pd.DataFrame) -> AdditivityResult:
    """Raw sum against model.predict."""
    try:
        total, expected = _raw_sum(model, x)
    except Exception as error:  # shap refuses in several ways; the message is the finding
        return AdditivityResult("rul", error=f"{type(error).__name__}: {error}")
    diff = float(np.max(np.abs(total - np.asarray(model.predict(x), dtype=float))))
    return AdditivityResult("rul", len(x), expected, {"prediction": diff})


def check_forest(model, x: pd.DataFrame) -> AdditivityResult:
    """Raw sum against h, -h, our score and -score (see the module docstring)."""
    try:
        total, expected = _raw_sum(model, x)
    except Exception as error:
        return AdditivityResult("anomaly", error=f"{type(error).__name__}: {error}")
    score = -np.asarray(model.score_samples(x.to_numpy()), dtype=float)
    h = path_length_from_score(score, int(model.max_samples_))
    diffs = {
        "path length h": total - h,
        "-h": total + h,
        "score": total - score,
        "-score": total + score,
    }
    return AdditivityResult(
        "anomaly",
        len(x),
        expected,
        {name: float(np.max(np.abs(d))) for name, d in diffs.items()},
    )
