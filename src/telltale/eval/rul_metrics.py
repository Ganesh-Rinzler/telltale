"""RMSE and the NASA scoring function for RUL predictions, and the constant reference.

Inputs are one-dimensional float arrays of the same non-zero length, one value per scored
point: on the official test set one point per engine (its last recorded cycle); on validation
engines one point per frozen cut. Predictions are compared with the uncapped true RUL, never
with a capped one: the cap belongs to training targets only.

With d = predicted RUL - true RUL (Saxena et al., 2008), each point costs
    e^(-d/13) - 1   if d < 0   (early: the engine lasts longer than predicted)
    e^(d/10) - 1    if d >= 0  (late: the engine fails sooner than predicted)
so a late prediction costs more than an early one of the same size. nasa_score reports the sum
(total) and the total divided by the number of points (mean). The total grows with the number of
points, so compare totals only between sets of the same size; the mean is comparable.

Constant reference (decided 2026-12-15): the mean capped training target over every row of the
fit engines, the same number for every point. Report it as the first row of every results table,
with each model's difference to it (model minus reference; negative is better on every column).
The reference depends on the cap, so a table belongs to one cap.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

EARLY_SCALE = 13.0
LATE_SCALE = 10.0


@dataclass(frozen=True)
class NasaScore:
    """NASA score as a sum over points and as the mean per point."""

    total: float
    mean: float


@dataclass(frozen=True)
class RulScores:
    """RMSE and NASA score of one set of predictions."""

    rmse: float
    nasa: NasaScore


def _as_vector(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _errors(pred: ArrayLike, true: ArrayLike) -> np.ndarray:
    """d = pred - true, after checking both inputs."""
    p, t = _as_vector(pred, "pred"), _as_vector(true, "true")
    if p.shape != t.shape:
        raise ValueError(f"pred and true differ in length: {p.size} and {t.size}.")
    return p - t


def rmse(pred: ArrayLike, true: ArrayLike) -> float:
    """Root mean squared error."""
    d = _errors(pred, true)
    return float(np.sqrt(np.mean(d**2)))


def nasa_score(pred: ArrayLike, true: ArrayLike) -> NasaScore:
    """NASA scoring function: total over points and mean per point (lower is better)."""
    d = _errors(pred, true)
    cost = np.where(d < 0, np.exp(-d / EARLY_SCALE) - 1.0, np.exp(d / LATE_SCALE) - 1.0)
    return NasaScore(total=float(cost.sum()), mean=float(cost.mean()))


def score_rul(pred: ArrayLike, true: ArrayLike) -> RulScores:
    """RMSE and NASA score together."""
    return RulScores(rmse=rmse(pred, true), nasa=nasa_score(pred, true))


def constant_reference(fit_targets: ArrayLike) -> float:
    """Mean of the capped training target over the rows of the fit engines.

    Pass the capped target of every row of every fit engine (not one value per engine), so
    longer engines weigh more, as their rows do in training.
    """
    return float(_as_vector(fit_targets, "fit_targets").mean())


def reference_predictions(value: float, n: int) -> np.ndarray:
    """The constant reference as predictions for n points."""
    if n <= 0:
        raise ValueError("n must be positive.")
    return np.full(n, float(value))


def rul_results_table(
    true: ArrayLike,
    predictions: Mapping[str, ArrayLike],
    reference_value: float,
    reference_name: str = "constant reference",
) -> str:
    """Markdown table: the reference row first, then one row per model, with differences.

    The differences are model minus reference on RMSE, NASA total and NASA mean, so a negative
    number means better than the reference. true is the uncapped true RUL of the scored points.
    """
    if reference_name in predictions:
        raise ValueError(f"{reference_name!r} is reserved for the reference row.")
    true_vector = _as_vector(true, "true")
    reference = score_rul(reference_predictions(reference_value, true_vector.size), true_vector)

    header = (
        "| model | RMSE | NASA total | NASA mean | RMSE vs ref | NASA total vs ref "
        "| NASA mean vs ref |"
    )
    lines = [header, "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines.append(
        f"| {reference_name} | {reference.rmse:.2f} | {reference.nasa.total:,.1f} "
        f"| {reference.nasa.mean:,.2f} | - | - | - |"
    )
    for name, pred in predictions.items():
        s = score_rul(pred, true_vector)
        lines.append(
            f"| {name} | {s.rmse:.2f} | {s.nasa.total:,.1f} | {s.nasa.mean:,.2f} "
            f"| {s.rmse - reference.rmse:+.2f} | {s.nasa.total - reference.nasa.total:+,.1f} "
            f"| {s.nasa.mean - reference.nasa.mean:+,.2f} |"
        )
    lines.append("")
    lines.append(
        "Differences are model minus reference; negative is better. Scored against the "
        "uncapped true RUL."
    )
    return "\n".join(lines)
