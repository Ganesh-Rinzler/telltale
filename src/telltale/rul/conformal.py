"""Split conformal intervals around the Stage 2 gradient boosting point prediction.

Calibration: the absolute error of the model at one cut per calibration engine. The half-width q
is the k-th smallest of those n errors, k = ceil((n + 1) * (1 - alpha)); the interval is
prediction +/- q. If a new point is exchangeable with the calibration points, it falls inside
with probability at least 1 - alpha. Errors are taken against the uncapped true RUL.

Both bounds are clipped at 0: true RUL is never negative, so this cannot lose coverage.

The threshold, the late-miss flag and alpha were fixed on 2026-12-21, before any interval was
computed. Calibration engines are used only here, to calibrate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from telltale.data import cuts as cuts_module
from telltale.eval.interval_metrics import ALPHA
from telltale.rul import final_eval as fe

COVERAGE_THRESHOLD = 0.80  # pooled validation coverage a method needs to qualify
LATE_SHARE_FLAG = 0.10  # late misses as a share of all points; reported, never a condition


def conformal_rank(n: int, alpha: float = ALPHA) -> int:
    """k = ceil((n + 1) * (1 - alpha)); raise if it exceeds n (no finite interval)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    # Rounded first, so that float error cannot push a whole number up to the next one.
    k = math.ceil(round((n + 1) * (1 - alpha), 9))
    if k > n:
        raise ValueError(
            f"{n} calibration points are too few for alpha={alpha}: rank {k} exceeds {n}."
        )
    return k


def conformal_quantile(scores: ArrayLike, alpha: float = ALPHA) -> float:
    """The k-th smallest calibration score (no interpolation)."""
    array = np.asarray(scores, dtype=float)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError("scores must be a one-dimensional array of finite values.")
    k = conformal_rank(array.size, alpha)
    return float(np.sort(array)[k - 1])


def absolute_residuals(pred: ArrayLike, true: ArrayLike) -> np.ndarray:
    """|true - pred|, with true the uncapped true RUL."""
    p, t = np.asarray(pred, dtype=float), np.asarray(true, dtype=float)
    if p.shape != t.shape:
        raise ValueError("pred and true differ in shape.")
    return np.abs(t - p)


def split_intervals(pred: ArrayLike, q: float) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) = prediction -/+ q, both clipped at 0."""
    if not (math.isfinite(q) and q >= 0):
        raise ValueError("q must be a finite number of at least 0.")
    p = np.asarray(pred, dtype=float)
    return np.maximum(p - q, 0.0), np.maximum(p + q, 0.0)


def check_calibration_cuts(doc: Mapping[str, Any]) -> list[str]:
    """Problems unless the (already validated) cuts file is a one-cut calibration file."""
    problems = []
    if list(doc["cuts"]) != ["calibration"]:
        problems.append(f"cuts file holds {list(doc['cuts'])}, not the calibration split")
    if doc["protocol"]["cuts_per_engine"] != cuts_module.CALIBRATION_CUTS_PER_ENGINE:
        problems.append("calibration needs exactly one cut per engine")
    return problems


def calibration_scores(
    models: fe.Models,
    frame: pd.DataFrame,
    cuts: Mapping[int, list[int]],
    lifetimes: Mapping[int, int],
) -> np.ndarray:
    """One absolute residual of gradient boosting per calibration engine, at its cut.

    Only the rows of the engines in cuts are read, and features look backwards only.
    """
    points = fe.cut_points_of(cuts, lifetimes)
    rows = frame[frame["unit"].isin(list(cuts))]
    pred = fe.predict_models(models, rows, points)[fe.GBM]
    return absolute_residuals(pred, points.true_rul)
