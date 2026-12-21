"""Split conformal and conformalized quantile regression (CQR) intervals for FD001 RUL.

Calibration: the absolute error of the model at one cut per calibration engine. The half-width q
is the k-th smallest of those n errors, k = ceil((n + 1) * (1 - alpha)); the interval is
prediction +/- q. If a new point is exchangeable with the calibration points, it falls inside
with probability at least 1 - alpha. Errors are taken against the uncapped true RUL.

CQR (Romano et al., 2019): two quantile gradient boosting models give lo(x) and hi(x). The
calibration score is max(lo - y, y - hi), Q its k-th smallest, and the interval
[lo - Q, hi + Q]; Q may be negative. The quantile models use the features, cap and settings of
configs/rul_gbm.json with only the loss changed, are fitted on fit engines and are not tuned.

Crossed bounds are handled twice and both are counted. Raw quantiles with lo > hi are sorted per
point, on calibration and scored points alike, so sorting is part of the method. If a negative Q
still leaves the lower bound above the upper one, the interval is empty; both bounds are set to
the midpoint, which adds a point to an empty set and so cannot lose coverage.

Both bounds are clipped at 0: true RUL is never negative, so this cannot lose coverage.

The threshold, the late-miss flag and alpha were fixed on 2026-12-21, before any interval was
computed. Calibration engines are used only here, to calibrate.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.ensemble import HistGradientBoostingRegressor

from telltale.data import cuts as cuts_module
from telltale.eval.interval_metrics import ALPHA, interval_metrics
from telltale.rul import final_eval as fe
from telltale.rul.baselines import capped_target
from telltale.rul.features import FeatureSpec, transform
from telltale.rul.gbm import FIXED_PARAMS, GbmSettings

COVERAGE_THRESHOLD = 0.80  # pooled validation coverage a method needs to qualify
LATE_SHARE_FLAG = 0.10  # late misses as a share of all points; reported, never a condition
QUANTILES: tuple[float, float] = (0.05, 0.95)
SPLIT, CQR = "split_conformal", "cqr"
SIMPLICITY: tuple[str, ...] = (SPLIT, CQR)  # an exact tie goes to the earlier one
TIE_RTOL = 1e-9
NEAR_TIE_REL = 0.05  # a score margin under this is reported as within noise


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


# --- quantile models ---


def quantile_model_params(quantile: float) -> dict[str, Any]:
    """The arguments of one quantile model: the point model's, with the loss changed."""
    return {**FIXED_PARAMS, "loss": "quantile", "quantile": quantile}


def fit_quantile_models(
    frame: pd.DataFrame, fit_units: Iterable[int], spec: FeatureSpec, settings: GbmSettings
) -> tuple[HistGradientBoostingRegressor, HistGradientBoostingRegressor]:
    """The low and high quantile models, on every cycle of every fit engine, capped target."""
    units = sorted({int(u) for u in fit_units})
    rows = frame[frame["unit"].isin(units)]
    x = transform(rows, spec, settings.k)
    rul = rows.set_index(["unit", "cycle"])["rul"].loc[x.index].to_numpy(dtype=float)
    y = capped_target(rul, settings.cap)
    low, high = (
        HistGradientBoostingRegressor(
            learning_rate=settings.learning_rate,
            max_leaf_nodes=settings.max_leaf_nodes,
            **quantile_model_params(quantile),
        ).fit(x, y)
        for quantile in QUANTILES
    )
    return low, high


def predict_quantiles(
    models: tuple[HistGradientBoostingRegressor, HistGradientBoostingRegressor],
    spec: FeatureSpec,
    k: int,
    frame: pd.DataFrame,
    points: fe.Points,
) -> tuple[np.ndarray, np.ndarray]:
    """Raw low and high predictions at the points, from rows up to each point's cycle."""
    rows = frame[frame["unit"].isin(np.unique(points.units))]
    x = transform(rows, spec, k).loc[points.keys()]
    low, high = (np.asarray(model.predict(x), dtype=float) for model in models)
    return low, high


# --- CQR ---


def sort_quantiles(low: ArrayLike, high: ArrayLike) -> tuple[np.ndarray, np.ndarray, int]:
    """(smaller, larger) per point, and how many points had low > high."""
    lo, hi = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    if lo.shape != hi.shape:
        raise ValueError("low and high differ in shape.")
    return np.minimum(lo, hi), np.maximum(lo, hi), int((lo > hi).sum())


def cqr_scores(low: ArrayLike, high: ArrayLike, true: ArrayLike) -> np.ndarray:
    """max(low - y, y - high): positive outside the band, negative inside. low <= high."""
    lo, hi = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    t = np.asarray(true, dtype=float)
    return np.maximum(lo - t, t - hi)


def cqr_intervals(low: ArrayLike, high: ArrayLike, q: float) -> tuple[np.ndarray, np.ndarray, int]:
    """[low - q, high + q] clipped at 0, and how many points q crossed (set to the midpoint)."""
    if not math.isfinite(q):
        raise ValueError("Q must be finite.")
    lower = np.asarray(low, dtype=float) - q
    upper = np.asarray(high, dtype=float) + q
    crossed = lower > upper
    middle = (lower + upper) / 2
    lower, upper = np.where(crossed, middle, lower), np.where(crossed, middle, upper)
    return np.maximum(lower, 0.0), np.maximum(upper, 0.0), int(crossed.sum())


@dataclass(frozen=True)
class CqrResult:
    q: float
    lower: np.ndarray
    upper: np.ndarray
    raw_crossed_calibration: int
    raw_crossed_scored: int
    collapsed_scored: int


def calibrate_cqr(
    calibration_low: ArrayLike,
    calibration_high: ArrayLike,
    calibration_true: ArrayLike,
    low: ArrayLike,
    high: ArrayLike,
    alpha: float = ALPHA,
) -> CqrResult:
    """Q from the calibration points (raw quantiles), and the intervals of the scored points."""
    cal_low, cal_high, crossed_calibration = sort_quantiles(calibration_low, calibration_high)
    q = conformal_quantile(cqr_scores(cal_low, cal_high, calibration_true), alpha)
    lo, hi, crossed_scored = sort_quantiles(low, high)
    lower, upper, collapsed = cqr_intervals(lo, hi, q)
    return CqrResult(q, lower, upper, crossed_calibration, crossed_scored, collapsed)


# --- choosing a method ---


def choose_method(results: Mapping[str, tuple[float, float]]) -> str | None:
    """results: method -> (pooled coverage, pooled interval score).

    Among methods with coverage >= COVERAGE_THRESHOLD the lowest score wins; an exact tie
    (relative TIE_RTOL) goes to the simpler method. None if no method qualifies.
    """
    qualified = {
        name: score for name, (coverage, score) in results.items() if coverage >= COVERAGE_THRESHOLD
    }
    if not qualified:
        return None
    best = min(qualified.values())
    tied = [n for n, s in qualified.items() if math.isclose(s, best, rel_tol=TIE_RTOL)]
    return min(tied, key=SIMPLICITY.index)


def engine_wins(
    units: ArrayLike,
    true: ArrayLike,
    first: tuple[np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray],
) -> tuple[int, int]:
    """Engines on which each of two methods has the lower mean interval score."""
    ids, t = np.asarray(units), np.asarray(true, dtype=float)
    wins = [0, 0]
    for unit in np.unique(ids):
        mask = ids == unit
        a, b = (
            interval_metrics(lower[mask], upper[mask], t[mask]).interval_score
            for lower, upper in (first, second)
        )
        if not math.isclose(a, b, rel_tol=TIE_RTOL):
            wins[int(b < a)] += 1
    return wins[0], wins[1]
