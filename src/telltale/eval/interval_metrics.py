"""Coverage, width and interval score of RUL prediction intervals.

Inputs are one-dimensional arrays of the same non-zero length, one value per scored point: the
lower bound, the upper bound and the true RUL. true is always the uncapped true RUL, never a
capped training target.

- Coverage: share of points with lower <= true <= upper.
- Mean width: mean of upper - lower.
- Interval score (Gneiting & Raftery, 2007), mean over points, lower is better: the width, plus
  (2 / alpha) * (lower - true) if true < lower, plus (2 / alpha) * (true - upper) if
  true > upper. alpha is the share of misses the interval is meant to allow (0.1 for 90%).
- A miss is late if the truth is below the lower bound (the engine fails sooner than the whole
  interval says) and early if it is above the upper bound. Both shares are of the misses, not
  of all points, and are None when nothing is missed.

Coverage is never reported without width and score.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from telltale.eval.bands import OBSERVED_BANDS, TRUE_BANDS, Band, band_label, in_band

ALPHA = 0.1


@dataclass(frozen=True)
class IntervalMetrics:
    """Metrics of the intervals of one set of points."""

    n: int
    coverage: float
    mean_width: float
    interval_score: float
    n_misses: int
    late_share: float | None
    early_share: float | None


def _as_vector(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _checked(
    lower: ArrayLike, upper: ArrayLike, true: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo, up, t = _as_vector(lower, "lower"), _as_vector(upper, "upper"), _as_vector(true, "true")
    if not lo.shape == up.shape == t.shape:
        raise ValueError(f"lower, upper and true differ in length: {lo.size}, {up.size}, {t.size}.")
    crossed = int((lo > up).sum())
    if crossed:
        raise ValueError(f"lower is above upper at {crossed} points.")
    return lo, up, t


def interval_metrics(
    lower: ArrayLike, upper: ArrayLike, true: ArrayLike, alpha: float = ALPHA
) -> IntervalMetrics:
    """All metrics of one set of intervals."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    lo, up, t = _checked(lower, upper, true)
    width = up - lo
    below = np.maximum(lo - t, 0.0)  # distance the truth fell under the interval
    above = np.maximum(t - up, 0.0)
    score = width + (2.0 / alpha) * (below + above)
    n_late, n_early = int((below > 0).sum()), int((above > 0).sum())
    misses = n_late + n_early
    return IntervalMetrics(
        n=t.size,
        coverage=float(1.0 - misses / t.size),
        mean_width=float(width.mean()),
        interval_score=float(score.mean()),
        n_misses=misses,
        late_share=n_late / misses if misses else None,
        early_share=n_early / misses if misses else None,
    )


def metrics_by_band(
    values: ArrayLike,
    bands: Sequence[Band],
    lower: ArrayLike,
    upper: ArrayLike,
    true: ArrayLike,
    alpha: float = ALPHA,
) -> list[tuple[str, IntervalMetrics | None]]:
    """(label, metrics) per band of values; None for an empty band.

    values is what the points are grouped by (true RUL or observed cycles), one per point.
    Every point must fall in exactly one band.
    """
    lo, up, t = _checked(lower, upper, true)
    v = _as_vector(values, "values")
    if v.shape != t.shape:
        raise ValueError(f"values and true differ in length: {v.size} and {t.size}.")
    masks = [np.array([in_band(x, band) for x in v], dtype=bool) for band in bands]
    if not (np.sum(masks, axis=0) == 1).all():
        raise ValueError("Every point must fall in exactly one band.")
    return [
        (band_label(band), interval_metrics(lo[m], up[m], t[m], alpha) if m.any() else None)
        for band, m in zip(bands, masks, strict=True)
    ]


def _share(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def _row(label: str, m: IntervalMetrics | None) -> str:
    if m is None:
        return f"| {label} | 0 | - | - | - | - | - | - |"
    return (
        f"| {label} | {m.n} | {m.coverage:.1%} | {m.mean_width:.2f} | {m.interval_score:.2f} "
        f"| {m.n_misses} | {_share(m.late_share)} | {_share(m.early_share)} |"
    )


def interval_table(
    lower: ArrayLike,
    upper: ArrayLike,
    true: ArrayLike,
    observed: ArrayLike,
    alpha: float = ALPHA,
) -> str:
    """Markdown table: all points first, then the true-RUL bands, then the observed bands."""
    lines = [
        "| points | n | coverage | mean width | interval score | misses | late | early |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("all", interval_metrics(lower, upper, true, alpha)),
    ]
    for title, values, bands in (
        ("true RUL", true, TRUE_BANDS),
        ("cycles observed", observed, OBSERVED_BANDS),
    ):
        for label, m in metrics_by_band(values, bands, lower, upper, true, alpha):
            lines.append(_row(f"{title} {label}", m))
    lines.append("")
    lines.append(
        f"Target coverage {1 - alpha:.0%}. Interval score: lower is better. Late: truth below the "
        "lower bound; early: truth above the upper bound (shares of the misses). Scored against "
        "the uncapped true RUL."
    )
    return "\n".join(lines)
