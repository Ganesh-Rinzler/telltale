"""The sensor-deviation view: how far each sensor is outside its normal training range.

A simpler second view next to SHAP. It is not an attribution and involves no model. Fitted on
training files only (decided 2026-12-27): the standardized sensor values of the equal-weight
normal fit rows of the training files (the rows the forest was fitted on), each file standardized
with its own first window_rows rows (protocol C). Nothing comes from a validation or test file.

Normal range of a sensor: the 0.5th to 99.5th percentile of those values (a fixed convention,
not tuned). For a standardized value x:
    above the range   (x - hi) / (hi - lo)      positive
    below the range   (x - lo) / (hi - lo)      negative
    inside            0
so the unit is "range widths outside normal". Sensors are ranked by absolute deviation; sensors
at 0 are listed as inside the normal range and not ranked. If all are inside, no ranking is made.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from telltale.anomaly.iforest import training_rows
from telltale.anomaly.prepare import PreparedFile

LOWER_PERCENTILE = 0.5
UPPER_PERCENTILE = 99.5


@dataclass(frozen=True)
class DeviationRanges:
    """The fitted normal range of each sensor, in standardized units."""

    lo: pd.Series
    hi: pd.Series
    n_rows: int
    lower_percentile: float = LOWER_PERCENTILE
    upper_percentile: float = UPPER_PERCENTILE


def fit_ranges(
    rows: pd.DataFrame,
    lower: float = LOWER_PERCENTILE,
    upper: float = UPPER_PERCENTILE,
) -> DeviationRanges:
    """Normal range per column of rows (normal training rows, sensors only)."""
    if rows.empty:
        raise ValueError("No rows to fit the ranges on.")
    if not 0 <= lower < upper <= 100:
        raise ValueError("Percentiles must satisfy 0 <= lower < upper <= 100.")
    if not np.isfinite(rows.to_numpy(dtype=float)).all():
        raise ValueError("Sensor values must be finite.")
    lo = rows.quantile(lower / 100.0)
    hi = rows.quantile(upper / 100.0)
    flat = [str(name) for name in rows.columns[(hi - lo) <= 0]]
    if flat:
        raise ValueError(f"Sensors with a normal range of zero width: {flat}.")
    return DeviationRanges(lo, hi, len(rows), lower, upper)


def fit_ranges_from_training(
    files: Mapping[str, PreparedFile], k: int, sensors: list[str]
) -> DeviationRanges:
    """Ranges from the equal-weight normal fit rows of the given TRAINING files."""
    rows, _ = training_rows(files, k)
    return fit_ranges(rows[sensors])


def deviation(values: pd.DataFrame, ranges: DeviationRanges) -> pd.DataFrame:
    """Signed deviation in range widths, 0 inside the range, one column per sensor."""
    missing = [s for s in ranges.lo.index if s not in values.columns]
    if missing:
        raise ValueError(f"Values lack sensors {missing}.")
    v = values[list(ranges.lo.index)]
    width = ranges.hi - ranges.lo
    above = (v - ranges.hi).clip(lower=0.0) / width
    below = (v - ranges.lo).clip(upper=0.0) / width
    return above + below


def ranked_outside(row: pd.Series, n: int | None = None) -> list[tuple[str, float]]:
    """Sensors outside the normal range, by absolute deviation (ties by name); [] if none."""
    outside = [(str(name), float(v)) for name, v in row.items() if v != 0.0]
    outside.sort(key=lambda item: (-abs(item[1]), item[0]))
    return outside if n is None else outside[:n]


def inside(row: pd.Series) -> list[str]:
    """Sensors at 0, i.e. inside their normal range."""
    return [str(name) for name, v in row.items() if v == 0.0]
