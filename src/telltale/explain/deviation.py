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

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from telltale.anomaly.iforest import training_rows
from telltale.anomaly.prepare import PreparedFile

LOWER_PERCENTILE = 0.5
UPPER_PERCENTILE = 99.5
RANGES_FORMAT = 1
RANGES_TOLERANCE = 1e-12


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


# --- the ranges as a file, so the service needs no training data ---


def write_ranges(ranges: DeviationRanges, path: Path) -> None:
    """Write the ranges as plain JSON (no pickle), LF line ends, so the file hash is stable."""
    doc = {
        "format": RANGES_FORMAT,
        "lower_percentile": ranges.lower_percentile,
        "upper_percentile": ranges.upper_percentile,
        "n_rows": ranges.n_rows,
        "sensors": {
            str(name): {"lo": float(ranges.lo[name]), "hi": float(ranges.hi[name])}
            for name in ranges.lo.index
        },
    }
    Path(path).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")


def read_ranges(path: Path) -> DeviationRanges:
    """Read a ranges file; ValueError if it is not shaped as write_ranges writes it."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    sensors = doc.get("sensors") if isinstance(doc, dict) else None
    if doc.get("format") != RANGES_FORMAT or not isinstance(sensors, dict) or not sensors:
        raise ValueError(f"{path} is not a format {RANGES_FORMAT} deviation ranges file.")
    lo = pd.Series({name: float(v["lo"]) for name, v in sensors.items()})
    hi = pd.Series({name: float(v["hi"]) for name, v in sensors.items()})
    if not (np.isfinite(lo) & np.isfinite(hi) & (hi > lo)).all():
        raise ValueError(f"{path}: every sensor needs finite bounds with lo below hi.")
    return DeviationRanges(
        lo, hi, int(doc["n_rows"]), float(doc["lower_percentile"]), float(doc["upper_percentile"])
    )


def ranges_differences(
    a: DeviationRanges, b: DeviationRanges, tolerance: float = RANGES_TOLERANCE
) -> list[str]:
    """Every way two sets of ranges differ (absolute tolerance on bounds); empty if none."""
    problems = []
    if list(a.lo.index) != list(b.lo.index):
        return [f"sensors differ: {list(a.lo.index)} against {list(b.lo.index)}"]
    if (a.n_rows, a.lower_percentile, a.upper_percentile) != (
        b.n_rows,
        b.lower_percentile,
        b.upper_percentile,
    ):
        problems.append("row count or percentiles differ")
    for name in a.lo.index:
        for label, x, y in (("lo", a.lo[name], b.lo[name]), ("hi", a.hi[name], b.hi[name])):
            if not math.isclose(x, y, rel_tol=0.0, abs_tol=tolerance):
                problems.append(f"{name} {label}: {x!r} against {y!r}")
    return problems
