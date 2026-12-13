"""Protocol C preprocessing: standardize each SKAB file with its own first rows.

Each sensor is standardized with the mean and std (ddof=1) of the file's first window_rows rows,
and those rows are never scored. window_rows comes from the frozen manifest's protocol block.

Minimum-spread guard (decided 2026-12-10, option G2): the std used is
max(own window std, floor), where a sensor's floor is FLOOR_FRACTION times the median of its
window std across training files. Fit the floor on training files only; validation files may
only be passed to floor_report, as a check. Nothing here reads split names or loads files, so
the caller decides which files come in, and must never pass test files to fit_std_floor.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from telltale.data.skab import LABEL_COLUMNS

FLOOR_FRACTION = 0.1


def protocol_window(manifest: Mapping[str, Any]) -> int:
    """Rows used for statistics, which are also the rows never scored, from the manifest."""
    protocol = manifest["protocol"]
    window = protocol["standardization_window_rows"]
    unscored = protocol["unscored_prefix_rows"]
    if window != unscored:
        raise ValueError(
            f"Standardization window ({window}) and unscored prefix ({unscored}) must be equal."
        )
    if not isinstance(window, int) or isinstance(window, bool) or window < 2:
        raise ValueError(f"Standardization window must be a whole number >= 2, got {window!r}.")
    return window


def _check_sensors(sensors: pd.DataFrame, window_rows: int) -> None:
    labels = sorted(set(LABEL_COLUMNS) & set(sensors.columns))
    if labels:
        raise ValueError(f"Pass sensor columns only; found label columns {labels}.")
    if len(sensors) <= window_rows:
        raise ValueError(
            f"File has {len(sensors)} rows; needs more than the {window_rows}-row window."
        )
    if sensors.isna().to_numpy().any():
        raise ValueError("Sensor values contain missing values.")


def window_stds(sensors: pd.DataFrame, window_rows: int) -> pd.Series:
    """Std (ddof=1) of each sensor over the first window_rows rows."""
    _check_sensors(sensors, window_rows)
    return sensors.iloc[:window_rows].std(ddof=1)


def fit_std_floor(
    training: Iterable[pd.DataFrame], window_rows: int, fraction: float = FLOOR_FRACTION
) -> pd.Series:
    """Per-sensor floor: fraction x median window std across the given (training) files."""
    if not fraction > 0:
        raise ValueError(f"fraction must be positive, got {fraction}.")
    table = pd.DataFrame([window_stds(frame, window_rows) for frame in training])
    if table.empty:
        raise ValueError("No training files given.")
    floor = fraction * table.median()
    flat = sorted(floor.index[~(floor > 0)])
    if flat:
        raise ValueError(f"Median window std is 0 for {flat}; a floor of 0 guards nothing.")
    return floor


def standardize_file(
    sensors: pd.DataFrame, window_rows: int, std_floor: pd.Series
) -> tuple[pd.DataFrame, np.ndarray]:
    """Standardize one file with its first window_rows rows; return (values, scored mask).

    The mask is False for the first window_rows rows (never scored) and True after.
    """
    _check_sensors(sensors, window_rows)
    missing = sorted(set(sensors.columns) - set(std_floor.index))
    if missing:
        raise ValueError(f"No std floor for {missing}.")
    floor = std_floor[sensors.columns]
    if not (np.isfinite(floor) & (floor > 0)).all():
        raise ValueError("Std floors must be positive and finite.")

    window = sensors.iloc[:window_rows]
    scale = np.maximum(window.std(ddof=1), floor)
    standardized = (sensors - window.mean()) / scale
    scored = np.arange(len(sensors)) >= window_rows
    return standardized, scored


def floor_report(
    files: Mapping[str, pd.DataFrame], window_rows: int, std_floor: pd.Series
) -> pd.DataFrame:
    """Check only: (file, sensor) pairs whose window std is below the floor.

    Columns: file, sensor, window_std, floor, max_abs_z_unguarded, max_abs_z_guarded, with
    the max |z| over scored rows. For validation files; never used to set the floor.
    """
    rows = []
    for file_id, sensors in files.items():
        stds = window_stds(sensors, window_rows)
        guarded, scored = standardize_file(sensors, window_rows, std_floor)
        means = sensors.iloc[:window_rows].mean()
        for sensor in stds.index[stds < std_floor[stds.index]]:
            largest = np.abs((sensors[sensor] - means[sensor]).to_numpy()[scored]).max()
            if stds[sensor] > 0:
                unguarded = largest / stds[sensor]
            else:
                unguarded = np.inf if largest > 0 else 0.0
            rows.append(
                {
                    "file": file_id,
                    "sensor": sensor,
                    "window_std": float(stds[sensor]),
                    "floor": float(std_floor[sensor]),
                    "max_abs_z_unguarded": float(unguarded),
                    "max_abs_z_guarded": float(np.abs(guarded[sensor].to_numpy()[scored]).max()),
                }
            )
    columns = [
        "file",
        "sensor",
        "window_std",
        "floor",
        "max_abs_z_unguarded",
        "max_abs_z_guarded",
    ]
    return pd.DataFrame(rows, columns=columns)
