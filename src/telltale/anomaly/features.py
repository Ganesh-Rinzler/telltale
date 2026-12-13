"""Causal window features for the Isolation Forest (feature set window-v1).

For each scored row t of a protocol-C-standardized file, and each sensor:
    raw    x_t                                   (the standardized value)
    mean   mean of rows t-k .. t-1               (row t is NOT in the window)
    std    std (ddof=1) of the same rows
    slope  least-squares slope of the same rows against 0..k-1, standardized units per row
    dev    x_t minus the window mean             (the signal the z-scores use; a tree cannot
                                                  form a difference from separate columns)
With 8 sensors that is 8 + 4 x 8 = 40 features. A row's features depend on rows up to t only, so
nothing looks ahead. The window may reach into the unscored prefix: those are earlier rows (model
inputs, not fitted statistics), so k must not exceed the prefix. No floor on std: trees split on
thresholds and never divide by it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from telltale.anomaly.zscore import MIN_WINDOW, unscored_prefix

FEATURE_SET = "window-v1: raw, mean, std, slope, dev"
GROUPS = ("mean", "std", "slope", "dev")


def feature_names(sensors: list[str], k: int) -> list[str]:
    """Column names, in order: raw sensors, then each group for every sensor."""
    return list(sensors) + [f"{sensor}_{group}_{k}" for group in GROUPS for sensor in sensors]


def window_features(standardized: pd.DataFrame, scored: np.ndarray, k: int) -> pd.DataFrame:
    """Features for each scored row; one row per scored row, indexed like the input rows."""
    if not isinstance(k, int) or isinstance(k, bool) or k < MIN_WINDOW:
        raise ValueError(f"k must be a whole number >= {MIN_WINDOW}, got {k!r}.")
    values = standardized.to_numpy(dtype=float)
    if len(values) != len(scored):
        raise ValueError(f"{len(values)} rows but a mask of {len(scored)}.")
    if not np.isfinite(values).all():
        raise ValueError("Sensor values must be finite (no missing values).")
    prefix = unscored_prefix(scored)
    if k > prefix:
        raise ValueError(
            f"k {k} is longer than the {prefix}-row unscored prefix; "
            "the first scored row would not have a full window."
        )

    # windows[i] holds rows i .. i+k-1, so row t's window (rows t-k .. t-1) is windows[t-k].
    windows = sliding_window_view(values, k, axis=0)  # (rows - k + 1, sensors, k)
    previous = windows[prefix - k : len(values) - k]  # t = prefix .. last row
    current = values[prefix:]
    mean = previous.mean(axis=-1)
    position = np.arange(k) - (k - 1) / 2
    slope = (previous * position).sum(axis=-1) / (position**2).sum()
    groups = {"mean": mean, "std": previous.std(axis=-1, ddof=1), "slope": slope}
    groups["dev"] = current - mean
    columns = np.hstack([current] + [groups[name] for name in GROUPS])
    return pd.DataFrame(
        columns, index=standardized.index[prefix:], columns=feature_names(list(standardized), k)
    )
