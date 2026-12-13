"""Rolling z-score detector: how unusual is this row compared with the rows just before it?

For each sensor and row t, z_t = (x_t - mean of the previous w rows) / max(std of those rows,
floor). The window is rows t-w .. t-1: row t and later rows are never in it, so a score never
depends on the future. The std uses ddof=1, as in preprocess. A row's score is the largest
|z| over the sensors.

Input is a protocol-C-standardized file (see telltale.anomaly.preprocess.standardize_file) and
its scored mask. The unscored prefix gets no score; it may still sit inside a window, because
those are earlier rows (model inputs, not fitted statistics). So the window must not be longer
than the prefix, or the first scored row would not have a full window.

The floor is in standardized units, where a typical sensor's first-window spread is about 1.
It is fixed (decided 2026-12-13) at the same fraction used for the raw-unit floor, and not tuned.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from telltale.anomaly.preprocess import FLOOR_FRACTION

ZSCORE_FLOOR = FLOOR_FRACTION
MIN_WINDOW = 2  # a std needs at least two rows


def unscored_prefix(scored: np.ndarray) -> int:
    """Number of leading unscored rows; raise unless the mask is False... then True..."""
    mask = np.asarray(scored)
    if mask.ndim != 1 or mask.dtype != bool:
        raise ValueError("Scored mask must be a one-dimensional boolean array.")
    if not mask.any():
        raise ValueError("Scored mask has no scored rows.")
    prefix = int(np.argmax(mask))
    if not mask[prefix:].all():
        raise ValueError("Scored mask must be False for a prefix, then True for every later row.")
    return prefix


def rolling_zscore_scores(
    standardized: pd.DataFrame,
    scored: np.ndarray,
    window: int,
    floor: float = ZSCORE_FLOOR,
) -> np.ndarray:
    """Score each scored row: max over sensors of |z| against the previous `window` rows.

    Returns one score per scored row, so the length is scored.sum() and the result lines up
    with labels[scored]. Unscored rows get no score.
    """
    if not isinstance(window, int) or isinstance(window, bool) or window < MIN_WINDOW:
        raise ValueError(f"window must be a whole number >= {MIN_WINDOW}, got {window!r}.")
    if not (np.isfinite(floor) and floor > 0):
        raise ValueError(f"floor must be positive and finite, got {floor}.")
    values = standardized.to_numpy(dtype=float)
    if len(values) != len(scored):
        raise ValueError(f"{len(values)} rows but a mask of {len(scored)}.")
    if not np.isfinite(values).all():
        raise ValueError("Sensor values must be finite (no missing values).")
    prefix = unscored_prefix(scored)
    if window > prefix:
        raise ValueError(
            f"window {window} is longer than the {prefix}-row unscored prefix; "
            "the first scored row would not have a full window."
        )

    # windows[i] holds rows i .. i+window-1, so row t's window (rows t-window .. t-1) is
    # windows[t-window].
    windows = sliding_window_view(values, window, axis=0)  # (rows - window + 1, sensors, window)
    previous = windows[prefix - window : len(values) - window]  # t = prefix .. last row
    mean = previous.mean(axis=-1)
    spread = np.maximum(previous.std(axis=-1, ddof=1), floor)
    z = (values[prefix:] - mean) / spread
    return np.abs(z).max(axis=1)
