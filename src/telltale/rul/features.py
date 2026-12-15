"""Feature pipeline for RUL models: which columns to keep, standardization, window features.

Everything learned from data (kept columns, means, stds) comes from the fit engines only; a
FeatureSpec holds it and is then applied unchanged to validation, calibration and test engines.

Window features (decided 2026-12-15): for each engine and cycle t, over the cycles
t-k+1 .. t that exist (the current cycle included, nothing after t), each kept column gives
    last   the value at t
    mean   the mean over the window
    std    the population standard deviation (ddof 0)
    slope  the least-squares slope of the value against the cycle number
Short history (fewer than k cycles up to t): the window is the cycles that exist. A statistic
that is undefined is 0: slope with fewer than 2 cycles (std is 0 by its formula with one cycle).
After standardization 0 is neutral for linear regression and gradient boosting, so no NaN ever
reaches a model. Cycle numbers within an engine must be consecutive, so a window of k rows is a
window of k cycles.

Kept columns (decided 2026-12-15): a column is dropped if, over fit rows, it has one distinct
value or its most common value holds at least DROP_MODAL_SHARE of the rows. The Stage 0
findings are a guide to what to expect, not the rule.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from telltale.data.cmapss import FEATURE_COLUMNS

DROP_MODAL_SHARE = 0.95
STD_FLOOR = 1e-8
STATISTICS: tuple[str, ...] = ("last", "mean", "std", "slope")


@dataclass(frozen=True)
class FeatureSpec:
    """Learned on the fit engines: kept columns, their mean and std, and why others were dropped."""

    columns: tuple[str, ...]
    mean: dict[str, float]
    std: dict[str, float]
    dropped: dict[str, str]


def feature_names(spec: FeatureSpec) -> list[str]:
    """Names of the window-feature columns, in output order."""
    return [f"{column}__{stat}" for column in spec.columns for stat in STATISTICS]


def fit_feature_spec(
    train_frame: pd.DataFrame,
    fit_units: Iterable[int],
    columns: Iterable[str] = FEATURE_COLUMNS,
    modal_share: float = DROP_MODAL_SHARE,
) -> FeatureSpec:
    """Decide the kept columns and fit the standardization, from the fit engines' rows only."""
    units = {int(unit) for unit in fit_units}
    rows = train_frame[train_frame["unit"].isin(units)]
    absent = units - {int(unit) for unit in rows["unit"].unique()}
    if not units or absent:
        raise ValueError(f"Fit units missing from the frame: {sorted(absent) or 'no units given'}.")

    kept: list[str] = []
    mean: dict[str, float] = {}
    std: dict[str, float] = {}
    dropped: dict[str, str] = {}
    for column in columns:
        values = rows[column]
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Column {column!r} has missing or infinite values in the fit rows.")
        share = float(values.value_counts(normalize=True).iloc[0])
        if values.nunique() == 1:
            dropped[column] = "constant"
        elif share >= modal_share:
            dropped[column] = f"near-constant (most common value in {share:.3f} of rows)"
        else:
            spread = float(values.std(ddof=0))
            if spread < STD_FLOOR:
                raise ValueError(f"Column {column!r} has a std below {STD_FLOOR} in the fit rows.")
            kept.append(column)
            mean[column] = float(values.mean())
            std[column] = spread
    if not kept:
        raise ValueError("No column is left after dropping constant and near-constant ones.")
    return FeatureSpec(tuple(kept), mean, std, dropped)


def _check_engines(frame: pd.DataFrame) -> None:
    """Rows must be sorted by unit then cycle, with consecutive cycles inside each engine."""
    cycle_step = frame.groupby("unit")["cycle"].diff().dropna()
    if (cycle_step != 1).any():
        raise ValueError("Cycles must be consecutive within each engine.")


def standardize(frame: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """unit, cycle and the kept columns as (x - mean) / std, sorted by unit and cycle."""
    missing = [column for column in spec.columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Frame lacks columns {missing}.")
    out = frame[["unit", "cycle", *spec.columns]].sort_values(["unit", "cycle"], ignore_index=True)
    for column in spec.columns:
        out[column] = (out[column] - spec.mean[column]) / spec.std[column]
    if not np.isfinite(out[list(spec.columns)].to_numpy(dtype=float)).all():
        raise ValueError("Standardized values must be finite (no missing sensor values).")
    _check_engines(out)
    return out


def _engine_window_features(cycles: np.ndarray, values: np.ndarray, k: int) -> np.ndarray:
    """Window features of one engine: rows are cycles, columns are column-major statistics."""
    n, m = values.shape
    pad = k - 1
    # Pad the front with NaN so every row has a k-long window that ends at its own cycle.
    y = np.vstack([np.full((pad, m), np.nan), values])
    x = np.concatenate([np.full(pad, np.nan), cycles.astype(float)])
    wy = sliding_window_view(y, k, axis=0)  # (n, m, k): window i ends at row i of the engine
    wx = sliding_window_view(x, k)  # (n, k)
    live = ~np.isnan(wx)  # (n, k): which window slots hold real cycles
    width = live.sum(axis=1)  # (n,)

    mean = np.nanmean(wy, axis=2)
    std = np.sqrt(np.nanmean((wy - mean[:, :, None]) ** 2, axis=2))
    x_centred = wx - np.nanmean(wx, axis=1, keepdims=True)
    sxx = np.nansum(x_centred**2, axis=1)  # (n,)
    sxy = np.nansum(x_centred[:, None, :] * (wy - mean[:, :, None]), axis=2)  # (n, m)
    slope = np.divide(sxy, sxx[:, None], out=np.zeros_like(sxy), where=(width >= 2)[:, None])

    out = np.empty((n, m, len(STATISTICS)))
    out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3] = values, mean, std, slope
    return out.reshape(n, m * len(STATISTICS))


def window_features(standardized: pd.DataFrame, spec: FeatureSpec, k: int) -> pd.DataFrame:
    """Window features per engine and cycle, indexed by (unit, cycle). Looks backwards only."""
    if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 1:
        raise ValueError(f"k must be a positive whole number, got {k!r}.")
    _check_engines(standardized)
    names = feature_names(spec)
    parts = []
    for _, engine in standardized.groupby("unit", sort=True):
        block = _engine_window_features(
            engine["cycle"].to_numpy(), engine[list(spec.columns)].to_numpy(dtype=float), int(k)
        )
        index = pd.MultiIndex.from_arrays(
            [engine["unit"], engine["cycle"]], names=["unit", "cycle"]
        )
        parts.append(pd.DataFrame(block, index=index, columns=names))
    if not parts:
        raise ValueError("The frame has no rows.")
    return pd.concat(parts)


def transform(frame: pd.DataFrame, spec: FeatureSpec, k: int) -> pd.DataFrame:
    """Standardize with the spec, then compute window features. Fits nothing."""
    return window_features(standardize(frame, spec), spec, k)


def build_features(
    train_frame: pd.DataFrame,
    fit_units: Iterable[int],
    k: int,
    columns: Iterable[str] = FEATURE_COLUMNS,
) -> tuple[FeatureSpec, pd.DataFrame]:
    """Fit the spec on the fit engines and return it with their window features."""
    units = sorted({int(unit) for unit in fit_units})
    spec = fit_feature_spec(train_frame, units, columns)
    return spec, transform(train_frame[train_frame["unit"].isin(units)], spec, k)


def cut_features(features: pd.DataFrame, cuts: Mapping[int, Iterable[int]]) -> pd.DataFrame:
    """The feature rows at each engine's cut cycles, in the order given."""
    keys = [(int(unit), int(cycle)) for unit, cycles in cuts.items() for cycle in cycles]
    missing = [key for key in keys if key not in features.index]
    if missing:
        raise ValueError(f"No features at (unit, cycle) {missing[:3]}.")
    return features.loc[keys]
