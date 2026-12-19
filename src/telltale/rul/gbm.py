"""Gradient boosting for RUL on window features, and the choice of its settings on validation.

Model (decided 2026-12-19): sklearn HistGradientBoostingRegressor on the TAT-47 window features
(last, mean, std, slope over the last k cycles) of the standardized kept columns, one row per
cycle of every fit engine, with the capped RUL as target. Every model argument is written down in
FIXED_PARAMS so a refit does not depend on library defaults. early_stopping is False: the library
default "auto" turns it on above 10,000 rows (the fit set has about 12,000) and would hold out 10%
of the fit rows at random. max_iter is fixed at 200 for every setting and not tuned.

Selection, on the frozen validation cut points, by pooled RMSE against the uncapped true RUL
(NASA is reported and never used):
  step 1  cap x window k at the default learning rate and leaf count;
  step 2  learning rate x max_leaf_nodes at the step-1 winner (greedy: step 1 is not revisited).
Exact ties (relative 1e-9) go to the simpler setting: smaller cap, then smaller k, then fewer
leaves, then lower learning rate. A winner on the edge of an ordered grid dimension means the
grid must be widened and the selection rerun before anything is written; k stops at K_LIMIT.
Only fit and validation engines may reach this module (baselines.select_engines drops the rest).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from telltale.rul.baseline_config import RulBaselinesConfig
from telltale.rul.baselines import (
    BaselineResult,
    Cap,
    ValidationPoints,
    cap_label,
    capped_target,
    fit_constant,
    fit_linear,
    predict_linear,
)
from telltale.rul.features import DROP_MODAL_SHARE, FeatureSpec, cut_features, transform

MAX_ITER = 200
RANDOM_STATE = 2026
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_MAX_LEAF_NODES = 31
TIE_RTOL = 1e-9
NEAR_TIE_REL = 0.01  # a runner-up within 1% of the winner's RMSE is flagged, not re-ranked
K_LIMIT = 60  # widening of k stops here and the result is reported

CAP_GRID: tuple[Cap, ...] = (120, 130, 140, 150, 160, 170, 180, 200, None)  # widened: see the plan
K_GRID: tuple[int, ...] = (10, 20, 30, 40, 50, 60)  # widened from (10, 20, 30): see the plan
LEARNING_RATE_GRID: tuple[float, ...] = (0.05, 0.1, 0.2)
MAX_LEAF_NODES_GRID: tuple[int, ...] = (15, 31, 63)

FIXED_PARAMS: dict[str, Any] = {
    "loss": "squared_error",
    "max_iter": MAX_ITER,
    "max_depth": None,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
    "max_features": 1.0,
    "max_bins": 255,
    "categorical_features": None,
    "monotonic_cst": None,
    "interaction_cst": None,
    "warm_start": False,
    "early_stopping": False,
    "random_state": RANDOM_STATE,
}
FEATURE_SET = (
    "rul-window-v1: last, mean, std (ddof 0), slope over the last k cycles of the standardized "
    "kept columns; short histories use the cycles that exist; undefined values are 0"
)
FIT_RULE = (
    "every cycle of every fit engine; window features at k computed per engine; target "
    "min(rul, cap); no early stopping; max_iter fixed"
)


@dataclass(frozen=True)
class GbmSettings:
    """The four settings chosen on validation."""

    cap: Cap  # None means no cap
    k: int
    learning_rate: float = DEFAULT_LEARNING_RATE
    max_leaf_nodes: int = DEFAULT_MAX_LEAF_NODES

    def label(self) -> str:
        return (
            f"cap={cap_label(self.cap)} k={self.k} lr={self.learning_rate} "
            f"leaves={self.max_leaf_nodes}"
        )


def simplicity_key(settings: GbmSettings) -> tuple[float, int, int, float]:
    """Smaller is simpler: cap (no cap last), then k, then leaves, then learning rate."""
    cap = math.inf if settings.cap is None else float(settings.cap)
    return (cap, settings.k, settings.max_leaf_nodes, settings.learning_rate)


def make_model(settings: GbmSettings) -> HistGradientBoostingRegressor:
    """An unfitted model with every argument set."""
    return HistGradientBoostingRegressor(
        learning_rate=settings.learning_rate,
        max_leaf_nodes=settings.max_leaf_nodes,
        **FIXED_PARAMS,
    )


# --- data for one window length ---


@dataclass(frozen=True)
class KData:
    """Feature matrices for one k: every fit row with its uncapped RUL, and the validation cuts."""

    k: int
    x_fit: pd.DataFrame
    fit_rul: np.ndarray
    x_val: pd.DataFrame  # rows in the order of ValidationPoints


def build_kdata(
    frame: pd.DataFrame,
    spec: FeatureSpec,
    fit_units: Iterable[int],
    validation_units: Iterable[int],
    cuts: Mapping[int, Iterable[int]],
    points: ValidationPoints,
    k: int,
) -> KData:
    """Window features at k for the fit engines (all rows) and the validation engines (cuts)."""
    fit = {int(u) for u in fit_units}
    validation = {int(u) for u in validation_units}
    fit_rows = frame[frame["unit"].isin(fit)]
    x_fit = transform(fit_rows, spec, k)
    rul = fit_rows.set_index(["unit", "cycle"])["rul"].loc[x_fit.index].to_numpy(dtype=float)

    x_val = cut_features(transform(frame[frame["unit"].isin(validation)], spec, k), cuts)
    expected = list(zip(points.units.tolist(), points.cycles.tolist(), strict=True))
    if x_val.index.tolist() != expected:
        raise ValueError("Cut features are not in the order of the validation points.")
    return KData(k, x_fit, rul, x_val.reset_index(drop=True))


# --- fit, predict, evaluate ---


def fit_gbm(data: KData, settings: GbmSettings) -> HistGradientBoostingRegressor:
    """Fit on every fit-engine row with the capped target."""
    if settings.k != data.k:
        raise ValueError(f"Settings use k={settings.k} but the data was built for k={data.k}.")
    model = make_model(settings)
    model.fit(data.x_fit, capped_target(data.fit_rul, settings.cap))
    return model


def predict_gbm(model: HistGradientBoostingRegressor, x: pd.DataFrame) -> np.ndarray:
    """Predictions, not clipped."""
    return np.asarray(model.predict(x), dtype=float)


# --- choosing ---


def choose_setting(
    results: Mapping[GbmSettings, BaselineResult], metric: str = "rmse"
) -> GbmSettings:
    """Lowest pooled RMSE (or mean-over-engines RMSE); exact ties go to the simpler setting."""
    if metric not in ("rmse", "engine_mean_rmse"):
        raise ValueError(f"Unknown metric {metric!r}.")

    def value(s: GbmSettings) -> float:
        r = results[s]
        return r.scores.rmse if metric == "rmse" else r.engine_mean_rmse

    best = min(value(s) for s in results)
    tied = [s for s in results if math.isclose(value(s), best, rel_tol=TIE_RTOL, abs_tol=0.0)]
    return min(tied, key=simplicity_key)


@dataclass(frozen=True)
class Margin:
    runner_up: GbmSettings
    absolute: float  # runner-up RMSE minus winner RMSE
    relative: float
    near_tie: bool  # relative margin under NEAR_TIE_REL


def runner_up_margin(
    results: Mapping[GbmSettings, BaselineResult], winner: GbmSettings
) -> Margin | None:
    """The best setting other than the winner and how far behind it is; None if there is none."""
    others = [s for s in results if s != winner]
    if not others:
        return None
    second = min(others, key=lambda s: (results[s].scores.rmse, simplicity_key(s)))
    gap = results[second].scores.rmse - results[winner].scores.rmse
    relative = gap / results[winner].scores.rmse
    return Margin(second, gap, relative, relative < NEAR_TIE_REL)


def edge_dimensions(
    winner: GbmSettings,
    caps: Iterable[Cap] = (),
    ks: Iterable[int] = (),
    learning_rates: Iterable[float] = (),
    leaves: Iterable[int] = (),
) -> list[str]:
    """Names of the ordered dimensions where the winner is the lowest or highest value tried.

    Pass only the dimensions the step varied. Never an edge: k at K_LIMIT or above (widening
    stops there and the result is reported), and a numeric cap when None (no cap) is in the grid
    beyond it. A winner of None is the end of the scale and is reported, not widened.
    """
    edges = []
    for name, value, grid in (
        ("cap", winner.cap, tuple(caps)),
        ("k", winner.k, tuple(ks)),
        ("learning_rate", winner.learning_rate, tuple(learning_rates)),
        ("max_leaf_nodes", winner.max_leaf_nodes, tuple(leaves)),
    ):
        numbers = [v for v in grid if v is not None]
        if len(numbers) < 2 or value is None:
            continue  # nothing varied, or no cap won: the end of the scale, reported not widened
        if value == min(numbers):
            edges.append(f"{name} (lowest, {value})")
        elif value == max(numbers):
            no_cap_beyond = name == "cap" and None in grid
            at_k_limit = name == "k" and value >= K_LIMIT
            if not (no_cap_beyond or at_k_limit):
                edges.append(f"{name} (highest, {value})")
    return edges


# --- diagnostics and checks ---


def top_cut_nasa_share(pred: np.ndarray, true: np.ndarray) -> float:
    """Share of the NASA total that comes from the single most costly point (0 if total is 0)."""
    d = np.asarray(pred, dtype=float) - np.asarray(true, dtype=float)
    cost = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    total = float(cost.sum())
    return float(cost.max() / total) if total > 0 else 0.0


def check_against_baselines(
    spec: FeatureSpec,
    config: RulBaselinesConfig,
    manifest_sha256: str,
    cuts_sha256: str,
    constant_value: float,
) -> list[str]:
    """Differences between this run and configs/rul_baselines.json; empty when they agree."""
    found = []
    if list(spec.columns) != list(config.kept_columns):
        found.append(f"kept columns differ: {list(spec.columns)} vs {config.kept_columns}")
    if config.drop_modal_share != DROP_MODAL_SHARE:
        found.append(f"drop_modal_share differs: {DROP_MODAL_SHARE} vs {config.drop_modal_share}")
    if manifest_sha256 != config.manifest_sha256:
        found.append("manifest_sha256 differs from the baselines config")
    if cuts_sha256 != config.cuts_sha256:
        found.append("cuts_sha256 differs from the baselines config")
    if not math.isclose(constant_value, config.constant_value, rel_tol=1e-9):
        found.append(
            f"constant refit {constant_value!r} differs from the stored {config.constant_value!r}"
        )
    return found


def baseline_references(
    x_fit: pd.DataFrame, fit_rul: np.ndarray, points: ValidationPoints, config: RulBaselinesConfig
):
    """The two baselines refit at their chosen caps, with the TAT-49 code.

    x_fit holds the standardized latest-cycle rows of the fit engines (baselines.fit_matrix).
    Returns (constant model, constant predictions, linear model, linear predictions).
    """
    constant = fit_constant(fit_rul, config.chosen_cap["constant"])
    linear = fit_linear(x_fit, fit_rul, config.chosen_cap["linear_regression"])
    return (
        constant,
        np.full(len(points), constant.value),
        linear,
        predict_linear(linear, points.x),
    )
