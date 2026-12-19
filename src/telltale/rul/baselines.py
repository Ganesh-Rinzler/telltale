"""The two Stage 2 baselines and the choice of the RUL cap on validation engines.

Constant baseline: the mean capped training target over every row of the fit engines, predicted
for every point. Linear regression: ordinary least squares with an intercept on the standardized
sensors of the latest cycle only (no window features), fitted on every fit-engine row with the
capped target. Predictions are not clipped.

The cap shapes the training target only. Models are scored against the uncapped true RUL at the
frozen cut points of the validation engines (true RUL = lifetime - cut). The cap of each
baseline is chosen separately by pooled validation RMSE; the NASA score is reported and never
used to choose. Ties (equal within TIE_RTOL) go to the smaller cap, with "no cap" (None) last.

Edge rule (Stage 1 carry-over): if the chosen cap is the lowest number in the grid, the grid
must be widened downward and the selection rerun before anything else. None is the end of the
scale, cannot be widened, and is not an edge: if it wins, the cap does not help on validation.

Only fit and validation engines may reach this module; select_engines drops the rest.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from telltale.eval.rul_metrics import RulScores, constant_reference, score_rul
from telltale.rul.features import FeatureSpec, standardize
from telltale.rul.targets import cap_rul

Cap = int | None
CAP_GRID: tuple[Cap, ...] = (80, 90, 100, 110, 120, 130, 140, 150, 160, None)
TIE_RTOL = 1e-9
BASELINES: tuple[str, ...] = ("constant", "linear_regression")


def cap_label(cap: Cap) -> str:
    """'none' for no cap, else the number."""
    return "none" if cap is None else str(cap)


def capped_target(rul: ArrayLike, cap: Cap) -> np.ndarray:
    """min(rul, cap) for training targets; cap None leaves the target unchanged."""
    return cap_rul(np.asarray(rul, dtype=float), cap)


def select_engines(
    frame: pd.DataFrame, fit_units: Iterable[int], validation_units: Iterable[int]
) -> pd.DataFrame:
    """Keep only the rows of fit and validation engines; every other engine is dropped."""
    fit, validation = {int(u) for u in fit_units}, {int(u) for u in validation_units}
    if fit & validation:
        raise ValueError(f"Fit and validation engines overlap: {sorted(fit & validation)}.")
    kept = frame[frame["unit"].isin(fit | validation)]
    absent = (fit | validation) - {int(u) for u in kept["unit"].unique()}
    if absent:
        raise ValueError(f"Engines missing from the frame: {sorted(absent)}.")
    return kept


# --- models ---


@dataclass(frozen=True)
class ConstantModel:
    cap: Cap
    value: float


@dataclass(frozen=True)
class LinearModel:
    cap: Cap
    columns: tuple[str, ...]
    coef: tuple[float, ...]
    intercept: float


def fit_constant(fit_rul: ArrayLike, cap: Cap) -> ConstantModel:
    """Mean capped target over the fit rows."""
    return ConstantModel(cap, constant_reference(capped_target(fit_rul, cap)))


def fit_linear(x: pd.DataFrame, fit_rul: ArrayLike, cap: Cap) -> LinearModel:
    """Least squares with an intercept of the capped target on the columns of x.

    Collinear columns are fine: lstsq returns the minimum-norm solution, and the fitted values
    do not depend on which solution it picks.
    """
    target = capped_target(fit_rul, cap).astype(float)
    if len(x) != len(target):
        raise ValueError(f"x has {len(x)} rows but the target has {len(target)}.")
    design = np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)])
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    return LinearModel(
        cap, tuple(x.columns), tuple(float(c) for c in solution[1:]), float(solution[0])
    )


def predict_constant(model: ConstantModel, n: int) -> np.ndarray:
    return np.full(n, model.value)


def predict_linear(model: LinearModel, x: pd.DataFrame) -> np.ndarray:
    """intercept + coef . x, columns taken by name."""
    return x[list(model.columns)].to_numpy(dtype=float) @ np.array(model.coef) + model.intercept


# --- data in the shape the models need ---


def fit_matrix(
    frame: pd.DataFrame, spec: FeatureSpec, fit_units: Iterable[int]
) -> tuple[pd.DataFrame, np.ndarray]:
    """Standardized kept columns of every fit-engine row, and the uncapped RUL of those rows."""
    units = {int(u) for u in fit_units}
    rows = frame[frame["unit"].isin(units)].sort_values(["unit", "cycle"], ignore_index=True)
    standardized = standardize(rows, spec)
    x = standardized[list(spec.columns)]
    return x, rows["rul"].to_numpy(dtype=float)


@dataclass(frozen=True)
class ValidationPoints:
    """One entry per frozen cut: the engine, the cycle, the true RUL and the latest-cycle row."""

    units: np.ndarray
    cycles: np.ndarray
    lifetimes: np.ndarray
    true_rul: np.ndarray
    x: pd.DataFrame

    def __len__(self) -> int:
        return len(self.units)


def validation_points(
    standardized: pd.DataFrame,
    cuts: Mapping[int, Iterable[int]],
    lifetimes: Mapping[int, int],
    columns: Iterable[str],
) -> ValidationPoints:
    """The standardized row at every cut, with true RUL = lifetime - cut.

    Only the row at the cut cycle is read, never a later one.
    """
    indexed = standardized.set_index(["unit", "cycle"])
    keys, life, rul = [], [], []
    for unit, cycles in cuts.items():
        for cycle in cycles:
            if (int(unit), int(cycle)) not in indexed.index:
                raise ValueError(f"Engine {unit} has no cycle {cycle}.")
            if int(cycle) > int(lifetimes[unit]):
                raise ValueError(f"Cut {cycle} is beyond engine {unit}'s lifetime.")
            keys.append((int(unit), int(cycle)))
            life.append(int(lifetimes[unit]))
            rul.append(int(lifetimes[unit]) - int(cycle))
    x = indexed.loc[keys, list(columns)].reset_index(drop=True)
    return ValidationPoints(
        units=np.array([u for u, _ in keys]),
        cycles=np.array([c for _, c in keys]),
        lifetimes=np.array(life),
        true_rul=np.array(rul, dtype=float),
        x=x,
    )


# --- evaluation ---


@dataclass(frozen=True)
class EngineError:
    unit: int
    lifetime: int
    mean_error: float  # mean of (pred - true) over the engine's cuts
    rmse: float


@dataclass(frozen=True)
class BaselineResult:
    baseline: str
    cap: Cap
    predictions: np.ndarray
    scores: RulScores
    engine_mean_rmse: float  # mean over engines of each engine's own RMSE (diagnostic)
    per_engine: tuple[EngineError, ...]
    n_below_zero: int
    n_above_cap: int  # always 0 for no cap


def per_engine_errors(pred: np.ndarray, points: ValidationPoints) -> tuple[EngineError, ...]:
    errors = pred - points.true_rul
    rows = []
    for unit in sorted({int(u) for u in points.units}):
        mask = points.units == unit
        e = errors[mask]
        rows.append(
            EngineError(
                unit, int(points.lifetimes[mask][0]), float(e.mean()), float(np.sqrt(np.mean(e**2)))
            )
        )
    return tuple(rows)


def evaluate_predictions(
    baseline: str, cap: Cap, pred: np.ndarray, points: ValidationPoints
) -> BaselineResult:
    per_engine = per_engine_errors(pred, points)
    return BaselineResult(
        baseline=baseline,
        cap=cap,
        predictions=pred,
        scores=score_rul(pred, points.true_rul),
        engine_mean_rmse=float(np.mean([e.rmse for e in per_engine])),
        per_engine=per_engine,
        n_below_zero=int((pred < 0).sum()),
        n_above_cap=0 if cap is None else int((pred > cap).sum()),
    )


def run_cap(
    x_fit: pd.DataFrame, fit_rul: np.ndarray, points: ValidationPoints, cap: Cap
) -> tuple[dict[str, BaselineResult], ConstantModel, LinearModel]:
    """Fit both baselines with one cap and score them at the validation points."""
    constant = fit_constant(fit_rul, cap)
    linear = fit_linear(x_fit, fit_rul, cap)
    results = {
        "constant": evaluate_predictions(
            "constant", cap, predict_constant(constant, len(points)), points
        ),
        "linear_regression": evaluate_predictions(
            "linear_regression", cap, predict_linear(linear, points.x), points
        ),
    }
    return results, constant, linear


# --- choosing the cap ---


def _cap_order(cap: Cap) -> float:
    return math.inf if cap is None else float(cap)


def choose_cap(results: Mapping[Cap, BaselineResult], metric: str = "rmse") -> Cap:
    """Cap with the lowest pooled RMSE (metric "rmse") or mean-over-engines RMSE.

    Within TIE_RTOL of the best, the smaller cap wins and None comes last. NASA is never read.
    """
    if metric not in ("rmse", "engine_mean_rmse"):
        raise ValueError(f"Unknown metric {metric!r}.")

    def value(cap: Cap) -> float:
        r = results[cap]
        return r.scores.rmse if metric == "rmse" else r.engine_mean_rmse

    best = min(value(cap) for cap in results)
    tied = [cap for cap in results if math.isclose(value(cap), best, rel_tol=TIE_RTOL, abs_tol=0.0)]
    return min(tied, key=_cap_order)


def at_lower_edge(cap: Cap, grid: Iterable[Cap] = CAP_GRID) -> bool:
    """True when cap is the lowest number in the grid. None is never an edge."""
    numbers = [c for c in grid if c is not None]
    return cap is not None and cap == min(numbers)
