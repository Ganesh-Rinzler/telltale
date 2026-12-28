"""RUL prediction with the chosen 90% CQR interval, for one engine's history.

Nothing is computed here that the offline pipeline does not compute: the same window features
(telltale.rul.features.transform, which look backwards only), the same fitted models, the same
sorting and correction of the quantiles (telltale.rul.conformal). The prediction is made at the
last cycle of the history.

The point prediction is not clipped, as in the Stage 2 scoring, so it can be below 0. Both
interval bounds are clipped at 0, as in the Stage 3 evaluation.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from telltale.rul import conformal
from telltale.rul.features import FeatureSpec, fit_feature_spec, transform
from telltale.rul.gbm import GbmSettings, KData, fit_gbm
from telltale.rul.gbm_config import RulGbmConfig
from telltale.rul.interval_config import RulIntervalsConfig
from telltale.serving.errors import InputError

METHOD = conformal.CQR
SHORT_HISTORY_CYCLES = 60  # top of the lowest observed-cycles band in the Stage 2 and 3 reports
SHORT_HISTORY_NOTE = (
    f"short history ({SHORT_HISTORY_CYCLES} cycles or fewer): on validation only, intervals for "
    "histories this short covered the true value less often than for longer ones; this has not "
    "been confirmed on held-out engines"
)
FILES = {
    "point": "rul_point.joblib",
    "low": "rul_quantile_low.joblib",
    "high": "rul_quantile_high.joblib",
    "spec": "rul_spec.joblib",
}


@dataclass(frozen=True)
class RulBundle:
    """The four fitted objects of the RUL family."""

    spec: FeatureSpec
    point: HistGradientBoostingRegressor
    low: HistGradientBoostingRegressor
    high: HistGradientBoostingRegressor


def gbm_settings(config: RulGbmConfig) -> GbmSettings:
    return GbmSettings(config.cap, config.k, config.learning_rate, config.max_leaf_nodes)


def fit_rul_bundle(
    frame: pd.DataFrame, fit_units: Iterable[int], config: RulGbmConfig
) -> RulBundle:
    """Fit spec, point model and both quantile models on the fit engines of frame, as selected."""
    units = sorted({int(u) for u in fit_units})
    spec = fit_feature_spec(frame, units)
    settings = gbm_settings(config)
    rows = frame[frame["unit"].isin(units)]
    x = transform(rows, spec, settings.k)
    rul = rows.set_index(["unit", "cycle"])["rul"].loc[x.index].to_numpy(dtype=float)
    point = fit_gbm(KData(settings.k, x, rul, x.iloc[0:0]), settings)
    low, high = conformal.fit_quantile_models(frame, units, spec, settings)
    return RulBundle(spec, point, low, high)


def save_bundle(bundle: RulBundle, models_dir: Path) -> None:
    for key, name in FILES.items():
        joblib.dump(getattr(bundle, key), Path(models_dir) / name)


def load_bundle(models_dir: Path) -> RulBundle:
    """Load the four files. Call only after verify_manifest passed: unpickling runs code."""
    return RulBundle(**{key: joblib.load(Path(models_dir) / name) for key, name in FILES.items()})


@dataclass(frozen=True)
class RulBatch:
    """Predictions for several points: arrays of equal length."""

    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class RulResult:
    point: float
    lower: float
    upper: float
    level: float
    method: str
    cycles_observed: int
    notes: tuple[str, ...]


class RulService:
    """Predict RUL and the CQR interval from features or from one engine's history."""

    def __init__(self, bundle: RulBundle, gbm: RulGbmConfig, intervals: RulIntervalsConfig):
        if intervals.chosen_method != METHOD:
            raise ValueError(f"The chosen interval method is {intervals.chosen_method!r}, not cqr.")
        if intervals.k != gbm.k or list(intervals.kept_columns) != list(bundle.spec.columns):
            raise ValueError("rul_intervals.json and the fitted models disagree on k or columns.")
        self.bundle = bundle
        self.k = gbm.k
        self.q = float(intervals.cqr_q)
        self.level = 1.0 - float(intervals.alpha)

    def from_features(self, features: pd.DataFrame) -> RulBatch:
        """Point, lower and upper for rows of window features (as transform returns them)."""
        b = self.bundle
        point = np.asarray(b.point.predict(features), dtype=float)
        raw_low = np.asarray(b.low.predict(features), dtype=float)
        raw_high = np.asarray(b.high.predict(features), dtype=float)
        low, high, _ = conformal.sort_quantiles(raw_low, raw_high)
        lower, upper, _ = conformal.cqr_intervals(low, high, self.q)
        return RulBatch(point, lower, upper)

    def features(self, history: pd.DataFrame) -> pd.DataFrame:
        """The window features of the last cycle of history (one row), as predict uses them."""
        spec = self.bundle.spec
        columns = list(spec.columns)
        mean = np.array([spec.mean[c] for c in columns])
        std = np.array([spec.std[c] for c in columns])
        with np.errstate(over="ignore", invalid="ignore"):
            standardized = (history[columns].to_numpy(dtype=float) - mean) / std
            if not np.isfinite(standardized).all():
                raise InputError("a sensor value is too large to be standardized")
            features = transform(history.assign(unit=0), spec, self.k).iloc[[-1]]
        if not np.isfinite(features.to_numpy()).all():
            raise InputError("sensor values are too large to compute the window features")
        return features

    def predict(self, history: pd.DataFrame) -> RulResult:
        """history: one engine, columns cycle and the feature columns, cycles 1..n in order."""
        batch = self.from_features(self.features(history))
        observed = len(history)
        notes = (SHORT_HISTORY_NOTE,) if observed <= SHORT_HISTORY_CYCLES else ()
        return RulResult(
            point=float(batch.point[0]),
            lower=float(batch.lower[0]),
            upper=float(batch.upper[0]),
            level=self.level,
            method=METHOD,
            cycles_observed=observed,
            notes=notes,
        )
