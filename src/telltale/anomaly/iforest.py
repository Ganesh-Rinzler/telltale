"""Isolation Forest on causal window features, fitted on normal training rows.

Fit rows (decided 2026-12-13): for every training file, features are computed on the whole file
first (so windows use the real earlier rows), then the candidate rows are the scored rows with
anomaly == 0. Every file contributes exactly m of them, drawn without replacement with a seeded
generator; m is the smallest candidate count over the files (computed, not tuned). So no file
outweighs another: the anomaly-free file alone holds about 40% of the normal rows.

Score = -score_samples(features), so higher means more anomalous and `score >= threshold` is an
alarm, as for the z-scores. The threshold comes from select_threshold on validation files.
Nothing here loads files or knows split names; the caller passes training files to fit and
validation files to evaluate.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from telltale.anomaly.detector_eval import DetectorResult, evaluate_scores
from telltale.anomaly.features import window_features
from telltale.anomaly.prepare import PreparedFile
from telltale.eval.metrics import as_labels

SEED = 2026  # as for the split manifests; used for the row sampling and the forest


@dataclass(frozen=True)
class IForestSettings:
    """The three settings chosen on validation."""

    k: int
    n_estimators: int
    max_samples: int


GRID = tuple(
    IForestSettings(k, trees, samples)
    for k in (10, 30, 100)
    for trees in (100, 300)
    for samples in (256, 1024)
)


@dataclass(frozen=True)
class FittedForest:
    """A fitted forest with the settings and the fit-row bookkeeping."""

    model: IsolationForest
    settings: IForestSettings
    columns: list[str]
    rows_per_file: int
    n_rows: int
    n_files: int


@dataclass(frozen=True)
class IForestResult(DetectorResult):
    """A detector result for one Isolation Forest setting."""

    settings: IForestSettings


def training_rows(
    files: Mapping[str, PreparedFile], k: int, seed: int = SEED
) -> tuple[pd.DataFrame, int]:
    """Equal-weight fit rows: m normal scored rows per file; returns (rows, m)."""
    if not files:
        raise ValueError("No training files given.")
    candidates: dict[str, pd.DataFrame] = {}
    for file_id in sorted(files):  # fixed order: the sample must not depend on dict order
        standardized, scored, labels = files[file_id]
        anomalous = as_labels(labels, f"labels[{file_id}]")
        if len(anomalous) != len(scored):
            raise ValueError(f"{file_id}: rows, mask and labels differ in length.")
        features = window_features(standardized, scored, k)
        normal = features[~anomalous[np.asarray(scored, dtype=bool)]]
        if normal.empty:
            raise ValueError(f"{file_id}: no normal scored rows to fit on.")
        candidates[file_id] = normal
    m = min(len(rows) for rows in candidates.values())
    rng = np.random.default_rng(seed)
    parts = []
    for rows in candidates.values():  # dict order is the sorted id order built above
        chosen = np.sort(rng.choice(len(rows), size=m, replace=False))
        parts.append(rows.iloc[chosen])
    return pd.concat(parts), m


def fit_iforest(
    files: Mapping[str, PreparedFile], settings: IForestSettings, seed: int = SEED
) -> FittedForest:
    """Fit on the equal-weight normal rows of the given (training) files."""
    rows, m = training_rows(files, settings.k, seed)
    model = IsolationForest(
        n_estimators=settings.n_estimators,
        max_samples=min(settings.max_samples, len(rows)),
        contamination="auto",
        max_features=1.0,
        bootstrap=False,
        random_state=seed,
    ).fit(rows.to_numpy())
    return FittedForest(
        model=model,
        settings=settings,
        columns=list(rows.columns),
        rows_per_file=m,
        n_rows=len(rows),
        n_files=len(files),
    )


def iforest_scores(
    fitted: FittedForest, standardized: pd.DataFrame, scored: np.ndarray
) -> np.ndarray:
    """One score per scored row (higher = more anomalous), aligned with labels[scored]."""
    features = window_features(standardized, scored, fitted.settings.k)
    if list(features.columns) != fitted.columns:
        raise ValueError("Sensor columns differ from the fitted model.")
    return -fitted.model.score_samples(features.to_numpy())


def evaluate_iforest(fitted: FittedForest, files: Mapping[str, PreparedFile]) -> IForestResult:
    """Score every (validation) file, choose the threshold, report at that threshold."""
    scores: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    for file_id, (standardized, scored, all_labels) in files.items():
        scores[file_id] = iforest_scores(fitted, standardized, scored)
        labels[file_id] = np.asarray(all_labels)[scored]  # unscored rows never enter metrics
    result = evaluate_scores(scores, labels)
    return IForestResult(settings=fitted.settings, **vars(result))


def choose_setting(results: Iterable[IForestResult]) -> IForestResult:
    """Highest pooled plain F1; ties go to the simpler setting: smaller k, fewer trees, smaller
    max_samples (exact equality of F1, as in choose_window)."""
    results = list(results)
    if not results:
        raise ValueError("No results to choose from.")

    def key(result: IForestResult):
        s = result.settings
        return (-result.plain.pooled.f1, s.k, s.n_estimators, s.max_samples)

    return min(results, key=key)
