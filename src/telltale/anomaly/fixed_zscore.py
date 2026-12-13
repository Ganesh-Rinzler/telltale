"""Fixed z-score: score each row against statistics learned once from normal training data.

Fit (training files only, equal weight per file; decided 2026-12-13). Per file and sensor, take the
standardized values of the normal rows (anomaly == 0) after the unscored first window: m_f is their
mean and v_f their variance (ddof=1). With K files:
    fitted mean     = mean of the m_f
    fitted variance = mean of the v_f + variance of the m_f (ddof=0: the K files are the whole set)
The first window is left out because each file is standardized with it, so it has mean 0 and std 1
by construction and would only reflect the preprocessing. Files count equally because one file
(anomaly-free) holds roughly 40% of the normal rows; pooling rows would make "normal" mostly that
file. The between-file term keeps the level differences between files in the fitted spread.

Score per scored row: max over sensors of |x - mean| / max(std, floor), with the floor in
standardized units (ZSCORE_FLOOR, as for the rolling variant). A row's score depends on that row
and the fitted numbers only: no window, so no look-ahead. Nothing here loads files or knows split
names; the caller passes training files to fit and validation files to evaluate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from telltale.anomaly.detector_eval import DetectorResult, evaluate_scores
from telltale.anomaly.prepare import PreparedFile
from telltale.anomaly.zscore import ZSCORE_FLOOR
from telltale.eval.metrics import as_labels


@dataclass(frozen=True)
class FixedZscore:
    """Fitted per-sensor mean and std (before the floor), the floor, and what they came from."""

    mean: pd.Series
    std: pd.Series
    floor: float
    n_files: int
    n_rows: int  # normal rows used, over all files


def _check_floor(floor: float) -> None:
    if not (np.isfinite(floor) and floor > 0):
        raise ValueError(f"floor must be positive and finite, got {floor}.")


def fit_fixed_zscore(files: Mapping[str, PreparedFile], floor: float = ZSCORE_FLOOR) -> FixedZscore:
    """Fit mean and std from the normal, scored rows of the given (training) files."""
    _check_floor(floor)
    if not files:
        raise ValueError("No training files given.")
    columns: list[str] | None = None
    means, variances, n_rows = [], [], 0
    for file_id, (standardized, scored, labels) in files.items():
        if columns is None:
            columns = list(standardized.columns)
        elif list(standardized.columns) != columns:
            raise ValueError(f"{file_id}: sensor columns differ from the other files.")
        values = standardized.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{file_id}: sensor values must be finite.")
        scored = np.asarray(scored)
        anomalous = as_labels(labels, f"labels[{file_id}]")
        if not (len(scored) == len(anomalous) == len(values)):
            raise ValueError(f"{file_id}: rows, mask and labels differ in length.")
        rows = values[scored.astype(bool) & ~anomalous]
        if len(rows) < 2:
            raise ValueError(f"{file_id}: fewer than 2 normal scored rows to fit on.")
        means.append(rows.mean(axis=0))
        variances.append(rows.var(axis=0, ddof=1))
        n_rows += len(rows)
    file_means, file_variances = np.array(means), np.array(variances)
    mean = file_means.mean(axis=0)
    variance = file_variances.mean(axis=0) + file_means.var(axis=0, ddof=0)
    return FixedZscore(
        mean=pd.Series(mean, index=columns),
        std=pd.Series(np.sqrt(variance), index=columns),
        floor=float(floor),
        n_files=len(files),
        n_rows=n_rows,
    )


def fixed_zscore_scores(model: FixedZscore, standardized: pd.DataFrame, scored: np.ndarray):
    """Score each scored row: max over sensors of |x - mean| / max(std, floor)."""
    if set(standardized.columns) != set(model.mean.index):
        raise ValueError("Sensor columns differ from the fitted model.")
    values = standardized[model.mean.index].to_numpy(dtype=float)
    scored = np.asarray(scored)
    if scored.dtype != bool or scored.shape != (len(values),):
        raise ValueError("Scored mask must be a boolean array with one entry per row.")
    if not np.isfinite(values).all():
        raise ValueError("Sensor values must be finite (no missing values).")
    spread = np.maximum(model.std.to_numpy(), model.floor)
    z = (values[scored] - model.mean.to_numpy()) / spread
    return np.abs(z).max(axis=1)


def evaluate_fixed_zscore(model: FixedZscore, files: Mapping[str, PreparedFile]) -> DetectorResult:
    """Score every (validation) file, choose the threshold, report at that threshold."""
    scores: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    for file_id, (standardized, scored, all_labels) in files.items():
        scores[file_id] = fixed_zscore_scores(model, standardized, scored)
        labels[file_id] = np.asarray(all_labels)[scored]  # unscored rows never enter metrics
    return evaluate_scores(scores, labels)
