"""Choose the rolling z-score window and threshold on validation files.

evaluate_window scores each given file with one window, picks the pooled-plain-F1 threshold, and
reports pooled and per-file results, plain and point-adjusted, at that threshold. choose_window
picks the final window: highest pooled plain F1, ties to the shorter window. Nothing here loads
files or knows split names; the caller passes validation files only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from telltale.anomaly.zscore import ZSCORE_FLOOR, rolling_zscore_scores
from telltale.eval.metrics import Report, score_files
from telltale.eval.threshold import select_threshold

# One file: protocol-C-standardized sensors, the scored mask, and the labels of ALL rows.
PreparedFile = tuple[pd.DataFrame, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class WindowResult:
    """Everything reported for one window length, at its own best threshold."""

    window: int
    threshold: float
    plain: Report
    adjusted: Report


def evaluate_window(
    files: Mapping[str, PreparedFile], window: int, floor: float = ZSCORE_FLOOR
) -> WindowResult:
    """Score every file with this window, choose the threshold, report at that threshold."""
    scores: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    for file_id, (standardized, scored, all_labels) in files.items():
        scores[file_id] = rolling_zscore_scores(standardized, scored, window, floor)
        labels[file_id] = np.asarray(all_labels)[scored]  # unscored rows never enter metrics
    choice = select_threshold(scores, labels)
    pairs = {file_id: (labels[file_id], scores[file_id] >= choice.threshold) for file_id in scores}
    return WindowResult(
        window=window,
        threshold=choice.threshold,
        plain=score_files(pairs),
        adjusted=score_files(pairs, adjusted=True),
    )


def choose_window(results: Iterable[WindowResult]) -> WindowResult:
    """Highest pooled plain F1; ties go to the shorter window."""
    results = list(results)
    if not results:
        raise ValueError("No results to choose from.")
    return min(results, key=lambda result: (-result.plain.pooled.f1, result.window))
