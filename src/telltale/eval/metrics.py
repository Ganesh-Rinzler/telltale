"""Precision, recall and F1 for row-level anomaly labels, plain and point-adjusted.

Inputs are one file's scored rows: y_true (labels) and y_pred (alarms), one-dimensional, the same
non-zero length, boolean or 0/1 integers. Masking out unscored rows (protocol C's first 100) is
the caller's job.

Edge cases:
- No alarms at all (TP + FP = 0): precision 0.0.
- Precision + recall = 0: F1 0.0.
- No anomalous rows (TP + FN = 0): recall is undefined, so precision_recall_f1 raises.
  score_files reports such a file as None in its per-file table and still adds its counts
  (its false alarms) to the pool; the pool itself must contain anomalous rows.
- Empty arrays, different lengths, other values or shapes: ValueError.

Aggregation across files (decided 2026-12-10, option C): point adjustment is applied inside each
file, counts are summed over files, and F1 is computed once from the sum. That pooled F1 is the
headline and the threshold objective; per-file scores are a diagnostic only.

Reference (decided 2026-12-13): flag_all scores a "detector" that alarms on every row. Its recall
is 1 and its precision is the anomaly share, so a detector whose F1 does not beat it shows no
skill. Report it next to every detector. Point adjustment cannot change it.

Average precision (decided 2026-12-13): threshold-free secondary metric, from
sklearn.metrics.average_precision_score. Rows with equal scores form one step, so a constant
score gives the anomaly share. score_ranking pools all scored rows of all files (scores and labels
concatenated), which assumes scores are comparable across files (protocol C standardization);
the per-file values do not need that and are a diagnostic. There is no point-adjusted AP.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score


class Counts(NamedTuple):
    """Confusion counts over rows."""

    tp: int
    fp: int
    fn: int
    tn: int


class Scores(NamedTuple):
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class Report:
    """Result over several files: pooled counts and scores, plus per-file scores."""

    counts: Counts
    pooled: Scores
    per_file: dict[str, Scores | None]  # None: the file has no anomalous rows


def as_labels(values: ArrayLike, name: str = "labels") -> np.ndarray:
    """Return a 1-D boolean array; raise unless values are non-empty booleans or 0/1 integers."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}.")
    if array.size == 0:
        raise ValueError(f"{name} is empty.")
    if array.dtype == bool:
        return array
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be boolean or 0/1 integers, got dtype {array.dtype}.")
    bad = sorted(int(value) for value in np.unique(array) if value not in (0, 1))
    if bad:
        raise ValueError(f"{name} must contain only 0 and 1, found {bad}.")
    return array.astype(bool)


def _pair(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    true = as_labels(y_true, "y_true")
    pred = as_labels(y_pred, "y_pred")
    if true.shape != pred.shape:
        raise ValueError(f"y_true has {true.size} rows, y_pred has {pred.size}.")
    return true, pred


def confusion_counts(y_true: ArrayLike, y_pred: ArrayLike) -> Counts:
    """Count TP, FP, FN and TN over rows."""
    true, pred = _pair(y_true, y_pred)
    return Counts(
        tp=int(np.sum(true & pred)),
        fp=int(np.sum(~true & pred)),
        fn=int(np.sum(true & ~pred)),
        tn=int(np.sum(~true & ~pred)),
    )


def precision_recall_f1(counts: Counts) -> Scores:
    """Precision, recall and F1 from counts, with the edge cases in the module docstring."""
    if counts.tp + counts.fn == 0:
        raise ValueError("No anomalous rows: recall and F1 are undefined.")
    alarms = counts.tp + counts.fp
    precision = counts.tp / alarms if alarms else 0.0
    recall = counts.tp / (counts.tp + counts.fn)
    total = precision + recall
    f1 = 2 * precision * recall / total if total else 0.0
    return Scores(precision, recall, f1)


def segments(y_true: ArrayLike) -> list[tuple[int, int]]:
    """Maximal runs of anomalous rows as half-open (start, end) index pairs."""
    true = as_labels(y_true, "y_true")
    edges = np.diff(np.concatenate(([0], true.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]


def point_adjust(y_true: ArrayLike, y_pred: ArrayLike) -> np.ndarray:
    """Flag every row of a true segment that has at least one alarm; leave other rows as they are.

    Apply to one file at a time: segments must not run across file boundaries.
    """
    true, pred = _pair(y_true, y_pred)
    adjusted = pred.copy()
    for start, end in segments(true):
        if pred[start:end].any():
            adjusted[start:end] = True
    return adjusted


def file_counts(y_true: ArrayLike, y_pred: ArrayLike, adjusted: bool = False) -> Counts:
    """Counts for one file, optionally after point adjustment."""
    pred = point_adjust(y_true, y_pred) if adjusted else y_pred
    return confusion_counts(y_true, pred)


def score_files(files: Mapping[str, tuple[ArrayLike, ArrayLike]], adjusted: bool = False) -> Report:
    """Pooled and per-file scores over {file_id: (y_true, y_pred)}.

    Each file is point-adjusted on its own (if adjusted), then counts are summed.
    """
    if not files:
        raise ValueError("No files to score.")
    per_file: dict[str, Scores | None] = {}
    tp = fp = fn = tn = 0
    for file_id, (y_true, y_pred) in files.items():
        counts = file_counts(y_true, y_pred, adjusted)
        tp, fp, fn, tn = tp + counts.tp, fp + counts.fp, fn + counts.fn, tn + counts.tn
        has_anomaly = counts.tp + counts.fn > 0
        per_file[file_id] = precision_recall_f1(counts) if has_anomaly else None
    pooled = Counts(tp, fp, fn, tn)
    return Report(counts=pooled, pooled=precision_recall_f1(pooled), per_file=per_file)


def flag_all(labels: Mapping[str, ArrayLike]) -> Report:
    """Reference: alarm on every row of each file {file_id: labels}; pooled and per-file scores."""
    pairs = {}
    for file_id, values in labels.items():
        true = as_labels(values, f"labels[{file_id}]")
        pairs[file_id] = (true, np.ones_like(true))
    return score_files(pairs)


@dataclass(frozen=True)
class RankingReport:
    """Average precision over several files: pooled, and per file (None: no anomalous rows)."""

    pooled: float
    per_file: dict[str, float | None]


def _ranking_pair(y_true: ArrayLike, scores: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    true = as_labels(y_true, "y_true")
    values = np.asarray(scores, dtype=float)
    if values.shape != true.shape:
        raise ValueError(f"y_true has {true.size} rows, scores has shape {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("Scores must be finite.")
    return true, values


def average_precision(y_true: ArrayLike, scores: ArrayLike) -> float:
    """Average precision of a ranking; raise if there are no anomalous rows."""
    true, values = _ranking_pair(y_true, scores)
    if not true.any():
        raise ValueError("No anomalous rows: average precision is undefined.")
    return float(average_precision_score(true, values))


def score_ranking(files: Mapping[str, tuple[ArrayLike, ArrayLike]]) -> RankingReport:
    """Pooled and per-file average precision over {file_id: (y_true, scores)}."""
    if not files:
        raise ValueError("No files to score.")
    pairs = {file_id: _ranking_pair(*pair) for file_id, pair in files.items()}
    per_file = {
        file_id: average_precision(true, values) if true.any() else None
        for file_id, (true, values) in pairs.items()
    }
    pooled = average_precision(
        np.concatenate([true for true, _ in pairs.values()]),
        np.concatenate([values for _, values in pairs.values()]),
    )
    return RankingReport(pooled=pooled, per_file=per_file)
