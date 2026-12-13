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
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike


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
