"""Choose the alarm threshold that maximizes pooled plain F1.

An alarm is score >= threshold. Candidates are the distinct scores that were given. Rows of all
files are pooled (same objective as telltale.eval.metrics.score_files, plain), so one sorted pass
with cumulative counts gives TP, FP and FN for every candidate.

Ties (equal F1, exact because F1 = 2TP / (2TP + FP + FN) is a correctly rounded division): the
larger threshold wins, i.e. the one with fewer alarms.
The best threshold is itself one of the given scores, so on the data it was chosen on the result
is slightly optimistic. The lowest candidate alarms every row, so the best F1 is always above 0
once the pool has an anomalous row.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from telltale.eval.metrics import Counts, Scores, as_labels, precision_recall_f1


@dataclass(frozen=True)
class ThresholdChoice:
    """The chosen threshold and the pooled plain counts and scores it gives."""

    threshold: float
    counts: Counts
    scores: Scores


def select_threshold(
    scores: Mapping[str, ArrayLike], labels: Mapping[str, ArrayLike]
) -> ThresholdChoice:
    """Threshold with the highest pooled plain F1 over {file_id: scores} and {file_id: labels}.

    Each file's scores and labels cover its scored rows only and have the same length. The pool
    must contain at least one anomalous row.
    """
    if not scores or set(scores) != set(labels):
        raise ValueError("scores and labels must name the same, non-empty set of files.")
    score_parts, label_parts = [], []
    for file_id in scores:
        file_scores = np.asarray(scores[file_id], dtype=float)
        file_labels = as_labels(labels[file_id], f"labels[{file_id}]")
        if file_scores.shape != file_labels.shape:
            raise ValueError(f"{file_id}: {file_scores.size} scores, {file_labels.size} labels.")
        score_parts.append(file_scores)
        label_parts.append(file_labels)
    pooled_scores = np.concatenate(score_parts)
    pooled_labels = np.concatenate(label_parts)
    if not np.isfinite(pooled_scores).all():
        raise ValueError("Scores must be finite.")
    positives = int(pooled_labels.sum())
    if positives == 0:
        raise ValueError("No anomalous rows in the pool: F1 is undefined.")

    order = np.argsort(pooled_scores, kind="stable")
    ascending = pooled_scores[order]
    # positives_from[i]: anomalous rows among sorted rows i .. end.
    positives_from = np.concatenate((np.cumsum(pooled_labels[order][::-1])[::-1], [0]))

    candidates = np.unique(ascending)[::-1]  # largest first, so argmax's first hit is the largest
    first = np.searchsorted(ascending, candidates, side="left")  # first row with score >= candidate
    alarms = len(ascending) - first
    tp = positives_from[first]
    fp = alarms - tp
    fn = positives - tp
    f1 = 2 * tp / (2 * tp + fp + fn)  # denominator >= positives > 0

    best = int(np.argmax(f1))
    counts = Counts(
        tp=int(tp[best]),
        fp=int(fp[best]),
        fn=int(fn[best]),
        tn=int(len(ascending) - alarms[best] - fn[best]),
    )
    return ThresholdChoice(float(candidates[best]), counts, precision_recall_f1(counts))
