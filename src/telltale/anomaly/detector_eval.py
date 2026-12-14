"""Evaluate one detector's scores on a set of files: threshold, reports, reference.

evaluate_scores picks the threshold with the best pooled plain F1 (select_threshold), then reports,
at that threshold, pooled and per-file plain and point-adjusted scores. It also carries average
precision (threshold-free) and the flag-every-row reference on the same scored rows. Shared by the
rolling and the fixed z-score selection scripts. Nothing here loads files or knows split names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from telltale.eval.metrics import (
    Counts,
    RankingReport,
    Report,
    flag_all,
    score_files,
    score_ranking,
)
from telltale.eval.threshold import select_threshold


@dataclass(frozen=True)
class DetectorResult:
    """Everything reported for one detector setting, at its own best threshold."""

    threshold: float
    plain: Report
    adjusted: Report
    ranking: RankingReport  # average precision of the scores; no threshold involved
    flag_all: Report  # the flag-every-row reference on the same scored rows


def evaluate_at_threshold(
    scores: Mapping[str, np.ndarray], labels: Mapping[str, np.ndarray], threshold: float
) -> DetectorResult:
    """Report at a given threshold (`score >= threshold` is an alarm); nothing is selected."""
    if not np.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold}.")
    pairs = {file_id: (labels[file_id], scores[file_id] >= threshold) for file_id in scores}
    return DetectorResult(
        threshold=float(threshold),
        plain=score_files(pairs),
        adjusted=score_files(pairs, adjusted=True),
        ranking=score_ranking({file_id: (labels[file_id], scores[file_id]) for file_id in scores}),
        flag_all=flag_all(labels),
    )


def evaluate_scores(
    scores: Mapping[str, np.ndarray], labels: Mapping[str, np.ndarray]
) -> DetectorResult:
    """Choose the threshold and report; scores and labels cover each file's scored rows only."""
    choice = select_threshold(scores, labels)
    return evaluate_at_threshold(scores, labels, choice.threshold)


def alarm_rate(counts: Counts) -> float:
    """Share of scored rows that raise an alarm."""
    return (counts.tp + counts.fp) / sum(counts)


def f1_gap_to_flag_all(result: DetectorResult) -> float:
    """Pooled plain F1 of the detector minus pooled plain F1 of flagging every row."""
    return result.plain.pooled.f1 - result.flag_all.pooled.f1


def equals_flag_all(result: DetectorResult) -> bool:
    """True when the chosen threshold alarms on every scored row (identical pooled counts)."""
    return result.plain.counts == result.flag_all.counts
