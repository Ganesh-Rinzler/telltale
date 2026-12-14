"""Tests for the shared detector evaluation core, on hand-made scores."""

import numpy as np
import pytest

from telltale.anomaly.detector_eval import (
    alarm_rate,
    equals_flag_all,
    evaluate_at_threshold,
    evaluate_scores,
    f1_gap_to_flag_all,
)
from telltale.eval.metrics import Counts

# Two files, scored rows only. Labels: file a has 2 anomalous rows of 5, file b has 1 of 5.
SCORES = {"a": np.array([0.1, 0.2, 0.9, 0.8, 0.3]), "b": np.array([0.1, 0.2, 0.7, 0.3, 0.4])}
LABELS = {"a": np.array([0, 0, 1, 1, 0]), "b": np.array([0, 0, 1, 0, 0])}


def test_threshold_and_counts_by_hand():
    # Pooled by score: 0.9(1) 0.8(1) 0.7(1) 0.4(0) 0.3(0) 0.3(0) 0.2 0.2 0.1 0.1: the first three
    # rows are exactly the three anomalous rows, so threshold 0.7 gives TP 3, FP 0, FN 0.
    result = evaluate_scores(SCORES, LABELS)
    assert result.threshold == 0.7
    assert result.plain.counts == Counts(3, 0, 0, 7)
    assert result.plain.pooled.f1 == 1.0
    assert result.ranking.pooled == 1.0  # a perfect ranking


def test_reference_is_flag_all_on_the_same_rows():
    result = evaluate_scores(SCORES, LABELS)
    assert result.flag_all.counts == Counts(3, 7, 0, 0)  # 3 anomalous of 10 rows
    assert result.flag_all.pooled.f1 == pytest.approx(2 * 0.3 / 1.3)
    assert f1_gap_to_flag_all(result) == pytest.approx(1.0 - 2 * 0.3 / 1.3)
    assert not equals_flag_all(result)
    assert alarm_rate(result.plain.counts) == pytest.approx(0.3)


def test_constant_scores_collapse_to_the_reference():
    flat = {file_id: np.zeros(5) for file_id in SCORES}
    result = evaluate_scores(flat, LABELS)
    assert equals_flag_all(result)
    assert alarm_rate(result.plain.counts) == 1.0
    assert f1_gap_to_flag_all(result) == 0.0
    assert result.ranking.pooled == pytest.approx(0.3)  # the anomaly share


def test_point_adjustment_is_reported_per_file():
    # Scores 0.1 0.9 0.0 0.5 0.4 0.2, labels 0 1 1 0 0 0. Threshold 0.9: TP 1, FN 1, F1 2/3.
    # Threshold 0.0 (alarm everything): TP 2, FP 4, F1 2/3 too; the tie goes to the larger one.
    # Adjusted: the hit at row 1 fills the segment (rows 1-2), so TP 2 and FN 0.
    scores = {"a": np.array([0.1, 0.9, 0.0, 0.5, 0.4, 0.2])}
    result = evaluate_scores(scores, {"a": np.array([0, 1, 1, 0, 0, 0])})
    assert result.threshold == 0.9
    assert result.plain.counts == Counts(1, 0, 1, 4)
    assert result.adjusted.counts == Counts(2, 0, 0, 4)


def test_alarm_rate_by_hand():
    assert alarm_rate(Counts(tp=2, fp=3, fn=1, tn=4)) == pytest.approx(0.5)


def test_evaluate_at_threshold_matches_selection_and_never_selects():
    chosen = evaluate_scores(SCORES, LABELS)
    same = evaluate_at_threshold(SCORES, LABELS, chosen.threshold)
    assert same == chosen
    # A worse fixed threshold is used as given, not replaced by the best one.
    worse = evaluate_at_threshold(SCORES, LABELS, 0.3)
    assert worse.threshold == 0.3
    assert worse.plain.counts == Counts(3, 3, 0, 4)  # alarms: 0.9 0.8 0.7 0.4 0.3 0.3
    assert worse.plain.pooled.f1 < chosen.plain.pooled.f1
