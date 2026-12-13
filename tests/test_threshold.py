"""Tests for pooled-F1 threshold selection, on small hand-checked arrays."""

import numpy as np
import pytest

from telltale.eval.metrics import confusion_counts, precision_recall_f1
from telltale.eval.threshold import select_threshold


def test_hand_checked_two_files():
    # Pooled, sorted by score (label in brackets): 0.9(1) 0.8(1) 0.7(0) 0.4(1) 0.3(0) 0.2(0) 0.1(0)
    # Threshold: TP FP FN -> F1 = 2TP / (2TP + FP + FN)
    #   0.9: 1 0 2 -> 0.500    0.8: 2 0 1 -> 0.800    0.7: 2 1 1 -> 0.667
    #   0.4: 3 1 0 -> 0.857    0.3: 3 2 0 -> 0.750    0.2: 3 3 0 -> 0.667   0.1: 3 4 0 -> 0.600
    scores = {"a": [0.1, 0.2, 0.9, 0.8], "b": [0.3, 0.7, 0.4]}
    labels = {"a": [0, 0, 1, 1], "b": [0, 0, 1]}
    choice = select_threshold(scores, labels)
    assert choice.threshold == 0.4
    assert tuple(choice.counts) == (3, 1, 0, 3)
    assert choice.scores.precision == pytest.approx(0.75)
    assert choice.scores.recall == 1.0
    assert choice.scores.f1 == pytest.approx(6 / 7)


def test_ties_go_to_the_larger_threshold():
    # Thresholds 4 and 1 both give F1 = 2/3 (TP 1, FN 1 versus TP 2, FP 2); 4 has fewer alarms.
    choice = select_threshold({"a": [4, 3, 2, 1]}, {"a": [1, 0, 0, 1]})
    assert choice.threshold == 4
    assert choice.scores.f1 == pytest.approx(2 / 3)


def test_all_scores_equal_alarms_every_row():
    choice = select_threshold({"a": [1.0, 1.0, 1.0]}, {"a": [0, 1, 0]})
    assert choice.threshold == 1.0
    assert tuple(choice.counts) == (1, 2, 0, 0)


def test_matches_brute_force_over_all_candidates():
    rng = np.random.default_rng(3)
    scores = {f: rng.integers(0, 15, 80).astype(float) for f in "abc"}  # many ties on purpose
    labels = {f: rng.random(80) < 0.2 for f in "abc"}
    pooled_scores = np.concatenate(list(scores.values()))
    pooled_labels = np.concatenate(list(labels.values()))

    best = max(
        (
            (precision_recall_f1(confusion_counts(pooled_labels, pooled_scores >= t)).f1, t)
            for t in np.unique(pooled_scores)
        ),
    )  # max of (F1, threshold): the largest threshold among equal F1
    choice = select_threshold(scores, labels)
    assert choice.threshold == best[1]
    assert choice.scores.f1 == best[0]
    assert choice.counts == confusion_counts(pooled_labels, pooled_scores >= choice.threshold)


def test_a_file_without_anomalies_still_costs_false_alarms():
    scores = {"anomalous": [0.1, 0.9], "quiet": [0.8, 0.2]}
    labels = {"anomalous": [0, 1], "quiet": [0, 0]}
    choice = select_threshold(scores, labels)
    assert choice.threshold == 0.9  # 0.8 would add a false alarm from the quiet file
    assert tuple(choice.counts) == (1, 0, 0, 3)


def test_best_f1_is_never_zero_when_the_pool_has_anomalies():
    # The anomalous row has the lowest score, but alarming every row still finds it.
    choice = select_threshold({"a": [9.0, 8.0, 1.0]}, {"a": [0, 0, 1]})
    assert choice.threshold == 1.0
    assert choice.scores.f1 > 0


def test_no_anomalous_rows_in_the_pool_raises():
    with pytest.raises(ValueError, match="No anomalous"):
        select_threshold({"a": [1.0, 2.0]}, {"a": [0, 0]})


def test_bad_input_raises():
    with pytest.raises(ValueError, match="same"):
        select_threshold({"a": [1.0]}, {"b": [1]})
    with pytest.raises(ValueError, match="same"):
        select_threshold({}, {})
    with pytest.raises(ValueError, match="scores"):
        select_threshold({"a": [1.0, 2.0]}, {"a": [1]})
    with pytest.raises(ValueError, match="finite"):
        select_threshold({"a": [1.0, np.nan]}, {"a": [1, 0]})
    with pytest.raises(ValueError, match="labels"):
        select_threshold({"a": [1.0, 2.0]}, {"a": [1, 2]})
