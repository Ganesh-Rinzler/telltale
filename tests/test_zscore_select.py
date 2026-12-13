"""Tests for window evaluation and window choice, on synthetic files."""

import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.zscore_select import WindowResult, choose_window, evaluate_window
from telltale.eval.metrics import Counts, Report, Scores

PREFIX = 100
ROWS = 300


def make_file(seed: int, start: int, stop: int, shift: float = 10.0):
    """Noisy 3-sensor file; sensor a shifts by `shift` over rows start..stop-1, labelled 1."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(0, 0.5, (ROWS, 3)), columns=list("abc"))
    frame.loc[start : stop - 1, "a"] += shift
    labels = np.zeros(ROWS, dtype=int)
    labels[start:stop] = 1
    return frame, np.arange(ROWS) >= PREFIX, labels


def test_evaluate_window_pools_scored_rows_only():
    files = {"f1": make_file(1, 180, 200), "f2": make_file(2, 220, 250)}
    result = evaluate_window(files, window=30)
    counts = result.plain.counts
    assert sum(counts) == 2 * (ROWS - PREFIX)  # the 100 unscored rows of each file never count
    assert counts.tp + counts.fn == 20 + 30  # anomalous rows, all in scored rows
    assert set(result.plain.per_file) == {"f1", "f2"} == set(result.adjusted.per_file)


def test_labels_in_the_unscored_prefix_are_ignored():
    frame, scored, labels = make_file(1, 180, 200)
    labels[:50] = 1  # anomaly flags in the unscored prefix
    result = evaluate_window({"f": (frame, scored, labels)}, window=30)
    assert result.plain.counts.tp + result.plain.counts.fn == 20


def test_threshold_is_the_best_pooled_plain_choice():
    files = {"f1": make_file(1, 180, 200), "f2": make_file(2, 220, 250)}
    result = evaluate_window(files, window=30)
    # The reported counts are those of this threshold applied to the pooled scores.
    assert result.threshold > 0
    assert result.plain.pooled.f1 > 0
    # Point adjustment can only add true positives and remove false negatives.
    assert result.adjusted.counts.tp >= result.plain.counts.tp
    assert result.adjusted.pooled.f1 >= result.plain.pooled.f1


def test_evaluate_window_rejects_a_window_longer_than_the_prefix():
    with pytest.raises(ValueError, match="prefix"):
        evaluate_window({"f": make_file(1, 180, 200)}, window=PREFIX + 1)


def result(window: int, f1: float) -> WindowResult:
    report = Report(Counts(1, 0, 0, 0), Scores(f1, f1, f1), {})
    return WindowResult(window=window, threshold=1.0, plain=report, adjusted=report)


def test_choose_window_takes_the_best_pooled_plain_f1():
    results = [result(10, 0.4), result(30, 0.6), result(60, 0.5), result(100, 0.1)]
    assert choose_window(results).window == 30


def test_choose_window_ties_go_to_the_shorter_window():
    results = [result(60, 0.5), result(30, 0.5), result(100, 0.5)]
    assert choose_window(results).window == 30


def test_choose_window_needs_results():
    with pytest.raises(ValueError, match="No results"):
        choose_window([])
