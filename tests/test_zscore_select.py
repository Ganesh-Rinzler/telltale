"""Tests for window evaluation and window choice, on synthetic files."""

import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.detector_eval import alarm_rate, equals_flag_all, f1_gap_to_flag_all
from telltale.anomaly.zscore import rolling_zscore_scores
from telltale.anomaly.zscore_select import WindowResult, choose_window, evaluate_window
from telltale.eval.metrics import Counts, RankingReport, Report, Scores, score_ranking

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


def result(window: int, f1: float, flag_all_f1: float = 0.0) -> WindowResult:
    report = Report(Counts(1, 0, 0, 0), Scores(f1, f1, f1), {})
    reference = Report(Counts(1, 3, 0, 0), Scores(0.25, 1.0, flag_all_f1), {})
    return WindowResult(
        window=window,
        threshold=1.0,
        plain=report,
        adjusted=report,
        ranking=RankingReport(pooled=0.5, per_file={}),
        flag_all=reference,
    )


def test_flag_all_reference_uses_the_scored_rows_only():
    files = {"f1": make_file(1, 180, 200), "f2": make_file(2, 220, 250)}
    reference = evaluate_window(files, window=30).flag_all
    # 400 scored rows, 50 anomalous: every row alarmed, so precision is the share 50 / 400.
    assert reference.counts == Counts(50, 350, 0, 0)
    assert reference.pooled.precision == pytest.approx(50 / 400)
    assert reference.pooled.recall == 1.0
    assert set(reference.per_file) == {"f1", "f2"}


def test_unscored_labels_never_reach_the_reference_or_ap():
    frame, scored, labels = make_file(1, 180, 200)
    labels[:50] = 1  # anomaly flags in the unscored prefix
    result = evaluate_window({"f": (frame, scored, labels)}, window=30)
    assert result.flag_all.counts == Counts(20, 180, 0, 0)  # 200 scored rows, 20 anomalous
    # 20 anomalous of 200 scored rows: the no-skill level is 0.1; the shifted rows rank above it.
    assert result.ranking.per_file["f"] > 20 / 200


def test_average_precision_does_not_depend_on_the_threshold():
    files = {"f1": make_file(1, 180, 200), "f2": make_file(2, 220, 250)}
    result = evaluate_window(files, window=30)
    # Recomputed directly from the window's scores and the scored labels; no threshold involved.
    direct = score_ranking(
        {
            file_id: (
                np.asarray(labels)[scored],
                rolling_zscore_scores(frame, scored, 30),
            )
            for file_id, (frame, scored, labels) in files.items()
        }
    )
    assert result.ranking == direct
    # 50 anomalous of 400 scored rows: the no-skill level is 0.125. The window absorbs the shift,
    # so the ranking is only modestly better than that (the H1.1 effect).
    assert result.ranking.pooled > 50 / 400


def test_a_detector_that_ranks_well_beats_the_reference():
    files = {"f1": make_file(1, 180, 200), "f2": make_file(2, 220, 250)}
    result = evaluate_window(files, window=30)
    assert f1_gap_to_flag_all(result) > 0
    assert not equals_flag_all(result)
    assert alarm_rate(result.plain.counts) < 1.0


def test_flat_scores_collapse_to_the_reference():
    # Sensors that never move give identical (zero) scores: the only threshold alarms every row.
    flat = pd.DataFrame(np.zeros((ROWS, 3)), columns=list("abc"))
    labels = np.zeros(ROWS, dtype=int)
    labels[180:200] = 1
    result = evaluate_window({"f": (flat, np.arange(ROWS) >= PREFIX, labels)}, window=30)
    assert equals_flag_all(result)
    assert alarm_rate(result.plain.counts) == 1.0
    assert f1_gap_to_flag_all(result) == 0.0
    assert result.ranking.pooled == pytest.approx(20 / 200)  # constant score: the anomaly share


def test_gap_and_alarm_rate_by_hand():
    assert f1_gap_to_flag_all(result(30, f1=0.75, flag_all_f1=0.5)) == pytest.approx(0.25)
    assert alarm_rate(Counts(tp=2, fp=3, fn=1, tn=4)) == pytest.approx(0.5)


def test_choose_window_takes_the_best_pooled_plain_f1():
    results = [result(10, 0.4), result(30, 0.6), result(60, 0.5), result(100, 0.1)]
    assert choose_window(results).window == 30


def test_choose_window_ties_go_to_the_shorter_window():
    results = [result(60, 0.5), result(30, 0.5), result(100, 0.5)]
    assert choose_window(results).window == 30


def test_choose_window_needs_results():
    with pytest.raises(ValueError, match="No results"):
        choose_window([])
