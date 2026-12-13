"""Metrics on small hand-made arrays; every expected value is worked out in a comment."""

import numpy as np
import pytest

from telltale.eval.metrics import (
    Counts,
    as_labels,
    average_precision,
    confusion_counts,
    file_counts,
    flag_all,
    point_adjust,
    precision_recall_f1,
    score_files,
    score_ranking,
    segments,
)

# index:   0  1  2  3  4  5  6  7  8  9
TRUE_10 = [0, 0, 1, 1, 1, 0, 0, 1, 1, 0]  # segments [2, 5) and [7, 9)
PRED_10 = [0, 1, 1, 0, 1, 0, 0, 0, 0, 1]
# TP: rows 2, 4 -> 2.  FP: rows 1, 9 -> 2.  FN: rows 3, 7, 8 -> 3.  TN: rows 0, 5, 6 -> 3.
# precision 2/4 = 0.5, recall 2/5 = 0.4, F1 = 2 * 0.5 * 0.4 / 0.9 = 4/9.


def test_counts_and_scores_by_hand() -> None:
    counts = confusion_counts(TRUE_10, PRED_10)
    assert counts == Counts(tp=2, fp=2, fn=3, tn=3)
    scores = precision_recall_f1(counts)
    assert scores.precision == pytest.approx(0.5)
    assert scores.recall == pytest.approx(0.4)
    assert scores.f1 == pytest.approx(4 / 9)


def test_bool_and_int_inputs_agree() -> None:
    as_bool = (np.array(TRUE_10, dtype=bool), np.array(PRED_10, dtype=bool))
    assert confusion_counts(*as_bool) == confusion_counts(TRUE_10, PRED_10)


# --- edge cases ---


def test_no_alarms_gives_zero_precision() -> None:
    scores = precision_recall_f1(confusion_counts([1, 1, 0], [0, 0, 0]))
    assert scores == (0.0, 0.0, 0.0)


def test_alarms_but_no_hits_gives_zero() -> None:
    # TP 0, FP 1, FN 2.
    scores = precision_recall_f1(confusion_counts([1, 1, 0], [0, 0, 1]))
    assert scores == (0.0, 0.0, 0.0)


def test_no_anomalous_rows_is_undefined() -> None:
    with pytest.raises(ValueError, match="undefined"):
        precision_recall_f1(confusion_counts([0, 0, 0], [0, 1, 0]))


@pytest.mark.parametrize(
    ("y_true", "y_pred", "message"),
    [
        ([], [], "empty"),
        ([0, 1], [0, 1, 1], "rows"),
        ([0, 2], [0, 1], "only 0 and 1"),
        ([0.0, 1.0], [0, 1], "dtype"),
        ([[0, 1]], [[0, 1]], "one-dimensional"),
    ],
)
def test_bad_inputs_raise(y_true, y_pred, message) -> None:
    with pytest.raises(ValueError, match=message):
        confusion_counts(y_true, y_pred)


def test_as_labels_returns_bool() -> None:
    assert as_labels([0, 1]).dtype == bool


# --- segments ---


@pytest.mark.parametrize(
    ("y_true", "expected"),
    [
        ([0, 0, 0], []),
        ([0, 1, 1, 0], [(1, 3)]),
        (TRUE_10, [(2, 5), (7, 9)]),
        ([1, 1, 0, 0], [(0, 2)]),  # at the very start
        ([0, 0, 1, 1], [(2, 4)]),  # at the very end
        ([1, 1, 1], [(0, 3)]),
    ],
)
def test_segments(y_true, expected) -> None:
    assert segments(y_true) == expected


# --- point adjustment ---


def test_point_adjust_fills_hit_segments_only() -> None:
    adjusted = point_adjust(TRUE_10, PRED_10)
    # Segment [2, 5) had hits at 2 and 4 -> filled. Segment [7, 9) had none -> still missed.
    # False alarms at 1 and 9 stay.
    assert adjusted.astype(int).tolist() == [0, 1, 1, 1, 1, 0, 0, 0, 0, 1]
    # TP 3, FP 2, FN 2: precision 0.6, recall 0.6, F1 0.6.
    scores = precision_recall_f1(file_counts(TRUE_10, PRED_10, adjusted=True))
    assert scores == pytest.approx((0.6, 0.6, 0.6))


def test_point_adjust_leaves_input_unchanged() -> None:
    pred = np.array(PRED_10, dtype=bool)
    point_adjust(TRUE_10, pred)
    assert pred.astype(int).tolist() == PRED_10


def test_point_adjust_inflates_a_poor_detector() -> None:
    # 200 rows, segments [20, 70) and [120, 170): 100 anomalous rows.
    # One alarm inside each segment (rows 30 and 150) and two false alarms (rows 5 and 190).
    y_true = np.zeros(200, dtype=bool)
    y_true[20:70] = y_true[120:170] = True
    y_pred = np.zeros(200, dtype=bool)
    y_pred[[5, 30, 150, 190]] = True

    # Plain: TP 2, FP 2, FN 98 -> precision 0.5, recall 0.02, F1 = 0.02 / 0.52 = 1/26.
    plain = precision_recall_f1(file_counts(y_true, y_pred))
    assert plain == pytest.approx((0.5, 0.02, 1 / 26))

    # Adjusted: TP 100, FP 2, FN 0 -> precision 100/102, recall 1, F1 = 200/202 = 100/101.
    adjusted = precision_recall_f1(file_counts(y_true, y_pred, adjusted=True))
    assert adjusted == pytest.approx((100 / 102, 1.0, 100 / 101))


# --- pooling across files ---

FILE_A = ([1, 1, 0, 0], [1, 1, 0, 0])  # TP 2: F1 1.0
FILE_B = ([1, 1, 1, 1, 1, 1, 0, 0], [1, 0, 0, 0, 0, 0, 1, 1])  # TP 1, FP 2, FN 5: F1 2/9


def test_pooled_f1_comes_from_summed_counts() -> None:
    report = score_files({"a": FILE_A, "b": FILE_B})
    # Sum: TP 3, FP 2, FN 5, TN 2 -> precision 3/5, recall 3/8, F1 = 2*(9/40)/(39/40) = 6/13.
    assert report.counts == Counts(tp=3, fp=2, fn=5, tn=2)
    assert report.pooled == pytest.approx((3 / 5, 3 / 8, 6 / 13))
    assert report.per_file["a"] == pytest.approx((1.0, 1.0, 1.0))
    assert report.per_file["b"] == pytest.approx((1 / 3, 1 / 6, 2 / 9))
    # The mean of per-file F1 is (1 + 2/9) / 2 = 11/18, not the pooled 6/13.
    mean_f1 = np.mean([scores.f1 for scores in report.per_file.values()])
    assert mean_f1 == pytest.approx(11 / 18)
    assert mean_f1 != pytest.approx(report.pooled.f1)


def test_point_adjustment_is_per_file() -> None:
    # File a ends in an anomaly with one hit; file b starts with an anomaly and has no hit.
    # Joined end to end they would form one segment [2, 6) with a hit, giving recall 1.
    files = {"a": ([0, 0, 1, 1], [0, 0, 1, 0]), "b": ([1, 1, 0, 0], [0, 0, 0, 0])}
    report = score_files(files, adjusted=True)
    # Per file: a's segment is filled (TP 2); b's is missed (FN 2). Recall 2/4.
    assert report.counts == Counts(tp=2, fp=0, fn=2, tn=4)
    assert report.pooled.recall == pytest.approx(0.5)


def test_file_without_anomalies_counts_in_pool_only() -> None:
    files = {"a": FILE_A, "normal": ([0, 0, 0, 0], [0, 1, 1, 0])}
    report = score_files(files)
    assert report.per_file["normal"] is None
    # Its two false alarms enter the pool: TP 2, FP 2 -> precision 0.5.
    assert report.counts == Counts(tp=2, fp=2, fn=0, tn=4)
    assert report.pooled.precision == pytest.approx(0.5)


def test_pool_without_anomalies_raises() -> None:
    with pytest.raises(ValueError, match="undefined"):
        score_files({"normal": ([0, 0], [0, 1])})


def test_no_files_raises() -> None:
    with pytest.raises(ValueError, match="No files"):
        score_files({})


# --- flag-every-row reference -----------------------------------------------------------------

# index:       0  1  2  3  4  5  6  7  8  9
LABELS_10 = [1, 0, 1, 0, 0, 1, 0, 0, 1, 0]  # 4 anomalous rows, share 0.4


def test_flag_all_by_hand() -> None:
    # Every row alarmed: TP 4, FP 6, FN 0, TN 0. Precision 4/10, recall 1, F1 = 2*0.4/1.4 = 4/7.
    report = flag_all({"a": LABELS_10})
    assert report.counts == Counts(4, 6, 0, 0)
    assert report.pooled.precision == pytest.approx(0.4)
    assert report.pooled.recall == 1.0
    assert report.pooled.f1 == pytest.approx(4 / 7)


def test_flag_all_f1_depends_only_on_the_anomaly_share() -> None:
    # share p: F1 = 2p / (1 + p). p = 0.2 -> 1/3.
    labels = [1, 0, 0, 0, 0] * 4
    assert flag_all({"a": labels}).pooled.f1 == pytest.approx(1 / 3)


def test_flag_all_pools_counts_and_reports_each_file() -> None:
    # File a: 4 of 10 anomalous. File b: 1 of 5. Pooled: TP 5, FP 10, F1 = 10 / 20 = 0.5.
    report = flag_all({"a": LABELS_10, "b": [0, 0, 1, 0, 0]})
    assert report.counts == Counts(5, 10, 0, 0)
    assert report.pooled.f1 == pytest.approx(0.5)
    assert report.per_file["a"].f1 == pytest.approx(4 / 7)
    assert report.per_file["b"].f1 == pytest.approx(1 / 3)  # p = 0.2


def test_flag_all_file_without_anomalies_only_adds_false_alarms() -> None:
    report = flag_all({"a": LABELS_10, "quiet": [0, 0, 0]})
    assert report.per_file["quiet"] is None
    assert report.counts == Counts(4, 9, 0, 0)


def test_flag_all_cannot_be_changed_by_point_adjustment() -> None:
    # Every row is already flagged, so adjusting adds nothing.
    plain = score_files({"a": (LABELS_10, [1] * 10)})
    adjusted = score_files({"a": (LABELS_10, [1] * 10)}, adjusted=True)
    assert plain.counts == adjusted.counts == flag_all({"a": LABELS_10}).counts


def test_flag_all_errors() -> None:
    with pytest.raises(ValueError, match="No anomalous"):
        flag_all({"a": [0, 0, 0]})
    with pytest.raises(ValueError, match="No files"):
        flag_all({})
    with pytest.raises(ValueError, match="empty"):
        flag_all({"a": []})


# --- average precision -------------------------------------------------------------------------

PERFECT = [9, 2, 8, 1, 0.5, 7, 0.4, 0.3, 6, 0.2]  # anomalous rows 0, 2, 5, 8 score highest
REVERSED = [-score for score in PERFECT]  # anomalous rows score lowest


def test_ap_perfect_ranking_is_one() -> None:
    assert average_precision(LABELS_10, PERFECT) == pytest.approx(1.0)


def test_ap_reversed_ranking() -> None:
    # Anomalous rows are ranked 7th, 8th, 9th, 10th: precision 1/7, 2/8, 3/9, 4/10; mean of them.
    expected = (1 / 7 + 2 / 8 + 3 / 9 + 4 / 10) / 4
    assert average_precision(LABELS_10, REVERSED) == pytest.approx(expected)


def test_ap_constant_score_is_the_anomaly_share() -> None:
    # All rows tie, so there is one step: precision 4/10 at recall 1.
    assert average_precision(LABELS_10, [3.0] * 10) == pytest.approx(0.4)


def test_ap_interleaved_by_hand() -> None:
    # Ranked 4, 3, 2, 1 with labels 1, 0, 1, 0: precision 1/1 at the first hit, 2/3 at the second.
    assert average_precision([1, 0, 1, 0], [4, 3, 2, 1]) == pytest.approx((1 + 2 / 3) / 2)


def test_ap_ignores_the_scale_of_the_scores() -> None:
    scaled = [100 * score + 7 for score in PERFECT]
    assert average_precision(LABELS_10, scaled) == average_precision(LABELS_10, PERFECT)


def test_ap_matches_the_textbook_formula_without_ties() -> None:
    rng = np.random.default_rng(5)
    labels = rng.random(200) < 0.3
    scores = rng.permutation(200).astype(float)  # all distinct
    order = np.argsort(-scores)
    hits = labels[order]
    precision_at_hits = np.cumsum(hits)[hits] / (np.flatnonzero(hits) + 1)
    assert average_precision(labels, scores) == pytest.approx(precision_at_hits.mean())


def test_pooled_ap_differs_from_the_mean_of_per_file_ap() -> None:
    # File a ranks perfectly (AP 1). File b is [1, 0] scored [1, 2]: its anomaly is ranked 2nd,
    # so AP = 1/2.
    files = {
        "a": ([1, 0], [3.0, 0.0]),
        "b": ([1, 0], [1.0, 2.0]),
    }
    report = score_ranking(files)
    assert report.per_file == {"a": pytest.approx(1.0), "b": pytest.approx(0.5)}
    # Pooled, by score: 3 (anomalous), 2 (normal), 1 (anomalous), 0 (normal):
    # precision 1/1 at the first hit, 2/3 at the second -> (1 + 2/3) / 2 = 5/6.
    assert report.pooled == pytest.approx(5 / 6)
    assert report.pooled != pytest.approx(np.mean([1.0, 0.5]))  # mean of per-file AP is 3/4


def test_ranking_file_without_anomalies_is_none_but_still_ranks_in_the_pool() -> None:
    files = {"a": ([1, 0], [1.0, 0.0]), "quiet": ([0, 0], [5.0, 4.0])}
    report = score_ranking(files)
    assert report.per_file["quiet"] is None
    # Quiet rows outrank the anomaly: pooled order 5 (n), 4 (n), 1 (a), 0 (n): AP = 1/3.
    assert report.pooled == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("y_true", "scores", "message"),
    [
        ([0, 0, 0], [1.0, 2.0, 3.0], "No anomalous"),
        ([1, 0], [1.0, np.nan], "finite"),
        ([1, 0], [1.0, np.inf], "finite"),
        ([1, 0, 1], [1.0, 2.0], "scores has shape"),
        ([], [], "empty"),
        ([1, 2], [1.0, 2.0], "only 0 and 1"),
    ],
)
def test_ap_errors(y_true, scores, message) -> None:
    with pytest.raises(ValueError, match=message):
        average_precision(y_true, scores)


def test_score_ranking_errors() -> None:
    with pytest.raises(ValueError, match="No files"):
        score_ranking({})
    with pytest.raises(ValueError, match="No anomalous"):
        score_ranking({"a": ([0, 0], [1.0, 2.0])})
