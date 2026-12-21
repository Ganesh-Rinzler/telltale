"""Tests for split conformal intervals and their report, on synthetic engines only."""

import numpy as np
import pytest
from test_rul_final_eval import FIT, make_configs, make_frame

from telltale.rul import conformal, intervals_report
from telltale.rul import final_eval as fe
from telltale.rul.features import fit_feature_spec

CALIBRATION_CUTS = {4: [40], 5: [50]}
LIFETIMES = {4: 75, 5: 85}
COLUMNS = ["a", "b"]


@pytest.mark.parametrize(("n", "k"), [(20, 19), (9, 9), (19, 18), (100, 91)])
def test_rank(n: int, k: int) -> None:
    assert conformal.conformal_rank(n, 0.1) == k


def test_too_few_points_refuses() -> None:
    with pytest.raises(ValueError, match="too few"):
        conformal.conformal_rank(8, 0.1)
    with pytest.raises(ValueError, match="too few"):
        conformal.conformal_quantile([1.0] * 8)


def test_quantile_is_the_kth_smallest_of_unsorted_scores_with_ties() -> None:
    scores = [7, 1, 20, 3, 3, 5, 2, 30, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    assert conformal.conformal_quantile(scores) == 20  # second largest of 20
    assert conformal.conformal_quantile([2.0] * 20) == 2.0
    with pytest.raises(ValueError, match="finite"):
        conformal.conformal_quantile([1.0] * 19 + [float("nan")])


def test_residuals_use_the_uncapped_truth() -> None:
    np.testing.assert_allclose(conformal.absolute_residuals([200, 50], [320, 60]), [120, 10])


def test_intervals_are_symmetric_and_clipped_at_zero() -> None:
    lower, upper = conformal.split_intervals([100.0, 10.0, -50.0], 30.0)
    np.testing.assert_allclose(lower, [70, 0, 0])
    np.testing.assert_allclose(upper, [130, 40, 0])
    with pytest.raises(ValueError, match="at least 0"):
        conformal.split_intervals([1.0], -1.0)


def test_calibration_cuts_must_be_one_per_calibration_engine() -> None:
    good = {"cuts": {"calibration": {}}, "protocol": {"cuts_per_engine": 1}}
    assert conformal.check_calibration_cuts(good) == []
    bad = {"cuts": {"validation": {}}, "protocol": {"cuts_per_engine": 5}}
    assert len(conformal.check_calibration_cuts(bad)) == 2


@pytest.fixture(scope="module")
def fitted() -> tuple:
    frame = make_frame()
    spec = fit_feature_spec(frame, FIT, COLUMNS)
    baselines, gbm = make_configs(spec)
    return frame, fe.refit_models(frame, FIT, spec, baselines, gbm)


def scores_of(models, frame) -> np.ndarray:
    return conformal.calibration_scores(models, frame, CALIBRATION_CUTS, LIFETIMES)


def test_one_score_per_calibration_engine_against_true_rul(fitted: tuple) -> None:
    frame, models = fitted
    scores = scores_of(models, frame)
    points = fe.cut_points_of(CALIBRATION_CUTS, LIFETIMES)
    pred = fe.predict_models(models, frame, points)[fe.GBM]
    np.testing.assert_allclose(scores, np.abs(np.array([75 - 40, 85 - 50]) - pred))


def test_scores_ignore_other_engines_and_cycles_after_the_cut(fitted: tuple) -> None:
    frame, models = fitted
    changed = frame.copy()
    after = ((changed["unit"] == 4) & (changed["cycle"] > 40)) | (
        (changed["unit"] == 5) & (changed["cycle"] > 50)
    )
    changed.loc[after | changed["unit"].isin(FIT), ["a", "b"]] += 1000.0
    np.testing.assert_array_equal(scores_of(models, changed), scores_of(models, frame))


def test_scores_follow_the_rows_up_to_the_cut(fitted: tuple) -> None:
    frame, models = fitted
    changed = frame.copy()
    changed.loc[(changed["unit"] == 4) & (changed["cycle"] <= 40), "a"] += 30.0
    assert scores_of(models, changed)[0] != scores_of(models, frame)[0]


# --- report ---


def test_late_summary_by_hand() -> None:
    share, largest = intervals_report.late_summary([10, 50, 50, 0], [12, 45, 20, 5])
    assert (share, largest) == (0.5, 30.0)
    assert intervals_report.late_summary([0, 0], [5, 6]) == (0.0, 0.0)


def test_report_states_threshold_and_flags_late_misses() -> None:
    true = [50] * 10
    good = intervals_report.format_method("m", [40] * 10, [60] * 10, true, true)
    assert "1.00 meets the threshold 0.80" in good and "FLAG" not in good
    late = intervals_report.format_method("m", [55] * 3 + [40] * 7, [60] * 10, true, true)
    assert "0.70 does NOT meet" in late and "FLAG: above 0.10" in late
    assert "largest 5.0 cycles" in late


def test_coverage_equal_to_the_threshold_meets_it() -> None:
    true = [50] * 10
    text = intervals_report.format_method("m", [55] * 2 + [40] * 8, [60] * 10, true, true)
    assert "0.80 meets" in text


def test_metrics_for_mlflow() -> None:
    got = intervals_report.method_metrics([40, 55], [60, 60], [50, 50])
    assert got["coverage"] == 0.5 and got["late_share_of_points"] == 0.5
    assert got["interval_score"] == pytest.approx((20 + 5 + 20 * 5) / 2)
