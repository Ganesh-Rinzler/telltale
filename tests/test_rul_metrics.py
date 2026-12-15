"""Tests for the RUL metrics on hand-checkable values."""

import math

import numpy as np
import pytest

from telltale.eval.rul_metrics import (
    constant_reference,
    nasa_score,
    reference_predictions,
    rmse,
    rul_results_table,
    score_rul,
)

E = math.e


def test_rmse_by_hand():
    assert rmse([2, 4], [0, 0]) == pytest.approx(math.sqrt(10))  # sqrt((4 + 16) / 2)
    assert rmse([5, 5], [5, 5]) == 0.0


def test_nasa_score_at_the_two_scales():
    assert nasa_score([-13.0], [0.0]).total == pytest.approx(E - 1)  # d = -13: e^1 - 1
    assert nasa_score([10.0], [0.0]).total == pytest.approx(E - 1)  # d = +10: e^1 - 1
    assert nasa_score([7.0], [7.0]).total == 0.0  # d = 0


def test_late_costs_more_than_early_of_the_same_size():
    early = nasa_score([90.0], [100.0]).total  # d = -10: e^(10/13) - 1
    late = nasa_score([110.0], [100.0]).total  # d = +10: e^(10/10) - 1
    assert early == pytest.approx(math.exp(10 / 13) - 1)
    assert late == pytest.approx(E - 1)
    assert late > early
    assert late / early == pytest.approx((E - 1) / (math.exp(10 / 13) - 1))


def test_total_and_mean_per_point():
    # Two points: d = +10 (cost e - 1) and d = 0 (cost 0).
    score = nasa_score([110.0, 50.0], [100.0, 50.0])
    assert score.total == pytest.approx(E - 1)
    assert score.mean == pytest.approx((E - 1) / 2)


def test_score_rul_combines_both():
    s = score_rul([110.0, 50.0], [100.0, 50.0])
    assert s.rmse == pytest.approx(math.sqrt(50))
    assert s.nasa.total == pytest.approx(E - 1)


@pytest.mark.parametrize(
    ("pred", "true", "message"),
    [
        ([], [], "non-empty"),
        ([1.0, 2.0], [1.0], "differ in length"),
        ([[1.0, 2.0]], [[1.0, 2.0]], "one-dimensional"),
        ([float("nan")], [1.0], "finite"),
        ([1.0], [float("inf")], "finite"),
    ],
)
def test_bad_inputs(pred, true, message):
    for function in (rmse, nasa_score):
        with pytest.raises(ValueError, match=message):
            function(pred, true)


def test_constant_reference_is_the_mean_over_rows():
    # Fit engines with 3 and 1 capped rows: the mean is over the 4 rows, not over 2 engines.
    assert constant_reference([10, 20, 30, 100]) == 40.0
    with pytest.raises(ValueError, match="non-empty"):
        constant_reference([])


def test_reference_predictions():
    assert reference_predictions(40.0, 3).tolist() == [40.0, 40.0, 40.0]
    with pytest.raises(ValueError, match="positive"):
        reference_predictions(40.0, 0)


def test_table_reference_row_first_and_differences():
    true = np.array([100.0, 50.0])
    table = rul_results_table(true, {"model": np.array([100.0, 50.0])}, reference_value=75.0)
    lines = table.splitlines()
    assert lines[2].startswith("| constant reference | 25.00 |")  # |d| = 25 for both points
    perfect = lines[3].split("|")
    assert perfect[2].strip() == "0.00"  # perfect model: RMSE 0
    assert perfect[5].strip() == "-25.00"  # RMSE vs reference
    assert "negative is better" in table


def test_reference_scored_as_a_model_has_zero_differences():
    true = np.array([100.0, 50.0, 20.0])
    table = rul_results_table(true, {"same": reference_predictions(60.0, 3)}, 60.0)
    row = table.splitlines()[3].split("|")
    assert [cell.strip() for cell in row[5:8]] == ["+0.00", "+0.0", "+0.00"]


def test_table_rejects_a_model_named_like_the_reference():
    with pytest.raises(ValueError, match="reserved"):
        rul_results_table([1.0], {"constant reference": [1.0]}, 1.0)
