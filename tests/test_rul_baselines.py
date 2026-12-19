"""Tests for the RUL baselines and cap choice, on synthetic engines (no raw data)."""

import math

import numpy as np
import pandas as pd
import pytest

from telltale.eval.rul_metrics import NasaScore, RulScores, constant_reference
from telltale.rul.baselines import (
    CAP_GRID,
    BaselineResult,
    at_lower_edge,
    cap_label,
    capped_target,
    choose_cap,
    evaluate_predictions,
    fit_constant,
    fit_linear,
    fit_matrix,
    predict_linear,
    run_cap,
    select_engines,
    validation_points,
)
from telltale.rul.features import fit_feature_spec, standardize

LIVES = {1: 40, 2: 50, 3: 60, 4: 45, 5: 55, 6: 70}
FIT, VALIDATION, CALIBRATION = [1, 2, 3], [4, 5], [6]
CUTS = {4: [10, 20, 30], 5: [15, 25, 35]}


def make_frame(lifetimes: dict[int, int] = LIVES, seed: int = 0) -> pd.DataFrame:
    """Engines with cycles 1..L. Sensor a is exactly linear in RUL; b is independent noise."""
    rng = np.random.default_rng(seed)
    parts = []
    for unit, life in lifetimes.items():
        cycle = np.arange(1, life + 1)
        rul = life - cycle
        parts.append(
            pd.DataFrame(
                {
                    "unit": unit,
                    "cycle": cycle,
                    "a": 100.0 - 0.5 * rul,
                    "b": rng.normal(size=life),
                    "rul": rul,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def pipeline(frame: pd.DataFrame, cap):
    """Spec, fit matrix, validation points and the run_cap results for one cap."""
    spec = fit_feature_spec(frame, FIT, columns=["a", "b"])
    x_fit, fit_rul = fit_matrix(frame, spec, FIT)
    rows = frame[frame["unit"].isin(VALIDATION)]
    points = validation_points(standardize(rows, spec), CUTS, LIVES, spec.columns)
    return spec, x_fit, fit_rul, points, run_cap(x_fit, fit_rul, points, cap)


# --- cap and the constant ---


def test_capped_target_with_a_number_and_with_none():
    assert capped_target([0, 5, 9], 5).tolist() == [0, 5, 5]
    assert capped_target([0, 5, 9], None).tolist() == [0, 5, 9]


def test_constant_by_hand_over_rows_not_engines():
    # Engines of 3 and 5 cycles: RUL [2, 1, 0] and [4, 3, 2, 1, 0], 8 rows, sum 13.
    rul = [2, 1, 0, 4, 3, 2, 1, 0]
    assert fit_constant(rul, 2).value == pytest.approx(10 / 8)  # [2,1,0,2,2,2,1,0]
    assert fit_constant(rul, 1).value == pytest.approx(6 / 8)  # [1,1,0,1,1,1,1,0]
    assert fit_constant(rul, 100).value == pytest.approx(13 / 8)
    assert fit_constant(rul, None).value == pytest.approx(13 / 8)  # no cap equals a huge cap
    assert fit_constant(rul, 2).value == constant_reference(capped_target(rul, 2))


def test_the_constant_never_falls_as_the_cap_rises():
    # Lifetimes above the highest cap, so the cap matters at every step of the grid.
    rul = make_frame({1: 200, 2: 250, 3: 300})["rul"].to_numpy()
    values = [fit_constant(rul, cap).value for cap in CAP_GRID]
    assert values == sorted(values)
    assert values[0] < values[-1]


# --- linear regression ---


def test_least_squares_recovers_a_known_linear_rule():
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(60, 2)), columns=["p", "q"])
    y = 100.0 + 2.0 * x["p"] - 1.5 * x["q"]  # stays positive: it is a RUL target
    model = fit_linear(x, y, None)
    assert model.intercept == pytest.approx(100.0)
    assert model.coef == pytest.approx((2.0, -1.5))
    assert predict_linear(model, x) == pytest.approx(y.to_numpy())


def test_the_whole_pipeline_recovers_a_rule_that_is_exact_in_the_sensors():
    # RUL is exactly linear in sensor a, so with no cap every validation point is predicted exactly.
    _, _, _, points, (results, _, _) = pipeline(make_frame(), None)
    assert results["linear_regression"].scores.rmse == pytest.approx(0.0, abs=1e-8)
    assert results["linear_regression"].predictions == pytest.approx(points.true_rul)


def test_mean_fit_over_fit_rows_equals_the_constant_at_the_same_cap():
    # A property of least squares with an intercept: the fitted values average to the target mean.
    for cap in (20, 35, None):
        _, x_fit, fit_rul, _, (_, constant, linear) = pipeline(make_frame(), cap)
        assert predict_linear(linear, x_fit).mean() == pytest.approx(constant.value)


def test_the_target_is_capped_before_fitting():
    _, x_fit, fit_rul, _, (_, _, linear) = pipeline(make_frame(), 20)
    exact = fit_linear(x_fit, np.minimum(fit_rul, 20), None)
    assert linear.coef == pytest.approx(exact.coef) and linear.intercept == pytest.approx(
        exact.intercept
    )
    uncapped = fit_linear(x_fit, fit_rul, None)
    assert linear.intercept != pytest.approx(uncapped.intercept)


def test_a_duplicated_sensor_gives_the_same_predictions():
    rng = np.random.default_rng(2)
    x = pd.DataFrame(rng.normal(size=(50, 2)), columns=["p", "q"])
    y = 50.0 + x["p"] + 0.5 * x["q"] + rng.normal(scale=0.1, size=50)
    plain = predict_linear(fit_linear(x, y, None), x)
    doubled_x = x.assign(r=x["p"])
    doubled = predict_linear(fit_linear(doubled_x, y, None), doubled_x)
    assert doubled == pytest.approx(plain)


def test_fit_linear_checks_lengths():
    with pytest.raises(ValueError, match="rows"):
        fit_linear(pd.DataFrame({"p": [1.0, 2.0]}), [1.0], None)


# --- which engines are used ---


def test_select_engines_drops_calibration_and_checks_overlap():
    kept = select_engines(make_frame(), FIT, VALIDATION)
    assert sorted(kept["unit"].unique()) == FIT + VALIDATION
    with pytest.raises(ValueError, match="overlap"):
        select_engines(make_frame(), [1, 2], [2, 4])
    with pytest.raises(ValueError, match="missing"):
        select_engines(make_frame(), [1, 99], [4])


def test_changing_validation_or_calibration_engines_never_changes_the_fit():
    frame = make_frame()
    changed = frame.copy()
    other = changed["unit"].isin(VALIDATION + CALIBRATION)
    changed.loc[other, ["a", "b"]] = changed.loc[other, ["a", "b"]] * 1000 + 7
    _, x1, y1, _, (_, c1, l1) = pipeline(frame, 30)
    _, x2, y2, _, (_, c2, l2) = pipeline(changed, 30)
    pd.testing.assert_frame_equal(x1, x2)
    assert y1.tolist() == y2.tolist() and c1 == c2 and l1 == l2


def test_the_prediction_at_a_cut_ignores_later_cycles():
    frame = make_frame()
    changed = frame.copy()
    later = (changed["unit"] == 4) & (changed["cycle"] > 20)
    changed.loc[later, ["a", "b"]] = 12345.0
    _, _, _, p1, (r1, _, _) = pipeline(frame, 30)
    _, _, _, p2, (r2, _, _) = pipeline(changed, 30)
    first = (p1.units == 4) & (p1.cycles <= 20)  # cuts 10 and 20
    assert r1["linear_regression"].predictions[first].tolist() == (
        r2["linear_regression"].predictions[first].tolist()
    )
    assert not np.array_equal(
        r1["linear_regression"].predictions, r2["linear_regression"].predictions
    )


# --- validation points ---


def test_validation_points_true_rul_and_order():
    _, _, _, points, _ = pipeline(make_frame(), 30)
    assert points.units.tolist() == [4, 4, 4, 5, 5, 5]
    assert points.cycles.tolist() == [10, 20, 30, 15, 25, 35]
    assert points.true_rul.tolist() == [35, 25, 15, 40, 30, 20]  # lifetime - cut
    assert len(points) == 6
    assert points.x.columns.tolist() == ["a", "b"]


def test_a_cut_outside_the_engine_is_refused():
    frame = make_frame()
    spec = fit_feature_spec(frame, FIT, columns=["a", "b"])
    std = standardize(frame[frame["unit"].isin(VALIDATION)], spec)
    with pytest.raises(ValueError, match="no cycle"):
        validation_points(std, {4: [999]}, LIVES, spec.columns)
    with pytest.raises(ValueError, match="beyond"):
        validation_points(std, {4: [45]}, {**LIVES, 4: 40}, spec.columns)


# --- evaluation ---


def test_per_engine_errors_by_hand_and_counts():
    _, _, _, points, _ = pipeline(make_frame(), 30)
    pred = points.true_rul + np.array([2.0, -2.0, 4.0, 0.0, 0.0, -10.0])
    result = evaluate_predictions("x", 30, pred, points)
    first, second = result.per_engine
    assert (first.unit, first.lifetime) == (4, 45)
    assert first.mean_error == pytest.approx(4 / 3)  # (2 - 2 + 4) / 3
    assert first.rmse == pytest.approx(math.sqrt((4 + 4 + 16) / 3))
    assert second.mean_error == pytest.approx(-10 / 3)
    assert second.rmse == pytest.approx(math.sqrt(100 / 3))
    assert result.engine_mean_rmse == pytest.approx((first.rmse + second.rmse) / 2)
    assert result.scores.rmse == pytest.approx(math.sqrt((4 + 4 + 16 + 100) / 6))


def test_out_of_range_predictions_are_counted_not_clipped():
    _, _, _, points, _ = pipeline(make_frame(), 30)
    pred = np.array([-5.0, 0.0, 30.0, 31.0, 100.0, 12.0])
    capped = evaluate_predictions("x", 30, pred, points)
    assert (capped.n_below_zero, capped.n_above_cap) == (1, 2)
    assert capped.predictions.tolist() == pred.tolist()  # untouched
    assert evaluate_predictions("x", None, pred, points).n_above_cap == 0


def test_run_cap_returns_both_baselines():
    _, _, _, points, (results, constant, linear) = pipeline(make_frame(), 30)
    assert set(results) == {"constant", "linear_regression"}
    assert set(results["constant"].predictions) == {constant.value}
    assert results["constant"].cap == results["linear_regression"].cap == 30
    assert linear.cap == 30


# --- choosing the cap ---


def fake(rmse: float, nasa: float = 1.0, engine: float | None = None, cap=None) -> BaselineResult:
    scores = RulScores(rmse, NasaScore(nasa, nasa))
    return BaselineResult(
        "x", cap, np.zeros(1), scores, rmse if engine is None else engine, (), 0, 0
    )


def test_the_lowest_rmse_wins_and_nasa_is_ignored():
    results = {100: fake(10.0, nasa=1e9), 110: fake(9.0, nasa=1e9), 120: fake(11.0, nasa=0.0)}
    assert choose_cap(results) == 110  # 120 has the best NASA and does not win


def test_a_tie_goes_to_the_smaller_cap_and_none_comes_last():
    assert choose_cap({110: fake(9.0), 100: fake(9.0 * (1 + 1e-12))}) == 100
    assert choose_cap({None: fake(9.0), 150: fake(9.0)}) == 150
    assert choose_cap({None: fake(8.0), 150: fake(9.0)}) is None
    assert choose_cap({100: fake(9.0), 110: fake(9.0 * (1 + 1e-6))}) == 100  # not a tie: 100 wins


def test_the_mean_over_engines_metric_can_pick_another_cap():
    results = {100: fake(9.0, engine=12.0), 110: fake(10.0, engine=8.0)}
    assert choose_cap(results) == 100
    assert choose_cap(results, "engine_mean_rmse") == 110
    with pytest.raises(ValueError, match="Unknown metric"):
        choose_cap(results, "nasa")


def test_only_the_lowest_number_in_the_grid_is_an_edge():
    assert at_lower_edge(80)
    assert not at_lower_edge(90) and not at_lower_edge(160) and not at_lower_edge(None)
    assert at_lower_edge(50, [50, 60, None]) and not at_lower_edge(80, [50, 60, None])


def test_grid_is_80_to_160_in_tens_then_no_cap():
    assert CAP_GRID == (80, 90, 100, 110, 120, 130, 140, 150, 160, None)
    assert [cap_label(c) for c in (80, None)] == ["80", "none"]
