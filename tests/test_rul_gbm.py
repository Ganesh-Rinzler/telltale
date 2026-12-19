"""Tests for the gradient-boosting model and its selection helpers, on synthetic engines."""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor

from telltale.eval.rul_metrics import NasaScore, RulScores
from telltale.rul.baseline_config import RulBaselinesConfig
from telltale.rul.baselines import BaselineResult, fit_matrix, validation_points
from telltale.rul.features import DROP_MODAL_SHARE, fit_feature_spec, standardize
from telltale.rul.gbm import (
    FIXED_PARAMS,
    K_LIMIT,
    MAX_ITER,
    GbmSettings,
    baseline_references,
    build_kdata,
    check_against_baselines,
    choose_setting,
    edge_dimensions,
    fit_gbm,
    make_model,
    predict_gbm,
    runner_up_margin,
    simplicity_key,
    top_cut_nasa_share,
)

LIVES = {1: 70, 2: 80, 3: 90, 4: 75, 5: 85, 6: 95}
FIT, VALIDATION, CALIBRATION = [1, 2, 3], [4, 5], [6]
CUTS = {4: [10, 30, 50], 5: [15, 40, 60]}
COLUMNS = ["a", "b"]


def make_frame(lifetimes=LIVES, seed: int = 0) -> pd.DataFrame:
    """Sensor a falls with RUL (plus noise), b is noise."""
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
                    "a": 100.0 - 0.5 * rul + rng.normal(scale=0.5, size=life),
                    "b": rng.normal(size=life),
                    "rul": rul,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def setup(frame: pd.DataFrame, k: int):
    spec = fit_feature_spec(frame, FIT, columns=COLUMNS)
    points = validation_points(
        standardize(frame[frame["unit"].isin(VALIDATION)], spec), CUTS, LIVES, spec.columns
    )
    data = build_kdata(frame, spec, FIT, VALIDATION, CUTS, points, k)
    return spec, points, data


# --- the model ---


def test_every_argument_is_written_down_and_reaches_the_model():
    model = make_model(GbmSettings(cap=130, k=10, learning_rate=0.05, max_leaf_nodes=15))
    params = model.get_params()
    for key, value in FIXED_PARAMS.items():
        assert params[key] == value, key
    assert (params["learning_rate"], params["max_leaf_nodes"]) == (0.05, 15)
    assert params["random_state"] == 2026 and params["early_stopping"] is False
    assert params["max_iter"] == MAX_ITER == 200


def test_no_early_stopping_runs_every_iteration_on_more_than_10000_rows():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(10500, 4)), rng.normal(size=10500)  # pure noise: nothing to learn
    ours = make_model(GbmSettings(cap=130, k=10)).fit(x, y)
    assert ours.n_iter_ == MAX_ITER
    assert len(ours.validation_score_) == 0  # no held-out rows were used
    default = HistGradientBoostingRegressor(max_iter=MAX_ITER, random_state=2026).fit(x, y)
    assert default.n_iter_ < MAX_ITER  # the library default quietly stops early above 10,000 rows
    assert len(default.validation_score_) > 0


def test_a_fit_is_deterministic_with_the_seed():
    _, _, data = setup(make_frame(), 10)
    settings = GbmSettings(cap=40, k=10)
    first = predict_gbm(fit_gbm(data, settings), data.x_val)
    second = predict_gbm(fit_gbm(data, settings), data.x_val)
    np.testing.assert_allclose(first, second, rtol=1e-12, atol=0)


# --- what the fit sees ---


def test_only_fit_engines_are_used():
    frame = make_frame()
    changed = frame.copy()
    other = changed["unit"].isin(VALIDATION + CALIBRATION)
    changed.loc[other, ["a", "b"]] = changed.loc[other, ["a", "b"]] * 1000 + 7
    _, _, d1 = setup(frame, 10)
    _, _, d2 = setup(changed, 10)
    pd.testing.assert_frame_equal(d1.x_fit, d2.x_fit)
    settings = GbmSettings(cap=40, k=10)
    query = d1.x_fit.head(30)
    np.testing.assert_array_equal(
        predict_gbm(fit_gbm(d1, settings), query), predict_gbm(fit_gbm(d2, settings), query)
    )
    assert sorted(d1.x_fit.index.get_level_values("unit").unique()) == FIT
    assert len(d1.x_fit) == sum(LIVES[u] for u in FIT) == len(d1.fit_rul)


def test_the_target_is_capped_before_fitting():
    _, _, data = setup(make_frame(), 10)
    settings = GbmSettings(cap=40, k=10)
    via_pipeline = predict_gbm(fit_gbm(data, settings), data.x_val)
    direct = make_model(settings).fit(data.x_fit, np.minimum(data.fit_rul, 40))
    np.testing.assert_array_equal(via_pipeline, predict_gbm(direct, data.x_val))
    higher = predict_gbm(fit_gbm(data, GbmSettings(cap=60, k=10)), data.x_val)
    assert not np.array_equal(via_pipeline, higher)
    # Boosting can overshoot the cap slightly (each tree adds a correction), so the bound is loose:
    # the predictions stay near the cap, far below what an uncapped fit predicts here.
    uncapped = predict_gbm(make_model(settings).fit(data.x_fit, data.fit_rul), data.x_val)
    assert via_pipeline.max() < 40 * 1.1 < uncapped.max()


def test_k_must_match_the_data():
    _, _, data = setup(make_frame(), 10)
    with pytest.raises(ValueError, match="k=20"):
        fit_gbm(data, GbmSettings(cap=40, k=20))


def test_validation_rows_follow_the_points_and_are_finite_for_any_k():
    for k in (1, 10, 500):  # 500 is longer than every engine
        spec, points, data = setup(make_frame(), k)
        assert len(data.x_val) == len(points) == 6
        assert data.x_val.shape[1] == 4 * len(spec.columns)
        assert np.isfinite(data.x_val.to_numpy()).all() and np.isfinite(data.x_fit.to_numpy()).all()


def test_the_prediction_at_a_cut_ignores_later_cycles():
    frame = make_frame()
    changed = frame.copy()
    later = (changed["unit"] == 4) & (changed["cycle"] > 30)
    changed.loc[later, ["a", "b"]] = 12345.0
    _, points, d1 = setup(frame, 10)
    _, _, d2 = setup(changed, 10)
    model = fit_gbm(d1, GbmSettings(cap=40, k=10))
    p1, p2 = predict_gbm(model, d1.x_val), predict_gbm(model, d2.x_val)
    upto = (points.units == 4) & (points.cycles <= 30)
    np.testing.assert_array_equal(p1[upto], p2[upto])
    assert not np.array_equal(p1[points.units == 4], p2[points.units == 4])  # cut 50 is after 30


def test_a_wrong_cut_order_is_refused():
    frame = make_frame()
    spec = fit_feature_spec(frame, FIT, columns=COLUMNS)
    points = validation_points(
        standardize(frame[frame["unit"].isin(VALIDATION)], spec), CUTS, LIVES, spec.columns
    )
    swapped = {5: CUTS[5], 4: CUTS[4]}
    with pytest.raises(ValueError, match="order"):
        build_kdata(frame, spec, FIT, VALIDATION, swapped, points, 10)


# --- choosing ---


def fake(rmse: float, nasa: float = 1.0, engine: float | None = None) -> BaselineResult:
    scores = RulScores(rmse, NasaScore(nasa, nasa))
    return BaselineResult(
        "x", 130, np.zeros(1), scores, rmse if engine is None else engine, (), 0, 0
    )


def test_the_lowest_rmse_wins_and_nasa_is_ignored():
    a, b, c = GbmSettings(120, 10), GbmSettings(130, 10), GbmSettings(140, 10)
    results = {a: fake(10.0, nasa=1e9), b: fake(9.0, nasa=1e9), c: fake(11.0, nasa=0.0)}
    assert choose_setting(results) == b


def test_exact_ties_go_to_the_simpler_setting_one_level_at_a_time():
    tie = 9.0
    assert choose_setting({GbmSettings(130, 10): fake(tie), GbmSettings(120, 20): fake(tie)}) == (
        GbmSettings(120, 20)
    )  # smaller cap first
    assert choose_setting({GbmSettings(130, 20): fake(tie), GbmSettings(130, 10): fake(tie)}) == (
        GbmSettings(130, 10)
    )  # then smaller k
    assert choose_setting(
        {GbmSettings(130, 10, 0.1, 63): fake(tie), GbmSettings(130, 10, 0.2, 15): fake(tie)}
    ) == GbmSettings(130, 10, 0.2, 15)  # then fewer leaves
    assert choose_setting(
        {GbmSettings(130, 10, 0.2, 31): fake(tie), GbmSettings(130, 10, 0.05, 31): fake(tie)}
    ) == GbmSettings(130, 10, 0.05, 31)  # then lower learning rate
    near = {GbmSettings(120, 10): fake(tie * (1 + 1e-6)), GbmSettings(150, 10): fake(tie)}
    assert choose_setting(near) == GbmSettings(150, 10)  # not an exact tie: the lower RMSE wins


def test_simplicity_key_order():
    assert simplicity_key(GbmSettings(120, 30, 0.2, 63)) < simplicity_key(
        GbmSettings(130, 10, 0.05, 15)
    )


def test_near_ties_are_flagged_but_not_reranked():
    a, b = GbmSettings(120, 10), GbmSettings(130, 10)
    results = {a: fake(10.0), b: fake(10.05)}
    assert choose_setting(results) == a
    margin = runner_up_margin(results, a)
    assert margin.runner_up == b
    assert margin.absolute == pytest.approx(0.05) and margin.relative == pytest.approx(0.005)
    assert margin.near_tie
    far = runner_up_margin({a: fake(10.0), b: fake(11.0)}, a)
    assert not far.near_tie and far.relative == pytest.approx(0.1)
    assert runner_up_margin({a: fake(10.0)}, a) is None


def test_the_mean_over_engines_metric_can_pick_another_setting():
    a, b = GbmSettings(120, 10), GbmSettings(130, 10)
    results = {a: fake(9.0, engine=12.0), b: fake(10.0, engine=8.0)}
    assert choose_setting(results) == a
    assert choose_setting(results, "engine_mean_rmse") == b
    with pytest.raises(ValueError, match="Unknown metric"):
        choose_setting(results, "nasa")


# --- edges ---

CAPS, KS, RATES, LEAVES = (120, 130, 140, 150, 160), (10, 20, 30), (0.05, 0.1, 0.2), (15, 31, 63)


def test_edge_dimensions_name_each_lowest_and_highest_value():
    grids = {"caps": CAPS, "ks": KS}
    assert edge_dimensions(GbmSettings(140, 20), **grids) == []
    assert edge_dimensions(GbmSettings(120, 20), **grids) == ["cap (lowest, 120)"]
    assert edge_dimensions(GbmSettings(160, 30), **grids) == [
        "cap (highest, 160)",
        "k (highest, 30)",
    ]
    assert edge_dimensions(GbmSettings(140, 10), **grids) == ["k (lowest, 10)"]
    step2 = {"learning_rates": RATES, "leaves": LEAVES}
    assert edge_dimensions(GbmSettings(140, 20, 0.1, 31), **step2) == []
    assert edge_dimensions(GbmSettings(140, 20, 0.05, 63), **step2) == [
        "learning_rate (lowest, 0.05)",
        "max_leaf_nodes (highest, 63)",
    ]
    assert edge_dimensions(GbmSettings(140, 20, 0.2, 15), **step2) == [
        "learning_rate (highest, 0.2)",
        "max_leaf_nodes (lowest, 15)",
    ]


def test_only_the_dimensions_a_step_varied_are_checked():
    assert edge_dimensions(GbmSettings(120, 10, 0.05, 15), caps=(120, 130)) == ["cap (lowest, 120)"]
    assert edge_dimensions(GbmSettings(120, 10)) == []


def test_k_at_the_widening_limit_is_not_an_edge():
    assert edge_dimensions(GbmSettings(140, K_LIMIT), ks=(10, 30, 60)) == []
    assert edge_dimensions(GbmSettings(140, 30), ks=(10, 30)) == ["k (highest, 30)"]


# --- diagnostics and checks ---


def test_top_cut_share_by_hand():
    # d = 0, +10, -13, 0: costs 0, e - 1, e - 1, 0, so the most costly cut is half of the total.
    pred = np.array([50.0, 60.0, 37.0, 10.0])
    true = np.array([50.0, 50.0, 50.0, 10.0])
    assert top_cut_nasa_share(pred, true) == pytest.approx(0.5)
    assert top_cut_nasa_share(true, true) == 0.0
    # One point 20 late (cost e^2 - 1) and one 10 late (cost e - 1): the first is most of the total.
    late = np.array([70.0, 60.0])
    expected = (math.e**2 - 1) / ((math.e**2 - 1) + (math.e - 1))
    assert top_cut_nasa_share(late, np.array([50.0, 50.0])) == pytest.approx(expected)


BASELINES = RulBaselinesConfig(
    cap_grid=[80, None],
    chosen_cap={"constant": 80, "linear_regression": None},
    constant_value=50.0,
    kept_columns=["a", "b"],
    drop_modal_share=DROP_MODAL_SHARE,
    objective="x",
    selected_on="validation",
    tie_break="x",
    manifest_sha256="a" * 64,
    cuts_sha256="b" * 64,
    cut_protocol={},
)


def test_consistency_check_names_each_difference():
    spec = fit_feature_spec(make_frame(), FIT, columns=COLUMNS)
    ok = check_against_baselines(spec, BASELINES, "a" * 64, "b" * 64, 50.0)
    assert ok == []
    assert check_against_baselines(spec, BASELINES, "a" * 64, "b" * 64, 50.0 * (1 + 1e-12)) == []
    found = check_against_baselines(
        spec, replace(BASELINES, kept_columns=["a"], drop_modal_share=0.9), "c" * 64, "d" * 64, 51.0
    )
    text = " | ".join(found)
    for word in ("kept columns", "drop_modal_share", "manifest_sha256", "cuts_sha256", "constant"):
        assert word in text, word
    assert len(found) == 5


def test_baseline_references_match_the_baseline_code():
    frame = make_frame()
    spec = fit_feature_spec(frame, FIT, columns=COLUMNS)
    x_fit, fit_rul = fit_matrix(frame, spec, FIT)
    points = validation_points(
        standardize(frame[frame["unit"].isin(VALIDATION)], spec), CUTS, LIVES, spec.columns
    )
    constant, constant_pred, linear, linear_pred = baseline_references(
        x_fit, fit_rul, points, BASELINES
    )
    assert constant.cap == 80 and linear.cap is None
    assert constant_pred.tolist() == [constant.value] * len(points)
    assert math.isclose(constant.value, np.minimum(fit_rul, 80).mean())
    assert len(linear_pred) == len(points)


# --- "no cap" in the grid ---

CAPS_WITH_NONE = (120, 160, 200, None)


def test_no_cap_sorts_last_in_the_tie_break_and_has_a_label():
    tie = 9.0
    assert choose_setting({GbmSettings(None, 10): fake(tie), GbmSettings(200, 10): fake(tie)}) == (
        GbmSettings(200, 10)
    )
    assert choose_setting({GbmSettings(None, 10): fake(8.0), GbmSettings(200, 10): fake(9.0)}) == (
        GbmSettings(None, 10)
    )
    assert simplicity_key(GbmSettings(200, 10)) < simplicity_key(GbmSettings(None, 10))
    assert "cap=none" in GbmSettings(None, 10).label() and "cap=130" in GbmSettings(130, 10).label()


def test_no_cap_is_the_end_of_the_scale_not_an_edge():
    assert edge_dimensions(GbmSettings(None, 20), caps=CAPS_WITH_NONE) == []  # a finding
    assert edge_dimensions(GbmSettings(200, 20), caps=CAPS_WITH_NONE) == []  # None lies beyond
    assert edge_dimensions(GbmSettings(120, 20), caps=CAPS_WITH_NONE) == ["cap (lowest, 120)"]
    assert edge_dimensions(GbmSettings(200, 20), caps=(120, 160, 200)) == ["cap (highest, 200)"]


def test_a_model_fits_with_no_cap_and_equals_a_huge_cap():
    _, _, data = setup(make_frame(), 10)
    none = predict_gbm(fit_gbm(data, GbmSettings(None, 10)), data.x_val)
    huge = predict_gbm(fit_gbm(data, GbmSettings(10_000, 10)), data.x_val)
    np.testing.assert_array_equal(none, huge)
