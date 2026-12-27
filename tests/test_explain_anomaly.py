"""Isolation Forest SHAP and the rescaling to score units (synthetic world, no real data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.features import window_features
from telltale.anomaly.preprocess import standardize_file
from telltale.explain.anomaly_shap import (
    FLAT_TOLERANCE,
    AnomalyExplainer,
    rescale_factor,
    sensor_of,
)
from telltale.explain.rul_shap import top_features
from telltale.explain.support import (
    average_path_length,
    path_length_from_score,
    score_from_path_length,
)

K = 10
WINDOW_ROWS = 20


@pytest.fixture(scope="module")
def features(world):
    standardized, scored = standardize_file(
        world.recording, WINDOW_ROWS, pd.Series(world.iforest.std_floor)
    )
    return window_features(standardized, scored, K)


@pytest.fixture(scope="module")
def explained(world, features):
    explainer = AnomalyExplainer(world.forest)
    return explainer, explainer.explain(features)


def test_raw_contributions_add_up_to_the_path_length(explained):
    """h_base - sum(path_length view) is the row's mean path length, recovered from the score."""
    explainer, explanation = explained
    h_x = explainer.h_base - explanation.path_length.sum(axis=1).to_numpy()
    assert np.all(h_x > 0)
    assert np.allclose(h_x, path_length_from_score(explanation.score, explainer.psi), atol=1e-9)


def test_score_units_sum_to_the_score_difference(explained):
    _, explanation = explained
    ok = ~explanation.rescale_flag
    total = explanation.base_score + explanation.score_units.sum(axis=1).to_numpy()
    assert np.allclose(total[ok], explanation.score[ok], atol=1e-9)


def test_ranking_and_signs_are_unchanged_by_the_rescaling(explained):
    _, explanation = explained
    ok = ~explanation.rescale_flag
    pl = explanation.path_length.to_numpy()[ok]
    su = explanation.score_units.to_numpy()[ok]
    assert np.array_equal(np.sign(pl), np.sign(su))
    assert np.array_equal(np.argsort(-np.abs(pl), axis=1), np.argsort(-np.abs(su), axis=1))


def test_positive_means_more_anomalous(world, features, explained):
    """Rows with a higher score than the base have a positive total in both views."""
    _, explanation = explained
    above = explanation.score > explanation.base_score
    assert above.any() and (~above).any()
    assert (explanation.score_units.sum(axis=1).to_numpy()[above] > 0).all()
    assert (explanation.score_units.sum(axis=1).to_numpy()[~above] < 0).all()
    assert (explanation.path_length.sum(axis=1).to_numpy()[above] > 0).all()


def test_rescale_factor_is_negative_and_matches_the_secant():
    h_base, psi = 8.0, 256
    h = np.array([5.0, 7.0, 10.0, 12.0])
    r, flag = rescale_factor(h, h_base, psi)
    assert not flag.any() and (r < 0).all()
    s = score_from_path_length
    assert np.allclose(r * (h - h_base), s(h, psi) - s(h_base, psi))


def test_a_row_at_the_base_is_flagged_not_divided():
    h_base, psi = 8.0, 256
    with np.errstate(all="raise"):  # a division by zero would raise here
        r, flag = rescale_factor(np.array([h_base, h_base + FLAT_TOLERANCE / 2, 9.0]), h_base, psi)
    assert flag.tolist() == [True, True, False]
    slope = -np.log(2.0) / average_path_length(psi) * score_from_path_length(h_base, psi)
    assert np.allclose(r[:2], slope) and r[2] != slope


def test_flagged_rows_are_reported(world, features):
    explainer = AnomalyExplainer(world.forest)
    explanation = explainer.explain(features.iloc[:5])
    assert explanation.rescale_flag.dtype == bool and len(explanation.rescale_flag) == 5


def test_wrong_columns_are_refused(world, features):
    with pytest.raises(ValueError, match="columns"):
        AnomalyExplainer(world.forest).explain(features.iloc[:, ::-1])


def test_sensor_views(world, features, explained):
    _, explanation = explained
    sensors = list(world.recording.columns)
    by_sensor = explanation.by_sensor(sensors)
    assert list(by_sensor.columns) == sensors
    assert np.allclose(by_sensor.sum(axis=1), explanation.score_units.sum(axis=1))
    importance = explanation.sensor_importance(sensors)
    assert (importance.to_numpy() >= 0).all()
    assert np.allclose(importance.sum(axis=1), explanation.score_units.abs().sum(axis=1))
    assert sensor_of("accelerometer1_rms", ["accelerometer1_rms"]) == "accelerometer1_rms"
    assert sensor_of("volume_flow_rate_rms_dev_100", ["volume_flow_rate_rms"]) == (
        "volume_flow_rate_rms"
    )
    with pytest.raises(ValueError):
        sensor_of("unknown_mean_10", ["pressure"])


def test_top_features_work_on_a_row(explained):
    _, explanation = explained
    top = top_features(explanation.score_units.iloc[0], 3)
    assert len(top) == 3 and abs(top[0][1]) >= abs(top[1][1]) >= abs(top[2][1])
