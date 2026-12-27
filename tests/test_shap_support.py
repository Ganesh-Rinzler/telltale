"""shap accepts the model types we serve, and its values add up (synthetic models, no real data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import shap

from telltale.anomaly.features import window_features
from telltale.anomaly.preprocess import standardize_file
from telltale.explain.support import (
    TOLERANCE,
    average_path_length,
    check_forest,
    check_rul,
    path_length_from_score,
    score_from_path_length,
)
from telltale.rul.features import transform

K = 10
WINDOW_ROWS = 20


@pytest.fixture(scope="module")
def rul_x(world):
    return transform(world.frame, world.bundle.spec, K).iloc[::7]


@pytest.fixture(scope="module")
def forest_x(world):
    standardized, scored = standardize_file(
        world.recording, WINDOW_ROWS, pd.Series(world.iforest.std_floor)
    )
    return window_features(standardized, scored, K)


def test_rul_path_dependent_is_additive(world, rul_x):
    result = check_rul(world.bundle.point, rul_x)
    assert result.error is None
    assert result.max_abs_diff["prediction"] <= TOLERANCE


def test_forest_path_dependent_raw_sum_is_path_length(world, forest_x):
    """The raw sum is in path-length units (longer path = larger), not our score."""
    result = check_forest(world.forest.model, forest_x)
    assert result.error is None
    assert result.matches() == ["path length h"]
    assert result.max_abs_diff["score"] > TOLERANCE
    assert result.max_abs_diff["-score"] > TOLERANCE


@pytest.mark.xfail(
    strict=True,
    reason="shap 0.54.1 interventional TreeSHAP is not additive for HistGradientBoostingRegressor "
    "(2026-12-27, decisions.md). If this starts passing, a shap upgrade fixed it: revisit the "
    "choice of tree_path_dependent.",
)
def test_rul_interventional_is_additive(world, rul_x):
    model = world.bundle.point
    rng = np.random.default_rng(0)
    background = rul_x.to_numpy()[rng.choice(len(rul_x), size=len(rul_x), replace=False)]
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.TreeExplainer(model, data=masker, feature_perturbation="interventional")
    values = explainer.shap_values(rul_x.to_numpy(), check_additivity=False)
    total = float(np.ravel(explainer.expected_value)[0]) + values.sum(axis=1)
    assert np.max(np.abs(total - model.predict(rul_x))) <= TOLERANCE


def test_path_length_and_score_are_inverse():
    h = np.array([3.0, 6.5, 9.0])
    assert np.allclose(path_length_from_score(score_from_path_length(h, 256), 256), h)
    assert average_path_length(1) == 0.0
    assert average_path_length(2) == 1.0


def test_score_matches_sklearn_definition(world, forest_x):
    """h recovered from our score is the forest's mean depth: score = 2^(-h / c(psi))."""
    model = world.forest.model
    score = -model.score_samples(forest_x.to_numpy())
    h = path_length_from_score(score, int(model.max_samples_))
    assert np.all(h > 0)
    assert np.allclose(score_from_path_length(h, int(model.max_samples_)), score)
