"""RUL SHAP: additivity, the base value, a one-feature model, the sensor view (synthetic)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor

from telltale.explain.rul_shap import RulExplainer, top_features
from telltale.rul.features import feature_names, transform

K = 10


@pytest.fixture(scope="module")
def explained(world):
    x = transform(world.frame, world.bundle.spec, K).iloc[::5]
    explainer = RulExplainer(world.bundle.point)
    return x, explainer, explainer.explain(x)


def test_contributions_add_up_to_the_prediction(world, explained):
    x, explainer, explanation = explained
    total = explanation.base_value + explanation.contributions.sum(axis=1).to_numpy()
    assert np.allclose(total, world.bundle.point.predict(x), rtol=0, atol=1e-6)
    assert np.allclose(explanation.prediction, world.bundle.point.predict(x))
    assert list(explanation.contributions.columns) == list(x.columns)
    assert explanation.contributions.index.equals(x.index)


def test_names_are_the_window_feature_names(world, explained):
    x, _, explanation = explained
    assert list(explanation.contributions.columns) == feature_names(world.bundle.spec)


def test_same_result_twice(explained):
    x, explainer, explanation = explained
    again = explainer.explain(x)
    assert explanation.contributions.equals(again.contributions)


def test_sensor_view_has_the_same_total(world, explained):
    _, _, explanation = explained
    by_sensor = explanation.by_sensor()
    assert list(by_sensor.columns) == list(world.bundle.spec.columns)
    assert np.allclose(by_sensor.sum(axis=1), explanation.contributions.sum(axis=1))
    first = world.bundle.spec.columns[0]
    expected = explanation.contributions[
        [f"{first}__{s}" for s in ("last", "mean", "std", "slope")]
    ]
    assert np.allclose(by_sensor[first], expected.sum(axis=1))


def _one_feature_model():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(400, 6)), columns=[f"c{i}__last" for i in range(6)])
    y = 5.0 * x["c2__last"].to_numpy()
    return x, HistGradientBoostingRegressor(max_iter=100, random_state=0).fit(x, y)


def test_a_one_feature_model_credits_that_feature():
    x, model = _one_feature_model()
    contributions = RulExplainer(model).explain(x).contributions
    # a row with c2 near 0 has a tiny c2 contribution, so judge the share of rows, not every row
    assert (contributions.abs().idxmax(axis=1) == "c2__last").mean() > 0.95
    others = contributions.drop(columns="c2__last").abs().to_numpy().mean()
    assert others < 0.1 * contributions["c2__last"].abs().mean()


def test_base_value_is_the_mean_prediction_over_the_fit_rows():
    x, model = _one_feature_model()
    assert RulExplainer(model).base_value == pytest.approx(model.predict(x).mean(), abs=1e-6)


def test_additivity_failure_raises(monkeypatch):
    x, model = _one_feature_model()
    explainer = RulExplainer(model)
    monkeypatch.setattr(explainer, "base_value", explainer.base_value + 1.0)
    with pytest.raises(ValueError, match="do not add up"):
        explainer.explain(x)


def test_top_features_orders_by_absolute_value_then_name():
    series = pd.Series({"b": -3.0, "a": 3.0, "c": 1.0, "d": -0.5})
    assert top_features(series, 3) == [("a", 3.0), ("b", -3.0), ("c", 1.0)]
    with pytest.raises(ValueError):
        top_features(series, 0)
