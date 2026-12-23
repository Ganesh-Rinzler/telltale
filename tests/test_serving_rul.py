"""Tests that the RUL service gives the offline pipeline's numbers from one engine's history."""

import numpy as np
import pytest

from telltale.rul import conformal
from telltale.rul.features import transform
from telltale.serving.rul import SHORT_HISTORY_CYCLES, RulService, load_bundle

COLUMNS = ["cycle"]  # the history needs cycle and every feature column


def history_of(frame, unit, upto):
    engine = frame[frame["unit"] == unit].sort_values("cycle")
    return engine[engine["cycle"] <= upto].drop(columns=["unit", "rul"]).reset_index(drop=True)


def offline(world, frame, unit, cycle):
    """The offline route: window features of all engines at once, read at (unit, cycle)."""
    b = world.bundle
    x = transform(frame, b.spec, world.gbm.k).loc[[(unit, cycle)]]
    point = float(b.point.predict(x)[0])
    low, high, _ = conformal.sort_quantiles(b.low.predict(x), b.high.predict(x))
    lower, upper, _ = conformal.cqr_intervals(low, high, world.intervals.cqr_q)
    return point, float(lower[0]), float(upper[0])


@pytest.fixture(scope="module")
def service(world):
    return RulService(world.bundle, world.gbm, world.intervals)


@pytest.mark.parametrize("cycle", [1, 2, 9, 10, 11, 40, 70])
def test_one_engine_history_equals_the_offline_batch_at_that_cycle(world, service, cycle):
    result = service.predict(history_of(world.frame, 1, cycle))
    expected = offline(world, world.frame, 1, cycle)
    assert (result.point, result.lower, result.upper) == pytest.approx(expected, rel=1e-12)
    assert result.cycles_observed == cycle


def test_an_engine_gives_the_same_answer_whichever_engines_sit_beside_it(world, service):
    result = service.predict(history_of(world.frame, 5, 50))
    alone = offline(world, world.frame[world.frame["unit"] == 5], 5, 50)
    assert (result.point, result.lower, result.upper) == pytest.approx(alone, rel=1e-12)


def test_later_cycles_cannot_change_the_prediction_at_a_cycle(world, service):
    cut = 40
    scrambled = world.frame.copy()
    later = (scrambled["unit"] == 2) & (scrambled["cycle"] > cut)
    scrambled.loc[later, "sensor_2"] += 1000.0
    before = service.predict(history_of(world.frame, 2, cut))
    after = offline(world, scrambled, 2, cut)
    assert (before.point, before.lower, before.upper) == pytest.approx(after, rel=1e-12)


def test_the_interval_is_ordered_non_negative_and_ninety_percent(world, service):
    for cycle in (1, 20, 60, 85):
        r = service.predict(history_of(world.frame, 2, cycle))
        assert 0.0 <= r.lower <= r.upper
        assert r.level == pytest.approx(0.9)
        assert r.method == "cqr"


def test_a_short_history_carries_a_note_and_a_long_one_does_not(world, service):
    short = service.predict(history_of(world.frame, 4, SHORT_HISTORY_CYCLES))
    long = service.predict(history_of(world.frame, 4, SHORT_HISTORY_CYCLES + 1))
    assert short.notes and not long.notes


def test_the_point_is_not_clipped_but_both_bounds_are(world):
    b = world.bundle
    service = RulService(b, world.gbm, world.intervals)
    x = transform(world.frame, b.spec, world.gbm.k)
    batch = service.from_features(x)
    assert (batch.lower >= 0).all() and (batch.upper >= batch.lower).all()
    assert np.array_equal(batch.point, b.point.predict(x))  # whatever the model says, as is


def test_a_service_refuses_an_interval_config_for_another_method(world):
    from dataclasses import replace

    with pytest.raises(ValueError, match="not cqr"):
        RulService(world.bundle, world.gbm, replace(world.intervals, chosen_method="split"))


def test_a_saved_and_loaded_bundle_predicts_identically(world):
    loaded = load_bundle(world.models_dir)
    x = transform(world.frame, world.bundle.spec, world.gbm.k)
    assert np.array_equal(loaded.point.predict(x), world.bundle.point.predict(x))
    assert np.array_equal(loaded.low.predict(x), world.bundle.low.predict(x))
    assert loaded.spec == world.bundle.spec
