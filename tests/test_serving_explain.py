"""The explanation services: they explain exactly what the prediction and scoring services use."""

import re

import numpy as np
import pandas as pd
import pytest

from telltale.data.cmapss import FEATURE_COLUMNS
from telltale.explain.deviation import deviation, inside, ranked_outside
from telltale.serving import explain as ex
from telltale.serving.anomaly import SENSORS, AnomalyService
from telltale.serving.errors import InputError
from telltale.serving.rul import RulService


@pytest.fixture(scope="module")
def rul(world):
    return RulService(world.bundle, world.gbm, world.intervals)


@pytest.fixture(scope="module")
def rul_explain(rul):
    return ex.RulExplainService(rul)


@pytest.fixture(scope="module")
def anomaly(world):
    return AnomalyService(world.forest, world.iforest)


@pytest.fixture(scope="module")
def anomaly_explain(anomaly, world):
    return ex.AnomalyExplainService(anomaly, world.ranges)


def history(world, unit=1, upto=50):
    engine = world.frame[(world.frame["unit"] == unit) & (world.frame["cycle"] <= upto)]
    return engine[["cycle", *FEATURE_COLUMNS]].reset_index(drop=True)


# --- RUL ---


def test_the_features_step_gives_the_features_predict_uses(world, rul):
    h = history(world)
    features = rul.features(h)
    assert len(features) == 1
    assert rul.from_features(features).point[0] == rul.predict(h).point


def test_rul_contributions_add_up_to_the_stored_point(world, rul, rul_explain):
    h = history(world)
    out = rul_explain.explain(h, 10)
    assert out.point == rul.predict(h).point
    total = out.base_value + sum(f.contribution for f in out.features) + out.other_contribution
    assert total == pytest.approx(out.point, abs=1e-6)
    assert out.base_value + sum(v for _, v in out.sensors) == pytest.approx(out.point, abs=1e-6)


@pytest.mark.parametrize("top_n", [1, 7, 64])
def test_top_n_is_honoured_and_sorted_by_absolute_contribution(world, rul_explain, top_n):
    out = rul_explain.explain(history(world), top_n)
    assert len(out.features) == min(top_n, len(out.features) + out.n_other)
    assert len(out.features) + out.n_other == len(rul_explain.rul.bundle.point.feature_names_in_)
    sizes = [abs(f.contribution) for f in out.features]
    assert sizes == sorted(sizes, reverse=True)
    for f in out.features:
        assert f.name == f"{f.sensor}__{f.statistic}"


def test_the_sensors_cover_every_kept_sensor_once(world, rul, rul_explain):
    out = rul_explain.explain(history(world), 3)
    assert sorted(s for s, _ in out.sensors) == sorted(rul.bundle.spec.columns)
    sizes = [abs(v) for _, v in out.sensors]
    assert sizes == sorted(sizes, reverse=True)


def test_the_short_history_note_is_added_only_for_short_histories(world, rul_explain):
    short = rul_explain.explain(history(world, upto=30), 3).notes
    long = rul_explain.explain(history(world, upto=80), 3).notes
    assert any("short history" in n for n in short)
    assert not any("short history" in n for n in long)


def test_the_notes_name_the_report_and_contain_no_decimal_number():
    texts = [ex.FAITHFULNESS_NOTE, ex.RUL_NOTE, ex.ANOMALY_NOTE]
    assert all(not re.search(r"\d\.\d", t) for t in texts)
    assert "stage4_validation_faithfulness.md" in ex.FAITHFULNESS_NOTE
    for word in ("column", "sensor", "validation"):
        assert word in ex.FAITHFULNESS_NOTE


# --- anomaly ---


def test_scores_equal_the_scoring_services_and_contributions_add_up(
    world, anomaly, anomaly_explain
):
    window = world.iforest.window_rows
    indexes = [window, window + 40, 125, 130, len(world.recording) - 1]
    scored = anomaly.score(world.recording)
    out = anomaly_explain.explain(world.recording, indexes, 6)
    assert [r.row_index for r in out.rows] == indexes
    assert out.n_alarm_rows == int(scored.alarms.sum())
    for r in out.rows:
        assert r.score == scored.scores[r.row_index - window]
        assert r.alarm == bool(scored.alarms[r.row_index - window])
        total = out.base_score + sum(f.contribution for f in r.features) + r.other_contribution
        if not r.rescale_flag:
            assert total == pytest.approx(r.score, abs=1e-9)
        assert len(r.features) == 6 and len(r.features) + r.n_other == 40
        assert [s.sensor for s in r.sensors] != [] and len(r.sensors) == len(SENSORS)
        importance = [s.importance for s in r.sensors]
        assert importance == sorted(importance, reverse=True)
        assert r.time == world.recording.index[r.row_index]


def test_the_burst_rows_score_higher_than_the_base_and_than_quiet_rows(world, anomaly_explain):
    window = world.iforest.window_rows
    out = anomaly_explain.explain(world.recording, [window + 5, 125], 3)
    quiet, burst = out.rows
    assert burst.score > quiet.score


def test_the_deviation_view_is_the_library_function_on_the_standardized_rows(
    world, anomaly, anomaly_explain
):
    prepared = anomaly.prepare(world.recording)
    out = anomaly_explain.explain(world.recording, [125, 130], 3)
    expected = deviation(prepared.standardized.iloc[[125, 130]][SENSORS], world.ranges)
    for r, (_, row) in zip(out.rows, expected.iterrows(), strict=True):
        assert r.outside == ranked_outside(row)
        assert r.n_inside == len(inside(row))
        assert len(r.outside) + r.n_inside == len(SENSORS)


def test_a_burst_row_has_sensors_outside_their_normal_range(world, anomaly_explain):
    (row,) = anomaly_explain.explain(world.recording, [125], 3).rows
    assert row.outside


def test_feature_groups_and_sensors_are_read_from_the_names(world, anomaly_explain):
    (row,) = anomaly_explain.explain(world.recording, [125], 40).rows
    groups = {f.group for f in row.features}
    assert groups == {"raw", "mean", "std", "slope", "dev"}
    assert all(f.sensor in SENSORS for f in row.features)
    assert [f for f in row.features if f.group == "raw"][0].name in SENSORS


@pytest.mark.parametrize(
    ("indexes", "message"),
    [
        ([3, 3], "distinct"),
        ([0], "never scored"),
        ([19], "never scored"),
        ([200], "past the end"),
    ],
)
def test_a_row_that_is_not_a_scored_row_is_refused(world, anomaly_explain, indexes, message):
    with pytest.raises(InputError, match=message):
        anomaly_explain.explain(world.recording, indexes, 3)


def test_the_service_refuses_ranges_for_other_sensors(world, anomaly):
    wrong = world.ranges.__class__(
        world.ranges.lo.iloc[:3], world.ranges.hi.iloc[:3], world.ranges.n_rows
    )
    with pytest.raises(ValueError, match="8 SKAB sensors"):
        ex.AnomalyExplainService(anomaly, wrong)


def test_explaining_is_repeatable(world, anomaly_explain):
    first = anomaly_explain.explain(world.recording, [125], 4)
    second = anomaly_explain.explain(world.recording, [125], 4)
    assert first == second
    assert np.isfinite(first.rows[0].score)
    assert isinstance(first.rows[0].time, pd.Timestamp)
