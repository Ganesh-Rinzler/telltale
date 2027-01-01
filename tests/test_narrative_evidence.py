"""The evidence object: documented keys, one rounding, no dataset rows."""

import copy
import json
import math
from dataclasses import replace

import pytest

from telltale.narrative import evidence as ev
from telltale.narrative.evidence import (
    ANOMALY_SHAPE,
    DP_CYCLES,
    DP_RANGE_WIDTHS,
    DP_SCORE,
    RUL_SHAPE,
    TOP_N,
    check_evidence,
    round_half_up,
    show,
)

# --- rounding, in one place ---


@pytest.mark.parametrize(
    ("value", "decimals", "expected"),
    [
        (113.96, 1, 114.0),
        (0.0005, 3, 0.001),  # half goes away from zero, on the shortest decimal form
        (1.005, 2, 1.01),  # the binary neighbour of 1.005 is below it; the written value counts
        (2.5, 0, 3.0),
        (-2.5, 0, -3.0),
        (-0.04, 1, 0.0),  # never "-0.0"
        (0.1 + 0.2, 1, 0.3),
        (7, 1, 7.0),
    ],
)
def test_round_half_up(value, decimals, expected):
    assert round_half_up(value, decimals) == expected


def test_negative_zero_is_plain_zero():
    assert math.copysign(1.0, round_half_up(-0.0001, 2)) == 1.0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_rounding_refuses_non_finite(bad):
    with pytest.raises(ValueError, match="non-finite"):
        round_half_up(bad, 1)


def test_rounding_twice_changes_nothing():
    for value in (113.96, -7.249, 0.0005, 99.95):
        once = round_half_up(value, 1)
        assert round_half_up(once, 1) == once


def test_show_keeps_the_decimals():
    assert show(114.0, 1) == "114.0"
    assert show(0.5, 3) == "0.500"


# --- RUL evidence ---


def numbers_of(node):
    """Every float in an evidence object, with the key it sits under."""
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, float):
                yield key, value
            else:
                yield from numbers_of(value)
    elif isinstance(node, list):
        for item in node:
            yield from numbers_of(item)


def test_rul_evidence_has_exactly_the_documented_keys(narrative_world):
    e = narrative_world.rul_evidence
    assert set(e) == set(RUL_SHAPE)
    assert set(e["interval"]) == set(RUL_SHAPE["interval"])
    assert len(e["top_features"]) == len(e["top_sensors"]) == TOP_N
    for f in e["top_features"]:
        assert set(f) == set(RUL_SHAPE["top_features"][0])
    check_evidence(e)


def test_rul_numbers_are_rounded_once_to_the_documented_decimals(narrative_world):
    e, w = narrative_world.rul_evidence, narrative_world
    result, explanation = w.rul_result, w.rul_explanation
    assert e["point_cycles"] == round_half_up(result.point, DP_CYCLES)
    assert e["interval"]["lower"] == round_half_up(result.lower, DP_CYCLES)
    assert e["interval"]["upper"] == round_half_up(result.upper, DP_CYCLES)
    assert e["interval"]["width"] == round_half_up(result.upper - result.lower, DP_CYCLES)
    assert e["interval"]["level_percent"] == round(result.level * 100)
    assert e["base_cycles"] == round_half_up(explanation.base_value, DP_CYCLES)
    assert e["cycles_observed"] == result.cycles_observed
    assert e["other_contribution_cycles"] == round_half_up(
        explanation.other_contribution, DP_CYCLES
    )
    for _, value in numbers_of(e):
        assert round_half_up(value, DP_CYCLES) == value


def test_rul_features_follow_the_explanation_in_order_with_the_right_effect(narrative_world):
    e, explanation = narrative_world.rul_evidence, narrative_world.rul_explanation
    for listed, original in zip(e["top_features"], explanation.features, strict=False):
        assert listed["sensor"] == original.sensor
        assert listed["statistic"] == original.statistic
        assert listed["phrase"] == ev.RUL_PHRASES[original.statistic]
        assert listed["effect"] == ("raises" if original.contribution > 0 else "lowers")
        assert listed["contribution_cycles"] == round_half_up(original.contribution, DP_CYCLES)
    sizes = [abs(f["contribution_cycles"]) for f in e["top_features"]]
    assert sizes == sorted(sizes, reverse=True)
    sensors = [s["sensor"] for s in e["top_sensors"]]
    assert sensors == [name for name, _ in narrative_world.rul_explanation.sensors[:TOP_N]]


def test_short_history_flag_follows_the_service_threshold(narrative_world, world):
    from telltale.data.cmapss import FEATURE_COLUMNS
    from telltale.serving.rul import SHORT_HISTORY_CYCLES

    assert narrative_world.rul_evidence["short_history"] is True  # 50 cycles
    engine = world.frame[(world.frame["unit"] == 3) & (world.frame["cycle"] <= 80)]
    history = engine[["cycle", *FEATURE_COLUMNS]].reset_index(drop=True)
    assert len(history) > SHORT_HISTORY_CYCLES
    rul = narrative_world.rul_explain.rul
    e = ev.rul_evidence(rul.predict(history), narrative_world.rul_explain.explain(history, TOP_N))
    assert e["short_history"] is False


def test_evidence_survives_json_unchanged(narrative_world):
    for e in (narrative_world.rul_evidence, narrative_world.anomaly_evidence):
        assert json.loads(json.dumps(e)) == e


def test_evidence_holds_no_row_time_or_id(narrative_world):
    forbidden = {"cycles", "cycle", "rows", "row", "row_index", "datetime", "time", "unit", "id"}

    def keys(node):
        if isinstance(node, dict):
            for key, value in node.items():
                yield key
                yield from keys(value)
        elif isinstance(node, list):
            for item in node:
                yield from keys(item)

    for e in (narrative_world.rul_evidence, narrative_world.anomaly_evidence):
        names = set(keys(e))
        assert not names & forbidden
        assert not any(name.startswith("setting_") for name in names)
        # a list in the evidence is a list of short records, never of raw values
        for value in e.values():
            if isinstance(value, list):
                assert len(value) <= TOP_N
                assert all(isinstance(item, dict) for item in value)


def test_the_explanation_must_be_for_the_same_point(narrative_world):
    other = replace(narrative_world.rul_explanation, point=narrative_world.rul_result.point + 1)
    with pytest.raises(ValueError, match="different points"):
        ev.rul_evidence(narrative_world.rul_result, other)


def test_too_short_an_explanation_is_refused(narrative_world):
    cut = replace(
        narrative_world.rul_explanation, features=narrative_world.rul_explanation.features[:2]
    )
    with pytest.raises(ValueError, match="at least"):
        ev.rul_evidence(narrative_world.rul_result, cut)


def test_a_zero_contribution_has_no_direction(narrative_world):
    explanation = narrative_world.rul_explanation
    zeroed = [replace(explanation.features[0], contribution=0.0), *explanation.features[1:]]
    with pytest.raises(ValueError, match="exactly zero"):
        ev.rul_evidence(narrative_world.rul_result, replace(explanation, features=zeroed))


# --- anomaly evidence ---


def test_anomaly_evidence_has_exactly_the_documented_keys(narrative_world):
    e = narrative_world.anomaly_evidence
    assert set(e) == set(ANOMALY_SHAPE)
    assert set(e["deviation"]) == set(ANOMALY_SHAPE["deviation"])
    assert len(e["top_features"]) == TOP_N
    check_evidence(e)


def test_anomaly_evidence_has_no_importance_anywhere_and_refuses_a_dict_that_has_one(
    narrative_world,
):
    e = narrative_world.anomaly_evidence
    assert "top_sensors" not in e and "top_sensors" not in ANOMALY_SHAPE
    assert "importance" not in json.dumps(e)
    with_importance = copy.deepcopy(e)
    with_importance["top_sensors"] = [{"sensor": "pressure", "importance": 0.03}]
    with pytest.raises(ValueError, match="keys"):
        check_evidence(with_importance)


def test_the_current_sensor_is_named_motor_current_in_the_narrative_layer_only(narrative_world):
    assert "motor_current" in ev.SKAB_SENSORS and "current" not in ev.SKAB_SENSORS
    assert ev.narrative_sensor("current") == "motor_current"
    assert ev.narrative_sensor("pressure") == "pressure"
    assert ev.narrative_sensor("sensor_4") == "sensor_4"
    row = replace(
        narrative_world.anomaly_rows[0],
        outside=[("current", 1.5)],
        features=[replace(f, sensor="current") for f in narrative_world.anomaly_rows[0].features],
    )
    e = ev.anomaly_evidence(row, narrative_world.threshold, 8, narrative_world.base_score)
    assert e["deviation"]["outside"] == [{"sensor": "motor_current", "range_widths": 1.5}]
    assert {f["sensor"] for f in e["top_features"]} == {"motor_current"}
    assert "current" not in {*(f["sensor"] for f in e["top_features"])}
    with pytest.raises(ValueError, match="sensor"):  # the raw column name is not evidence
        bad = copy.deepcopy(e)
        bad["top_features"][0]["sensor"] = "current"
        check_evidence(bad)


def test_anomaly_numbers_use_their_decimals(narrative_world):
    e = narrative_world.anomaly_evidence
    row = narrative_world.anomaly_rows[0]
    assert e["score"] == round_half_up(row.score, DP_SCORE)
    assert e["threshold"] == round_half_up(narrative_world.threshold, DP_SCORE)
    for f in e["top_features"]:
        assert round_half_up(f["contribution_score"], DP_SCORE) == f["contribution_score"]
    for o in e["deviation"]["outside"]:
        assert round_half_up(o["range_widths"], DP_RANGE_WIDTHS) == o["range_widths"]
    assert e["alarm"] == row.alarm
    assert e["base_score"] == round_half_up(narrative_world.base_score, DP_SCORE)
    assert e["other_contribution_score"] == round_half_up(row.other_contribution, DP_SCORE)
    assert e["deviation"]["n_inside"] == row.n_inside
    assert e["deviation"]["n_sensors"] == 8


def test_the_margin_is_the_difference_of_the_two_numbers_shown(narrative_world):
    for row in narrative_world.anomaly_rows:
        e = ev.anomaly_evidence(row, narrative_world.threshold, 8, narrative_world.base_score)
        assert e["margin_over_threshold"] == round_half_up(e["score"] - e["threshold"], DP_SCORE)
        assert (e["margin_over_threshold"] >= 0) == (e["score"] >= e["threshold"])


def test_anomaly_features_have_known_groups_and_matching_effects(narrative_world):
    e = narrative_world.anomaly_evidence
    for f in e["top_features"]:
        assert f["group"] in ev.ANOMALY_PHRASES
        assert f["phrase"] == ev.ANOMALY_PHRASES[f["group"]]
        assert f["effect"] == ("raises" if f["contribution_score"] > 0 else "lowers")
    assert all(f["sensor"] in ev.SKAB_SENSORS for f in e["top_features"])


def test_a_deviation_that_rounds_to_zero_is_left_out(narrative_world):
    row = replace(
        narrative_world.anomaly_rows[0], outside=[("pressure", 0.001), ("current", -1.234)]
    )
    e = ev.anomaly_evidence(row, narrative_world.threshold, 8, narrative_world.base_score)
    assert e["deviation"]["outside"] == [{"sensor": "motor_current", "range_widths": -1.23}]


def test_deviations_are_at_most_three_in_the_given_order(narrative_world):
    outside = [(s, 5.0 - i) for i, s in enumerate(ev.SKAB_SENSORS[:5])]
    row = replace(narrative_world.anomaly_rows[0], outside=outside)
    w = narrative_world
    listed = ev.anomaly_evidence(row, w.threshold, 8, w.base_score)["deviation"]["outside"]
    assert [o["sensor"] for o in listed] == list(ev.SKAB_SENSORS[:3])


# --- the shape check ---


def test_check_evidence_accepts_deep_copies(narrative_world):
    for e in (narrative_world.rul_evidence, narrative_world.anomaly_evidence):
        check_evidence(copy.deepcopy(e))


@pytest.mark.parametrize("which", ["rul_evidence", "anomaly_evidence"])
def test_check_evidence_refuses_an_extra_or_missing_key(narrative_world, which):
    base = getattr(narrative_world, which)
    extra = copy.deepcopy(base) | {"cycles": [1.0, 2.0, 3.0]}
    with pytest.raises(ValueError, match="keys"):
        check_evidence(extra)
    missing = copy.deepcopy(base)
    del missing["caveats"]
    with pytest.raises(ValueError, match="keys"):
        check_evidence(missing)
    nested = copy.deepcopy(base)
    nested["top_features"][0]["row_index"] = 5
    with pytest.raises(ValueError, match="keys"):
        check_evidence(nested)


def test_check_evidence_refuses_unknown_sensors_and_bad_values(narrative_world):
    base = narrative_world.rul_evidence

    def changed(path, value):
        e = copy.deepcopy(base)
        target = e
        for step in path[:-1]:
            target = target[step]
        target[path[-1]] = value
        return e

    for path, value in [
        (("top_features", 0, "sensor"), "sensor_40"),
        (("top_features", 0, "sensor"), "/home/user/data.csv"),
        (("point_cycles",), math.nan),
        (("point_cycles",), "114.0"),
        (("point_cycles",), 114),  # an int where a float is documented
        (("cycles_observed",), True),
        (("cycles_observed",), 50.0),
        (("short_history",), 1),
        (("top_features", 0, "effect"), "causes"),
        (("kind",), "other"),
    ]:
        with pytest.raises(ValueError):
            check_evidence(changed(path, value))


def test_check_evidence_refuses_more_than_top_n_entries(narrative_world):
    e = copy.deepcopy(narrative_world.rul_evidence)
    e["top_sensors"] = e["top_sensors"] + [e["top_sensors"][0]]
    with pytest.raises(ValueError, match="at most"):
        check_evidence(e)


def test_check_evidence_refuses_things_that_are_not_evidence():
    for bad in (None, [], "text", {}, {"kind": "rul"}):
        with pytest.raises(ValueError):
            check_evidence(bad)


def test_known_sensors_cover_both_datasets():
    assert len(ev.SKAB_SENSORS) == 8
    assert {"sensor_4", "setting_1", "accelerometer1_rms"} <= ev.KNOWN_SENSORS
    assert set(ev.PLAIN_WORD_SENSORS) <= set(ev.SKAB_SENSORS)
