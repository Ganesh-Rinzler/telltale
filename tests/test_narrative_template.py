"""The fallback template: pure, complete, and made only of evidence numbers and names."""

import copy
import re

import pytest

from telltale.narrative import evidence as ev
from telltale.narrative import template as tp
from telltale.narrative.evidence import (
    DP_CYCLES,
    DP_RANGE_WIDTHS,
    DP_SCORE,
    show,
)

MAX_WORDS, MAX_SENTENCES = 160, 8  # the checker's form rule (plan version 5)
IDENTIFIER_DIGITS = re.compile(r"(sensor_\d+|setting_\d+|accelerometer\d_rms)")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
# A local stand-in for the checker's lexicon (TAT-86 tests the real one on the template).
WORDS_THE_CHECKER_REJECTS = (
    "cause", "because", "due to", "result of", "leads to", "responsible", "fault", "failure",
    "should", "must", "recommend", "inspect", "replace", "repair", "maintenance", "soon",
    "definitely", "proves", "confirms", "minutes", "hours", "days", "weeks", "months", "years",
)  # fmt: skip


def evidence_numbers(e):
    """The text of every number the template may show for this evidence."""
    out = set()
    if e["kind"] == "rul":
        i = e["interval"]
        out |= {show(e["point_cycles"], DP_CYCLES), show(i["lower"], DP_CYCLES)}
        out |= {show(i["upper"], DP_CYCLES), str(i["level_percent"]), str(e["cycles_observed"])}
        out |= {show(abs(f["contribution_cycles"]), DP_CYCLES) for f in e["top_features"]}
        out |= {
            show(e["base_cycles"], DP_CYCLES),
            show(abs(e["other_contribution_cycles"]), DP_CYCLES),
        }
    else:
        out |= {show(e["score"], DP_SCORE), show(e["threshold"], DP_SCORE)}
        out |= {show(abs(e["margin_over_threshold"]), DP_SCORE), show(e["base_score"], DP_SCORE)}
        out |= {show(abs(e["other_contribution_score"]), DP_SCORE)}
        out |= {show(abs(f["contribution_score"]), DP_SCORE) for f in e["top_features"]}
        out |= {show(abs(o["range_widths"]), DP_RANGE_WIDTHS) for o in e["deviation"]["outside"]}
        out |= {str(e["deviation"]["n_inside"]), str(e["deviation"]["n_sensors"])}
    return out


def numbers_in(text):
    return set(NUMBER.findall(IDENTIFIER_DIGITS.sub("", text)))


def sentences_of(text):
    return [s for s in re.split(r"(?<=[.])\s+", text.strip()) if s]


@pytest.fixture(params=["rul_evidence", "anomaly_evidence"])
def example(request, narrative_world):
    return getattr(narrative_world, request.param)


def test_the_template_is_a_pure_function(example):
    before = copy.deepcopy(example)
    first, second = tp.template(example), tp.template(copy.deepcopy(example))
    assert first == second
    assert example == before


def test_every_number_in_the_template_is_an_evidence_number(example):
    assert numbers_in(tp.template(example)) <= evidence_numbers(example)


def test_the_template_names_every_listed_sensor(example):
    text = tp.template(example)
    for f in example["top_features"]:
        assert tp.sensor_label(f["sensor"]) in text


def test_the_template_is_short_plain_text_without_forbidden_words(example):
    text = tp.template(example)
    assert len(text.split()) <= MAX_WORDS
    assert len(sentences_of(text)) <= MAX_SENTENCES
    assert not any(mark in text for mark in "*#`{}[]<>|\n")
    for word in WORDS_THE_CHECKER_REJECTS:
        assert word not in text.lower()


def test_each_feature_says_which_way_it_pushes(example):
    text = tp.template(example)
    for f in example["top_features"]:
        assert f"{f['effect']} it by" in text


def test_the_rul_template_states_the_interval_and_what_is_not_explained(narrative_world):
    e = narrative_world.rul_evidence
    text = tp.rul_template(e)
    assert f"{show(e['point_cycles'], DP_CYCLES)} cycles of remaining useful life" in text
    assert f"{e['interval']['level_percent']}% interval from" in text
    assert show(e["interval"]["lower"], DP_CYCLES) in text
    assert show(e["interval"]["upper"], DP_CYCLES) in text
    assert "is not explained" in text


def test_the_short_history_sentence_appears_only_for_short_histories(narrative_world):
    e = copy.deepcopy(narrative_world.rul_evidence)
    e["short_history"] = True
    text = tp.rul_template(e)
    assert f"Only {e['cycles_observed']} cycles have been observed" in text
    assert "on validation data only, intervals for histories this short covered" in text
    assert "has not been verified on held-out engines" in text
    assert "less reliable" not in text
    e["short_history"] = False
    assert "have been observed" not in tp.rul_template(e)


def test_the_anomaly_template_says_above_or_below_the_threshold(narrative_world):
    e = copy.deepcopy(narrative_world.anomaly_evidence)
    e["score"], e["threshold"], e["margin_over_threshold"] = 0.612, 0.5, 0.112
    assert "0.112 above the alarm threshold of 0.500" in tp.anomaly_template(e)
    e["score"], e["margin_over_threshold"] = 0.4, -0.1
    assert "0.100 below the alarm threshold of 0.500" in tp.anomaly_template(e)
    e["score"], e["margin_over_threshold"] = 0.5, 0.0
    text = tp.anomaly_template(e)
    assert "level with the alarm threshold of 0.500" in text
    assert "above" not in text.split("alarm threshold")[0]


def test_the_anomaly_template_lists_the_deviations_or_just_the_counts(narrative_world):
    e = copy.deepcopy(narrative_world.anomaly_evidence)
    e["deviation"] = {
        "outside": [
            {"sensor": "motor_current", "range_widths": 2.5},
            {"sensor": "accelerometer1_rms", "range_widths": -0.4},
        ],
        "n_inside": 6,
        "n_sensors": 8,
    }
    text = tp.anomaly_template(e)
    assert "the motor_current sensor is 2.50 range widths above its range" in text
    assert "the accelerometer1_rms sensor is 0.40 range widths below its range" in text
    assert "6 of 8 sensors are inside theirs" in text
    e["deviation"] = {"outside": [], "n_inside": 8, "n_sensors": 8}
    text = tp.anomaly_template(e)
    assert "8 of 8 sensors are inside their normal training ranges" in text
    assert "range widths" not in text


def test_the_deviation_group_has_its_own_wording(narrative_world):
    e = copy.deepcopy(narrative_world.anomaly_evidence)
    e["top_features"][0].update(
        sensor="pressure", group="dev", phrase="gap from its recent average"
    )
    assert "the gap of the pressure sensor from its recent average" in tp.anomaly_template(e)


def test_every_skab_sensor_is_written_alike_and_cmapss_identifiers_as_they_are():
    for name in ev.SKAB_SENSORS:
        assert tp.sensor_label(name) == f"the {name} sensor"
    assert tp.sensor_label("sensor_4") == "sensor_4"
    assert tp.sensor_label("setting_2") == "setting_2"


def test_no_skab_sensor_is_written_bare_in_any_template(narrative_world):
    e = copy.deepcopy(narrative_world.anomaly_evidence)
    for sensor in ev.SKAB_SENSORS:
        e["top_features"][0]["sensor"] = sensor
        e["top_features"][0]["group"] = "mean"
        e["top_features"][0]["phrase"] = "recent average"
        text = tp.anomaly_template(e)
        assert f"of the {sensor} sensor" in text


def test_the_base_value_is_stated_in_both_templates(narrative_world):
    r, a = narrative_world.rul_evidence, narrative_world.anomaly_evidence
    base = show(r["base_cycles"], DP_CYCLES)
    assert f"Compared with the model's average prediction of {base} cycles" in tp.rul_template(r)
    base = show(a["base_score"], DP_SCORE)
    assert f"Relative to the model's base score of {base}" in tp.anomaly_template(a)


def test_the_remaining_features_are_mentioned_only_when_they_outweigh_the_listed_ones(
    narrative_world,
):
    e = copy.deepcopy(narrative_world.rul_evidence)
    listed = sum(abs(f["contribution_cycles"]) for f in e["top_features"])
    e["other_contribution_cycles"] = round(listed + 0.1, 1)
    assert (
        f"The remaining features together raise the prediction by {listed + 0.1:.1f} cycles."
        in (tp.rul_template(e))
    )
    e["other_contribution_cycles"] = -round(listed + 0.1, 1)
    assert f"together lower the prediction by {listed + 0.1:.1f} cycles." in tp.rul_template(e)
    e["other_contribution_cycles"] = round(listed, 1)  # equal: not more than
    assert "remaining features" not in tp.rul_template(e)
    e["other_contribution_cycles"] = 0.0
    assert "remaining features" not in tp.rul_template(e)

    a = copy.deepcopy(narrative_world.anomaly_evidence)
    listed = sum(abs(f["contribution_score"]) for f in a["top_features"])
    a["other_contribution_score"] = round(listed + 0.01, 3)
    assert f"together raise the score by {listed + 0.01:.3f}." in tp.anomaly_template(a)
    a["other_contribution_score"] = -round(listed + 0.01, 3)
    assert f"together lower the score by {listed + 0.01:.3f}." in tp.anomaly_template(a)
    a["other_contribution_score"] = 0.0
    assert "remaining features" not in tp.anomaly_template(a)


def test_the_longest_template_still_fits_the_form_limits(narrative_world):
    e = copy.deepcopy(narrative_world.rul_evidence)
    e["short_history"] = True
    e["other_contribution_cycles"] = 99.9
    text = tp.rul_template(e)
    assert len(text.split()) <= MAX_WORDS and len(sentences_of(text)) <= MAX_SENTENCES


@pytest.mark.parametrize(
    ("items", "text"),
    [([], ""), (["a"], "a"), (["a", "b"], "a and b"), (["a", "b", "c"], "a, b and c")],
)
def test_join_list(items, text):
    assert tp.join_list(items) == text


def test_the_wrong_kind_is_refused(narrative_world):
    with pytest.raises(ValueError, match="RUL evidence"):
        tp.rul_template(narrative_world.anomaly_evidence)
    with pytest.raises(ValueError, match="anomaly evidence"):
        tp.anomaly_template(narrative_world.rul_evidence)
    with pytest.raises(ValueError):
        tp.template({"kind": "rul"})


def test_changing_a_number_changes_the_text(example):
    base = tp.template(example)
    changed = copy.deepcopy(example)
    if changed["kind"] == "rul":
        changed["point_cycles"] += 1.0
    else:
        changed["score"] += 0.1
        changed["margin_over_threshold"] = round(changed["margin_over_threshold"] + 0.1, 3)
    assert tp.template(changed) != base
