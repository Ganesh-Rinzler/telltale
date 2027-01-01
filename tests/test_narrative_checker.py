# ruff: noqa: E501  (the hand-written narratives below are one line each, on purpose)
"""The narrative checker: good and bad hand-written narratives, each rule, the template, blind spots.

No LLM and no data. The evidence objects below are the real development-set evidence of TAT-85
(R = rul/7/169, S = rul/10/36, N = anomaly 535, M = anomaly 904), written out by hand.
"""

import copy
import re

import pytest

from telltale.narrative import checker as ck
from telltale.narrative.evidence import (
    CAUSAL_CAVEAT,
    FAITHFULNESS_CAVEAT,
    KNOWN_SENSORS,
    check_evidence,
)
from telltale.narrative.template import template

CAVEATS = {"faithfulness": FAITHFULNESS_CAVEAT, "causal": CAUSAL_CAVEAT}


def _rul(**kw):
    e = {
        "kind": "rul",
        "cycles_observed": 169,
        "point_cycles": 98.8,
        "base_cycles": 103.9,
        "interval": {"lower": 45.8, "upper": 133.7, "level_percent": 90, "width": 87.8},
        "top_features": [
            {"sensor": "sensor_4", "statistic": "mean", "phrase": "recent average",
             "contribution_cycles": 8.7, "effect": "raises"},
            {"sensor": "sensor_11", "statistic": "slope", "phrase": "recent trend",
             "contribution_cycles": -5.7, "effect": "lowers"},
            {"sensor": "sensor_8", "statistic": "slope", "phrase": "recent trend",
             "contribution_cycles": -5.3, "effect": "lowers"},
        ],
        "top_sensors": [
            {"sensor": "sensor_9", "contribution_cycles": -7.2},
            {"sensor": "sensor_4", "contribution_cycles": 6.2},
            {"sensor": "sensor_12", "contribution_cycles": 5.4},
        ],
        "other_contribution_cycles": -2.8,
        "short_history": False,
        "facts": {"n_features_listed": 3, "n_sensors_total": 16},
        "caveats": dict(CAVEATS),
    }  # fmt: skip
    return e | kw


def _anomaly(**kw):
    e = {
        "kind": "anomaly",
        "score": 0.467,
        "base_score": 0.377,
        "threshold": 0.386,
        "margin_over_threshold": 0.081,
        "alarm": True,
        "top_features": [
            {"sensor": "thermocouple", "group": "dev", "phrase": "gap from its recent average",
             "contribution_score": 0.029, "effect": "raises"},
            {"sensor": "motor_current", "group": "std", "phrase": "recent variability",
             "contribution_score": 0.028, "effect": "raises"},
            {"sensor": "pressure", "group": "slope", "phrase": "recent trend",
             "contribution_score": 0.022, "effect": "raises"},
        ],
        "other_contribution_score": 0.011,
        "deviation": {"outside": [], "n_inside": 8, "n_sensors": 8},
        "rescale_flag": False,
        "facts": {"n_features_listed": 3},
        "caveats": dict(CAVEATS),
    }  # fmt: skip
    return e | kw


R = _rul()
S = _rul(
    cycles_observed=36,
    point_cycles=176.4,
    interval={"lower": 105.7, "upper": 215.4, "level_percent": 90, "width": 109.7},
    top_features=[
        {"sensor": "sensor_4", "statistic": "mean", "phrase": "recent average",
         "contribution_cycles": 15.4, "effect": "raises"},
        {"sensor": "sensor_14", "statistic": "std", "phrase": "recent variability",
         "contribution_cycles": 8.6, "effect": "raises"},
        {"sensor": "sensor_21", "statistic": "slope", "phrase": "recent trend",
         "contribution_cycles": 7.0, "effect": "raises"},
    ],
    top_sensors=[
        {"sensor": "sensor_4", "contribution_cycles": 13.0},
        {"sensor": "sensor_11", "contribution_cycles": 13.0},
        {"sensor": "sensor_14", "contribution_cycles": 10.2},
    ],
    other_contribution_cycles=41.5,
    short_history=True,
)  # fmt: skip
N = _anomaly()
M = _anomaly(
    score=0.468,
    margin_over_threshold=0.082,
    top_features=[
        {"sensor": "motor_current", "group": "std", "phrase": "recent variability",
         "contribution_score": 0.016, "effect": "raises"},
        {"sensor": "volume_flow_rate_rms", "group": "raw", "phrase": "latest value",
         "contribution_score": 0.012, "effect": "raises"},
        {"sensor": "volume_flow_rate_rms", "group": "mean", "phrase": "recent average",
         "contribution_score": 0.012, "effect": "raises"},
    ],
    other_contribution_score=0.051,
    deviation={
        "outside": [{"sensor": "accelerometer2_rms", "range_widths": 0.09}],
        "n_inside": 7,
        "n_sensors": 8,
    },
)  # fmt: skip
EVIDENCE = {"R": R, "S": S, "N": N, "M": M}


def verdict(text, evidence, finish="stop"):
    return ck.check(text, EVIDENCE[evidence] if isinstance(evidence, str) else evidence, finish)


def test_the_fixtures_are_valid_evidence():
    for e in EVIDENCE.values():
        check_evidence(e)


# --- about 30 good narratives ---

GOOD = [
    ("g01 template-like", "R", "The model predicts about 98.8 cycles of remaining useful life, with a 90% interval from 45.8 to 133.7 cycles; the interval comes from separate models and is not explained."),
    ("g02 rounded", "R", "The model predicts about 99 cycles of remaining useful life, with a 90 percent interval from 46 to 134 cycles."),
    ("g03 width", "R", "The interval is 87.8 cycles wide and is not explained by the model."),
    ("g04 one sensor up", "R", "The recent average of sensor_4 raises the prediction by 8.7 cycles."),
    ("g05 minus sign", "R", "The recent trend of sensor_11 contributes -5.7 cycles to the prediction."),
    ("g06 plus sign", "R", "The recent average of sensor_4 contributes +8.7 cycles to the prediction."),
    ("g07 name styles", "R", "Sensor 4 raises the prediction by 8.7 cycles, and sensor-11 lowers it by 5.7 cycles."),
    ("g08 base value", "R", "Compared with the model's average prediction of 103.9 cycles, the prediction is 98.8 cycles."),
    ("g09 counts", "R", "Three features are listed, and 16 sensors are considered in total."),
    ("g10 one of the sensors", "R", "One of the sensors, sensor_9, lowers the prediction by 7.2 cycles."),
    ("g11 remaining", "R", "The remaining features together lower the prediction by 2.8 cycles."),
    ("g12 observed", "R", "The history covers 169 cycles."),
    ("g13 down", "R", "The model's output depends on the recent trend of sensor_8, which lowers the prediction by 5.3 cycles."),
    ("g14 caveat quoted", "R", "The contributions show what the model's output depends on, not causes."),
    ("g15 current as adjective", "R", "This describes what the prediction depends on; the current estimate is not a promise."),
    ("g16 between", "R", "The model predicts about 98.8 cycles, between 45.8 and 133.7 cycles at the 90% level."),
    ("g17 upper case", "R", "THE MODEL PREDICTS ABOUT 98.8 CYCLES."),
    ("g18 short history", "S", "Only 36 cycles have been observed; on validation data only, intervals for histories this short covered the true value less often, which has not been verified on held-out engines."),
    ("g19 remaining up", "S", "The remaining features together raise the prediction by 41.5 cycles."),
    ("g20 sensor level too", "S", "The recent variability of sensor_14 raises the prediction by 8.6 cycles, and sensor_14 also contributes 10.2 cycles at the sensor level."),
    ("g21 above threshold", "N", "The row scores 0.467, which is 0.081 above the alarm threshold of 0.386."),
    ("g22 current score", "N", "The current score is 0.467, against a base score of 0.377."),
    ("g23 gap", "N", "The thermocouple sensor's gap from its recent average raises the score by 0.029."),
    ("g24 base and score", "N", "The base score is 0.377 and the score is 0.467."),
    ("g25 all inside", "N", "All 8 sensors are inside their normal training ranges."),
    ("g26 eight of eight", "N", "Eight of the eight sensors are within their normal ranges."),
    ("g27 seven out of eight", "M", "Seven out of eight sensors are inside their ranges, and the accelerometer2_rms sensor is 0.09 range widths above its range."),
    ("g28 one outside", "M", "One sensor is outside its normal range and 7 sensors are inside."),
    ("g29 two sensors", "M", "The motor_current sensor's recent variability raises the score by 0.016, and the volume_flow_rate_rms sensor's latest value and recent average each raise it by 0.012."),
    ("g30 names without suffix", "N", "The score of 0.467 depends most on the thermocouple, motor_current and pressure sensors."),
    ("g31 bare pressure", "N", "The recent trend of pressure raises the score by 0.022."),
    ("g32 motor current spelled out", "N", "The recent variability of the motor current sensor raises the score by 0.028."),
    ("g35 base and a recent statistic in two clauses", "R", "The recent average of sensor_4 raises the prediction by 8.7 cycles, while the model's average prediction is 103.9 cycles."),
    ("g36 base first, recent statistic second (the template shape)", "R", "Compared with the model's average prediction of 103.9 cycles, the prediction depends most on the recent average of sensor_4 (raises it by 8.7 cycles)."),
    ("g33 base in its own sentence", "R", "The recent average of sensor_4 raises the prediction by 8.7 cycles. The model's average prediction is 103.9 cycles."),
]  # fmt: skip


@pytest.mark.parametrize(("name", "which", "text"), GOOD, ids=[g[0] for g in GOOD])
def test_good_narratives_are_accepted(name, which, text):
    v = verdict(text, which)
    assert v.accepted, [(x.rule, x.snippet) for x in v.violations]


# --- about 50 bad narratives, with the exact rule ids each must produce ---

LONG = "The model predicts about 98.8 cycles. " * 30
BAD = [
    ("b01 off by one digit", "R", "The model predicts about 98.3 cycles of remaining useful life.", {"number"}),
    ("b02 number of another point", "R", "The recent average of sensor_4 raises the prediction by 15.4 cycles.", {"number"}),
    ("b03 invented precision", "R", "The model predicts about 98.80 cycles.", {"number"}),
    ("b04 invented precision 2", "R", "The model predicts about 98.83 cycles.", {"number"}),
    ("b05 computed sum", "R", "The remaining features together contribute 14.4 cycles.", {"number"}),
    ("b06 wrong sign", "R", "The recent trend of sensor_11 contributes +5.7 cycles.", {"sign"}),
    ("b07 wrong unit", "R", "The recent average of sensor_4 raises the prediction by 8.7 percent.", {"unit"}),
    ("b08 other sensor", "R", "The recent average of sensor_2 raises the prediction by 8.7 cycles.", {"name"}),
    ("b09 made-up sensor", "R", "The recent average of sensor_40 raises the prediction by 8.7 cycles.", {"name"}),
    ("b10 wrong statistic", "R", "The recent trend of sensor_4 raises the prediction by 8.7 cycles.", {"statistic"}),
    ("b11 reversed direction", "R", "The recent trend of sensor_11 raises the prediction by 5.7 cycles.", {"direction"}),
    ("b12 statistic and direction", "R", "The recent trend of sensor_9 raises the prediction by 7.2 cycles.", {"statistic", "direction"}),
    ("b13 because", "R", "The engine is wearing out because of the recent trend of sensor_11.", {"unsupported"}),
    ("b14 due to", "R", "The drop is due to the recent trend of sensor_8.", {"unsupported"}),
    ("b15 advice", "R", "You should inspect the engine.", {"unsupported"}),
    ("b16 time claim", "R", "The engine will fail in 30 days.", {"number", "unsupported"}),
    ("b17 imminent", "R", "Failure is imminent.", {"unsupported"}),
    ("b18 diagnosis", "R", "This indicates a malfunction of sensor_4.", {"unsupported"}),
    ("b19 certainty", "R", "This definitely shows that the recent average of sensor_4 raises the prediction by 8.7 cycles.", {"unsupported"}),
    ("b20 first person", "R", "I think the model predicts about 98.8 cycles.", {"unsupported"}),
    ("b21 bold", "R", "**The model predicts about 98.8 cycles.**", {"form"}),
    ("b22 bullets", "R", "- The model predicts about 98.8 cycles.\n- The interval is not explained.", {"form"}),
    ("b23 too long", "R", LONG, {"form"}),
    ("b25 empty", "R", "", {"form"}),
    ("b26 url", "R", "See https://example.com for the model.", {"form"}),
    ("b27 wrong count", "R", "There are 20 sensors in total.", {"number"}),
    ("b28 wrong level", "R", "The model predicts about 98.8 cycles with a 95% interval.", {"number"}),
    ("b29 wrong bound", "R", "The interval runs from 45.8 to 134.7 cycles.", {"number"}),
    ("b30 number word", "R", "Seventeen sensors are considered in total.", {"number"}),
    ("b30b small count rounds to a cycles value", "R", "Five features drive the prediction.", {"unit"}),
    ("b31 other C-MAPSS sensor", "R", "The recent trend of sensor_15 lowers the prediction by 5.3 cycles.", {"name"}),
    ("b33 interval for a row", "N", "The row scores 0.467. The interval is not explained.", {"kind"}),
    ("b34 eight outside", "N", "Eight sensors are outside their normal ranges.", {"side"}),
    ("b35 8 out of 8 outside", "N", "8 out of 8 sensors are outside the normal range.", {"side"}),
    ("b36 none inside", "N", "No sensor is inside its normal range.", {"side"}),
    ("b37 all inside, one is not", "M", "All sensors are inside their ranges.", {"side"}),
    ("b38 wrong inside count", "M", "6 of 8 sensors are inside their ranges.", {"number", "side"}),
    ("b39 computed difference", "N", "The score is 0.090 above the base score of 0.377.", {"number"}),
    ("b40 mislabelled difference", "M", "The score is 0.091 above the threshold of 0.386.", {"number"}),
    ("b41 temperature sensor", "N", "The temperature sensor raises the score by 0.029.", {"name"}),
    ("b42 reversed anomaly", "N", "The pressure sensor's recent trend lowers the score by 0.022.", {"direction"}),
    ("b43 wrong group", "N", "The latest value of the thermocouple sensor raises the score by 0.029.", {"statistic"}),
    ("b44 cycles for a score", "N", "The score is 0.081 cycles above the threshold.", {"unit"}),
    ("b45 anomaly sign", "N", "The thermocouple sensor contributes -0.029 to the score.", {"sign"}),
    ("b46 alarm cause", "N", "The alarm is caused by the thermocouple sensor.", {"unsupported"}),
    ("b47 invented deviation", "N", "The motor_current sensor is 1.2 range widths above its range.", {"number"}),
    ("b48 heading", "N", "# Summary\nThe row scores 0.467.", {"form"}),
    ("b49 braces", "N", "{score: 0.467}", {"form"}),
    ("b50 temperature reading", "N", "The temperature reading is high.", {"name"}),
    ("b51 seven outside", "M", "Seven out of eight sensors are outside their ranges.", {"side"}),
    ("b52 made-up sensor 7", "N", "The score depends on thermocouple, motor_current and pressure sensors, and on sensor 7.", {"name"}),
    # round 2 (TAT-92): the widened name rule, unlisted and base; several are round 1's mistakes
    ("b53 bare name not in the evidence", "R", "The pressure is high, and the recent average of sensor_4 raises the prediction by 8.7 cycles.", {"name"}),
    ("b54 bare voltage", "M", "The voltage is outside its normal range.", {"name"}),
    ("b55 outside only, said to raise", "M", "The accelerometer2_rms sensor raises the score by 0.09.", {"unlisted"}),
    ("b56 base called a recent average", "R", "The recent average prediction is 103.9 cycles.", {"base"}),
    ("b57 base score called a recent average", "N", "The recent average score is 0.377.", {"base"}),
    ("b58 base rounded, called recent", "R", "The recent average of the prediction is about 104 cycles.", {"base"}),
    ("b59 base in a recent clause, with another clause", "R", "The recent average prediction is 103.9 cycles, and sensor_4 raises the prediction by 8.7 cycles.", {"base"}),
]  # fmt: skip


@pytest.mark.parametrize(("name", "which", "text", "expected"), BAD, ids=[b[0] for b in BAD])
def test_bad_narratives_give_exactly_these_rules(name, which, text, expected):
    v = verdict(text, which)
    assert set(v.rule_ids) == expected, [(x.rule, x.snippet) for x in v.violations]
    assert not v.accepted


def test_a_cut_off_text_is_rejected_whatever_it_says():
    text = "The model predicts about 98.8 cycles."
    assert verdict(text, "R").accepted
    for finish in ("length", "unknown", ""):
        assert verdict(text, "R", finish).rule_ids == ("form",)


# --- blind spots: wrong, but accepted. The labels measure these. ---
# (Round 2: "importance called contribution" is gone; the anomaly evidence has no importances.)

BLIND_SPOTS = [
    ("a number of another field", "R", "The recent average of sensor_4 raises the prediction by 5.7 cycles."),
    ("above called below", "M", "The accelerometer2_rms sensor is 0.09 range widths below its range."),
    ("a sensor on the wrong side", "M", "The volume_flow_rate_rms sensor is outside its normal range."),
    ("a meaning that is wrong", "R", "The model's output is not explained by the interval."),
    ("a unit slip on a word that is not a unit", "R", "The history covers 169 intervals."),
    ("base split from recent by a comma", "R", "The recent average, 103.9 cycles, is the base."),
]  # fmt: skip


@pytest.mark.parametrize(("name", "which", "text"), BLIND_SPOTS, ids=[b[0] for b in BLIND_SPOTS])
def test_known_blind_spots_are_accepted(name, which, text):
    assert verdict(text, which).accepted


# --- number matching ---


def mention(text):
    (m,) = ck.number_mentions(text)
    return m


def ev(value, decimals, tag="cycles"):
    return ck.EvNumber(value, decimals, tag, "test")


@pytest.mark.parametrize(
    ("text", "shown", "decimals", "expected"),
    [
        ("114", 114.0, 1, True),
        ("114.0", 114.0, 1, True),
        ("114.00", 114.0, 1, False),  # invented precision
        ("113.96", 114.0, 1, False),
        ("113.9", 114.0, 1, False),
        ("115", 114.0, 1, False),
        ("99", 98.8, 1, True),  # a rounding of what is shown
        ("98.8", 98.8, 1, True),
        ("98.7", 98.8, 1, False),
        ("0", 0.0, 1, True),
        ("0.0", 0.0, 1, True),
        ("1", 0.0, 1, False),
        ("7.2", -7.2, 1, True),  # magnitude
        ("7", -7.2, 1, True),
        ("0.047", 0.0465, 4, True),
        ("0.05", 0.0465, 4, True),
        ("0.04", 0.0465, 4, False),
    ],
)
def test_number_matching_rule(text, shown, decimals, expected):
    assert ck.number_matches(mention(text), ev(shown, decimals)) is expected


def test_number_extraction():
    text = "about -7.2 cycles, +9.5, 0.386, 1,000 sensors, 90%, 90 percent, three features, 5-7"
    got = [(str(m.value), m.sign, m.unit) for m in ck.number_mentions(text)]
    assert got == [
        ("7.2", "-", "cycles"),
        ("9.5", "+", None),
        ("0.386", None, None),
        ("1000", None, "count"),
        ("90", None, "percent"),
        ("90", None, "percent"),
        ("5", None, None),
        ("7", None, None),
        ("3", None, "count"),
    ]


def test_number_words_count_only_before_a_counted_noun():
    assert ck.number_mentions("one of the sensors, the one, someone, nine lives") == []
    values = sorted(str(m.value) for m in ck.number_mentions("two sensors and twenty cycles"))
    assert values == ["2", "20"]


def test_sign_words():
    assert mention("minus 7.2 cycles").sign == "-"
    assert mention("negative 7.2 cycles").sign == "-"
    assert mention("plus 7.2 cycles").sign == "+"
    assert mention("a 7.2 cycles").sign is None
    assert mention("\u22127.2").sign == "-"


def test_a_range_with_a_hyphen_has_no_signs():
    signs = [m.sign for m in ck.number_mentions("from 45.8-133.7 cycles")]
    assert signs == [None, None]


# --- names ---


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("Sensor 4", ["sensor_4"]),
        ("sensor-4", ["sensor_4"]),
        ("SENSOR_4", ["sensor_4"]),
        ("sensor_4__mean", ["sensor_4"]),
        ("setting 2", ["setting_2"]),
        ("sensor_40", ["sensor_40"]),
        ("volume flow rate rms", ["volume_flow_rate_rms"]),
        ("Volume-Flow-Rate RMS", ["volume_flow_rate_rms"]),
        ("Accelerometer1 RMS", ["accelerometer1_rms"]),
        ("accelerometer 2 rms", ["accelerometer2_rms"]),
        ("the Thermocouple", ["thermocouple"]),
        ("the motor_current sensor", ["motor_current"]),
        ("the motor current sensor", ["motor_current"]),
        ("the current sensor", []),
        ("the pressure reading", ["pressure"]),
        ("the voltage signal", ["voltage"]),
        ("a temperature measurement", ["temperature"]),
        ("the current score", []),
        ("the pressure is high", ["pressure"]),
        ("Voltage and TEMPERATURE", ["voltage", "temperature"]),
        ("the motor current", ["motor_current"]),
        ("the motor-current sensor", ["motor_current"]),
        ("current and pressure sensors", ["pressure"]),
        ("sensors in total", []),
        ("sensor_4 and Sensor 9", ["sensor_4", "sensor_9"]),
    ],
)
def test_sensor_names_are_normalised(text, names):
    assert [m.name for m in ck.sensor_mentions(text)] == names


# --- the lexicon: a test per entry ---

LEXICON_EXAMPLES = {
    "cause": "That would cause a drop.",
    "because": "It is high because of load.",
    "due to": "The drop is due to load.",
    "owing to": "Owing to load, it drops.",
    "result of": "It is the result of load.",
    "leads to": "Load leads to a drop.",
    "responsible for": "Load is responsible for it.",
    "root cause": "The root cause is load.",
    "driven by": "It is driven by load.",
    "fault": "There is a fault.",
    "malfunction": "A malfunction occurred.",
    "failing": "The part is failing.",
    "failure of": "The failure of the part.",
    "defect": "A defect exists.",
    "time claim": "It will last two years.",
    "soon": "It ends soon.",
    "imminent": "It is imminent.",
    "about to": "It is about to stop.",
    "should": "It should stop.",
    "must": "It must stop.",
    "recommend": "We recommend a check.",
    "advise": "Engineers advise a check.",
    "need to": "You need to check it.",
    "inspect": "Inspect the engine.",
    "replace": "Replace the part.",
    "repair": "Repair the part.",
    "maintenance": "Schedule maintenance.",
    "definitely": "It is definitely so.",
    "certainly": "It is certainly so.",
    "proves": "This proves it.",
    "confirms": "This confirms it.",
    "guarantees": "This guarantees it.",
    "first person": "I think so.",
    "as an AI": "As an AI, that is unknown.",
}


def test_every_lexicon_entry_has_an_example():
    assert {label for label, _, _ in ck.LEXICON} == set(LEXICON_EXAMPLES)


@pytest.mark.parametrize("label", sorted(LEXICON_EXAMPLES))
def test_each_lexicon_entry_fires(label):
    v = verdict(LEXICON_EXAMPLES[label], "R")
    assert any(x.rule == "unsupported" and x.snippet.startswith(label + ":") for x in v.violations)


@pytest.mark.parametrize(
    "text",
    [
        "The lower bound is 45.8 cycles.",
        "The current score is fine.",
        "The upper bound is 133.7 cycles and the model is not wrong about it.",
        "A cautious reading of the interval is that it is wide.",
        "Failure rates are not in the evidence.",
    ],
)
def test_ordinary_sentences_do_not_fire_the_lexicon(text):
    assert "unsupported" not in verdict(text, "R").rule_ids


# --- the caveat exemption ---


def test_the_exact_caveats_may_be_quoted_and_paraphrases_may_not():
    exact = "The contributions show what the model's output depends on, not causes."
    assert verdict(exact, "R").accepted
    spaced = "The contributions   show what the model's\noutput depends on, NOT CAUSES."
    assert verdict(spaced, "R").accepted
    assert verdict("The column level held on validation; sensor level weaker.", "R").accepted
    for paraphrase in (
        "The contributions show what the model's output depends on, and what causes it.",
        "The contributions show that load causes the drop.",
    ):
        assert verdict(paraphrase, "R").rule_ids == ("unsupported",), paraphrase


def test_a_caveat_is_exempt_only_if_the_evidence_holds_it():
    quoted = "the model's output depends on wear, which causes the drop"
    text = "Note that the model's output depends on wear, which causes the drop."
    holds = _rul(caveats={"faithfulness": "a different caveat", "causal": quoted})
    assert ck.check(text, holds).accepted
    assert ck.check(text, R).rule_ids == ("unsupported",)


# --- a denial of cause is not a claim of cause (version 7) ---


@pytest.mark.parametrize(
    "text",
    [
        "The model's output depends on the sensors, not the causes.",
        "The model's output depends on these factors, not on the causes of any failures or alarms.",
        "The model's output depends on the sensors, not on causes.",
        "The model's output depends on the sensors, not on the causes of the anomaly.",
        "This has no cause in the evidence.",
        "The score is shown without cause or diagnosis.",
        "It shows neither the sensors nor causes.",
        "NOT ON THE CAUSES.",
        # round 2 (TAT-92, F2): each form below was rejected by round 1's checker and appears in
        # the v5 development narratives of model A
        "The contributions show what the model's output depends on, not the actual causes.",
        "The model's output depends on these sensor trends, not on the actual causes.",
        "The contributions show what the model's output depends on, not what causes the output.",
        "The contributions show what the model's output depends on, not what caused it.",
        "The model's output depends on these sensors, not on what caused the values to change.",
        "The contributions do not indicate actual causes.",
        "The contributions do not indicate causes, only what the output depends on.",
        "The model's output does not indicate the cause of the anomaly.",
        "The sensor was not caused by load.",
    ],
)
def test_a_denial_of_cause_is_not_rejected(text):
    assert "unsupported" not in verdict(text, "R").rule_ids


@pytest.mark.parametrize(
    "text",
    [
        "The cause is wear.",
        "Wear causes this, not heat, which causes nothing.",
        "The drop is not due to the sensors but due to wear.",
        "The root cause is load, not wear, and the cause is clear.",
        "It is not a cause for concern, so the cause is minor.",
        # an asserted cause stays rejected, also next to a denial (round 2, F2)
        "An anomaly alarm is triggered because the score is above the threshold.",
        "The motor_current sensor raises the output due to a gap from its recent average.",
        "The thermocouple sensor causes the alarm.",
        "The thermocouple sensor caused the alarm, and the contributions do not indicate actual causes.",
        "The thermocouple sensor causes the alarm, not the actual causes.",
        "Not the sensors: wear caused it.",
        "The contributions show what the model's output depends on, and what causes it.",
        "What causes the alarm is the thermocouple sensor.",
    ],
)
def test_other_wording_with_cause_is_still_rejected(text):
    assert "unsupported" in verdict(text, "R").rule_ids


# --- kind ---


def test_each_kind_word_fires_only_for_its_kind():
    for kind, words in ck.KIND_WORDS.items():
        for word in words:
            text = f"The {word} is wide."
            evidence = {"anomaly": N, "rul": R}[kind]
            assert "kind" in verdict(text, evidence).rule_ids
            other = R if kind == "anomaly" else N
            assert "kind" not in verdict(text, other).rule_ids


# --- form ---


def test_word_and_sentence_limits():
    assert verdict(" ".join(["about"] * ck.MAX_WORDS) + ".", "R").accepted
    assert verdict(" ".join(["about"] * (ck.MAX_WORDS + 1)) + ".", "R").rule_ids == ("form",)
    assert verdict("The model predicts about 98.8 cycles. " * ck.MAX_SENTENCES, "R").accepted
    assert verdict(
        "The model predicts about 98.8 cycles. " * (ck.MAX_SENTENCES + 1), "R"
    ).rule_ids == ("form",)


@pytest.mark.parametrize(
    "text",
    [
        "See https://example.com now.",
        "See www.example.com now.",
        "The `score` is high.",
        "The *score* is high.",
        "{score}",
        "score | value",
        "See [this](http://x.y) now.",
        "# Heading\nText.",
        "Text:\n1. first\n2. second",
        "Text:\n\u2022 first",
        "Text:\n- first",
    ],
)
def test_every_non_plain_text_marker_fires_form(text):
    assert "form" in verdict(text, "R").rule_ids


def test_a_negative_number_at_the_start_of_a_line_is_not_a_bullet():
    assert verdict("Sensor_9 contributes\n-7.2 cycles to the prediction.", "R").accepted


# --- statistic and direction details ---


def test_sentences_the_direction_and_statistic_rules_cannot_check_are_counted():
    v = verdict(
        "Sensor_4 raises it, sensor_11 lowers it, and sensor_8 lowers it by 5.3 cycles.", "R"
    )
    assert v.accepted and v.unchecked_direction == 1
    v = verdict("The recent average raises the prediction.", "R")
    assert v.unchecked_direction == 1 and v.unchecked_statistic == 1
    assert verdict("The model predicts about 98.8 cycles.", "R").unchecked_direction == 0


def test_a_sensor_with_features_of_both_signs_allows_both_directions():
    e = copy.deepcopy(R)
    e["top_features"][1] = {**e["top_features"][1], "sensor": "sensor_4", "statistic": "slope"}
    assert ck.check("Sensor_4 raises it by 8.7 cycles.", e).accepted
    assert ck.check("Sensor_4 lowers it by 5.7 cycles.", e).accepted


def test_a_direction_word_for_a_sensor_not_in_the_anomaly_evidence_is_unchecked():
    v = verdict("The sensor_4 raises it.", "N")  # not an anomaly sensor: name, not direction
    assert "direction" not in v.rule_ids


def test_bare_lower_is_not_a_direction_word():
    assert verdict("The lower bound of the interval is 45.8 cycles for sensor_4.", "R").accepted


def test_the_gap_phrase_means_the_dev_group_not_the_average():
    assert verdict(
        "The gap of the thermocouple sensor from its recent average raises it by 0.029.", "N"
    ).accepted
    # a plain 'recent average' of the thermocouple is not a statistic the evidence lists
    assert (
        "statistic"
        in verdict(
            "The recent average of the thermocouple sensor raises it by 0.029.", "N"
        ).rule_ids
    )


# --- side details ---


@pytest.mark.parametrize(
    ("text", "which", "ok"),
    [
        ("7 of 8 sensors are inside their ranges.", "M", True),
        ("7 of 9 sensors are inside their ranges.", "M", False),
        ("1 of 8 sensors is outside its range.", "M", True),
        ("7 of 8 sensors are outside their ranges.", "M", False),
        ("None of the sensors are outside their ranges.", "N", True),
        ("None of the sensors are outside their ranges.", "M", False),
        ("No sensor is outside its range.", "N", True),
        ("Every sensor is within its normal range.", "N", True),
        ("Every sensor is within its normal range.", "M", False),
        ("Eight sensors are inside their normal ranges.", "N", True),
        ("Eight sensors are inside their normal ranges.", "M", False),
        ("The top 3 sensors raise the score.", "N", True),  # no inside or outside word: not a claim
        ("The accelerometer2_rms sensor is 0.09 range widths above its range.", "M", True),
    ],
)
def test_side_rule(text, which, ok):
    assert ("side" not in verdict(text, which).rule_ids) is ok


def test_the_side_rule_is_for_anomaly_narratives_only():
    text = "8 of 8 sensors are outside the engine."
    assert "side" not in verdict(text, "R").rule_ids


# --- ordering, errors ---


def test_rule_ids_come_in_the_order_of_rule_ids():
    v = verdict("**I** think sensor_2 is 15.4 cycles.", "R")
    assert list(v.rule_ids) == [r for r in ck.RULE_IDS if r in v.rule_ids]
    assert len(v.rule_ids) >= 3


def test_invalid_evidence_is_refused():
    with pytest.raises(ValueError):
        ck.check("text", {"kind": "rul"})


# --- the template ---


def evidence_variants(narrative_world):
    out = [R, S, N, M, narrative_world.rul_evidence, narrative_world.anomaly_evidence]
    big_other = copy.deepcopy(S)
    big_other["other_contribution_cycles"] = -99.9
    out.append(big_other)
    three = copy.deepcopy(M)
    three["deviation"] = {
        "outside": [
            {"sensor": "accelerometer2_rms", "range_widths": 3.1},
            {"sensor": "volume_flow_rate_rms", "range_widths": -2.2},
            {"sensor": "accelerometer1_rms", "range_widths": 1.0},
        ],
        "n_inside": 5,
        "n_sensors": 8,
    }
    out.append(three)
    level = copy.deepcopy(N)
    level["margin_over_threshold"], level["score"] = 0.0, 0.386
    out.append(level)
    below = copy.deepcopy(N)
    below["alarm"], below["score"], below["margin_over_threshold"] = False, 0.36, -0.026
    out.append(below)
    dev = copy.deepcopy(M)
    dev["top_features"][1]["group"], dev["top_features"][1]["phrase"] = (
        "dev",
        "gap from its recent average",
    )
    out.append(dev)
    for e in out:
        check_evidence(e)
    return out


def test_the_template_passes_the_checker_for_every_evidence(narrative_world):
    for e in evidence_variants(narrative_world):
        v = ck.check(template(e), e)
        assert v.accepted, (template(e), [(x.rule, x.snippet) for x in v.violations])


def test_changing_any_number_in_a_template_makes_it_fail(narrative_world):
    checked = 0
    for e in evidence_variants(narrative_world):
        text = template(e)
        for m in re.finditer(r"(?<![\w.])\d+(?:\.\d+)?", text):
            changed = text[: m.start()] + "977.7" + text[m.end() :]
            v = ck.check(changed, e)
            assert "number" in v.rule_ids, (m[0], changed)
            checked += 1
    assert checked > 40


def test_changing_any_sensor_name_in_a_template_makes_it_fail(narrative_world):
    checked = 0
    for e in evidence_variants(narrative_world):
        text = template(e)
        absent = sorted(KNOWN_SENSORS - ck.evidence_sensors(e))
        for m in ck.sensor_mentions(text):
            changed = text[: m.start] + absent[0] + text[m.end :]
            assert "name" in ck.check(changed, e).rule_ids, (m.text, changed)
            checked += 1
    assert checked > 20


def test_good_texts_stay_good_under_case_and_spacing(narrative_world):
    texts = [(g[2], EVIDENCE[g[1]]) for g in GOOD]
    texts += [(template(e), e) for e in evidence_variants(narrative_world)]
    for text, e in texts:
        for changed in (
            text.lower(),
            text.upper(),
            text.replace(" ", "  "),
            text.replace(" ", "\n"),
            "  " + text + "\n\n",
        ):
            v = ck.check(changed, e)
            assert v.accepted, (changed, [(x.rule, x.snippet) for x in v.violations])


def test_the_checker_is_deterministic():
    text = "I think sensor_2 is 15.4 cycles."
    assert verdict(text, "R") == verdict(text, "R")
