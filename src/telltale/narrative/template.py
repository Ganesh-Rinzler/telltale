"""The fallback narrative: the same evidence in fixed wording, with no model.

Pure string formatting, so the same evidence always gives the same text. It is what is published
when the model's text is rejected or no model is available, so it must pass the checker: a test
(TAT-86) requires that for every evidence object it is given, and the wording here avoids the
checker's lexicon (no causal, advice, certainty or time words) for that reason.

Sensor names: a C-MAPSS sensor or setting (`sensor_4`, `setting_1`) is written as it is; every
SKAB sensor is written "the NAME sensor" (the thermocouple sensor, the motor_current sensor), so
all of them read alike and an ordinary word such as "pressure" is never taken for a sensor by
accident.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from telltale.narrative.evidence import (
    DP_CYCLES,
    DP_RANGE_WIDTHS,
    DP_SCORE,
    check_evidence,
    show,
)

IDENTIFIER_PREFIXES = ("sensor_", "setting_")


def sensor_label(name: str) -> str:
    """The sensor as it is written in text (see the module note)."""
    return name if name.startswith(IDENTIFIER_PREFIXES) else f"the {name} sensor"


def join_list(items: Sequence[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _feature_phrase(feature: Mapping[str, Any]) -> str:
    label = sensor_label(feature["sensor"])
    if feature.get("group") == "dev":
        return f"the gap of {label} from its recent average"
    return f"the {feature['phrase']} of {label}"


def remaining_sentence(
    other: float, listed: Sequence[float], what: str, decimals: int, unit: str
) -> str | None:
    """Say what the unlisted features add up to, if that is more than the listed ones put together.

    other and listed are evidence values (already rounded). what is "the prediction" or "the
    score"; unit is " cycles" or "". The sign is carried by "raise" or "lower".
    """
    if abs(other) <= sum(abs(v) for v in listed) or other == 0:
        return None
    word = "raise" if other > 0 else "lower"
    return f"The remaining features together {word} {what} by {show(abs(other), decimals)}{unit}."


def rul_template(evidence: Mapping[str, Any]) -> str:
    """The narrative of a RUL evidence object."""
    check_evidence(evidence)
    if evidence["kind"] != "rul":
        raise ValueError("rul_template needs RUL evidence.")
    interval = evidence["interval"]
    drivers = [
        f"{_feature_phrase(f)} ({f['effect']} it by "
        f"{show(abs(f['contribution_cycles']), DP_CYCLES)} cycles)"
        for f in evidence["top_features"]
    ]
    sentences = [
        f"The model predicts about {show(evidence['point_cycles'], DP_CYCLES)} cycles of "
        f"remaining useful life, with a {interval['level_percent']}% interval from "
        f"{show(interval['lower'], DP_CYCLES)} to {show(interval['upper'], DP_CYCLES)} cycles; "
        "the interval comes from separate models and is not explained.",
        f"Compared with the model's average prediction of "
        f"{show(evidence['base_cycles'], DP_CYCLES)} cycles, the prediction depends most on "
        f"{join_list(drivers)}.",
    ]
    other = evidence["other_contribution_cycles"]
    remaining = remaining_sentence(
        other,
        [f["contribution_cycles"] for f in evidence["top_features"]],
        "the prediction",
        DP_CYCLES,
        " cycles",
    )
    if remaining:
        sentences.append(remaining)
    if evidence["short_history"]:
        sentences.append(
            f"Only {evidence['cycles_observed']} cycles have been observed; on validation data "
            "only, intervals for histories this short covered the true value less often, which "
            "has not been verified on held-out engines."
        )
    sentences.append(
        "This shows what the prediction depends on, not what happens inside the engine."
    )
    return " ".join(sentences)


def anomaly_template(evidence: Mapping[str, Any]) -> str:
    """The narrative of an anomaly evidence object."""
    check_evidence(evidence)
    if evidence["kind"] != "anomaly":
        raise ValueError("anomaly_template needs anomaly evidence.")
    score, threshold = evidence["score"], evidence["threshold"]
    margin = evidence["margin_over_threshold"]
    if margin == 0:
        first = (
            f"The row scores {show(score, DP_SCORE)}, level with the alarm threshold of "
            f"{show(threshold, DP_SCORE)}."
        )
    else:
        side = "above" if margin > 0 else "below"
        first = (
            f"The row scores {show(score, DP_SCORE)}, {show(abs(margin), DP_SCORE)} {side} "
            f"the alarm threshold of {show(threshold, DP_SCORE)}."
        )
    drivers = [
        f"{_feature_phrase(f)} ({f['effect']} it by {show(abs(f['contribution_score']), DP_SCORE)})"
        for f in evidence["top_features"]
    ]
    sentences = [
        first,
        f"Relative to the model's base score of {show(evidence['base_score'], DP_SCORE)}, the "
        f"score depends most on {join_list(drivers)}.",
    ]
    other = evidence["other_contribution_score"]
    remaining = remaining_sentence(
        other,
        [f["contribution_score"] for f in evidence["top_features"]],
        "the score",
        DP_SCORE,
        "",
    )
    if remaining:
        sentences.append(remaining)
    deviation = evidence["deviation"]
    counts = f"{deviation['n_inside']} of {deviation['n_sensors']} sensors are inside theirs."
    if deviation["outside"]:
        parts = [
            f"{sensor_label(o['sensor'])} is {show(abs(o['range_widths']), DP_RANGE_WIDTHS)} "
            f"range widths {'above' if o['range_widths'] > 0 else 'below'} its range"
            for o in deviation["outside"]
        ]
        sentences.append(f"Against the normal training ranges, {join_list(parts)}. {counts}")
    else:
        sentences.append(
            f"{deviation['n_inside']} of {deviation['n_sensors']} sensors are inside their "
            "normal training ranges."
        )
    sentences.append("This shows what the score depends on, not what happened to the machine.")
    return " ".join(sentences)


def template(evidence: Mapping[str, Any]) -> str:
    """The fallback narrative for either kind of evidence."""
    check_evidence(evidence)
    return rul_template(evidence) if evidence["kind"] == "rul" else anomaly_template(evidence)
