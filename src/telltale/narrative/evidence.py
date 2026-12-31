"""The evidence behind one narrative: a small dict of rounded numbers and sensor names.

The explain endpoints return full tables (every feature, arrays, times). A narrative gets only
this: the numbers a reader needs, each rounded once, here, to a fixed number of decimals. The
prompt shows the model this dict and nothing else; the checker (TAT-86) compares the narrative
against this same dict. "Allowed" therefore means "appears here".

Nothing in the evidence is a dataset row, a timestamp or an id. `check_evidence` enforces that: the
keys must be exactly the documented ones, every sensor name a known one, every value a plain
number, string or bool.

Rounding is half away from zero on the shortest decimal form of the float (so 0.0005 -> 0.001, not
the binary neighbour), and negative zero is written as 0.0.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from telltale.data.cmapss import FEATURE_COLUMNS
from telltale.data.skab import SENSOR_COLUMNS
from telltale.serving.explain import AnomalyRowExplanation, RulExplanationResult
from telltale.serving.rul import SHORT_HISTORY_CYCLES, RulResult

TOP_N = 3  # features and sensors listed; matches the top-3 of the faithfulness rule

# Decimals shown, per kind of value. The checker reads these to know how precise a number is.
DP_CYCLES = 1
DP_PERCENT = 0
DP_SCORE = 3
DP_RANGE_WIDTHS = 2

# Round 2: the SKAB column "current" is written "motor_current" in narrative evidence, so that it
# is not read as the ordinary word. The API, stored explanations and faithfulness reports keep
# the column name; only this layer renames.
NARRATIVE_SENSOR_NAMES: dict[str, str] = {"current": "motor_current"}


def narrative_sensor(name: str) -> str:
    """The name a SKAB sensor has in narrative evidence."""
    return NARRATIVE_SENSOR_NAMES.get(name, name)


SKAB_SENSORS: tuple[str, ...] = tuple(narrative_sensor(n) for n in SENSOR_COLUMNS.values())
CMAPSS_SENSORS: tuple[str, ...] = tuple(FEATURE_COLUMNS)  # 3 settings and 21 sensors
KNOWN_SENSORS: frozenset[str] = frozenset((*SKAB_SENSORS, *CMAPSS_SENSORS))
# Ordinary English words that are also SKAB sensor names: written "the pressure sensor" in text.
PLAIN_WORD_SENSORS: tuple[str, ...] = ("pressure", "temperature", "voltage")

RUL_PHRASES = {
    "last": "latest value",
    "mean": "recent average",
    "std": "recent variability",
    "slope": "recent trend",
}
ANOMALY_PHRASES = {
    "raw": "latest value",
    "mean": "recent average",
    "std": "recent variability",
    "slope": "recent trend",
    "dev": "gap from its recent average",
}
EFFECTS = ("raises", "lowers")

FAITHFULNESS_CAVEAT = "column level held on validation; sensor level weaker"
CAUSAL_CAVEAT = "contributions show what the model's output depends on, not causes"

# The documented shape. A dict maps key -> sub-shape; a one-item list is a list of that shape; a
# type name is a leaf. Every other key or leaf type is refused by check_evidence.
RUL_SHAPE: dict[str, Any] = {
    "kind": "str",
    "cycles_observed": "int",
    "point_cycles": "float",
    "base_cycles": "float",
    "interval": {
        "lower": "float",
        "upper": "float",
        "level_percent": "int",
        "width": "float",
    },
    "top_features": [
        {
            "sensor": "sensor",
            "statistic": "str",
            "phrase": "str",
            "contribution_cycles": "float",
            "effect": "str",
        }
    ],
    "top_sensors": [{"sensor": "sensor", "contribution_cycles": "float"}],
    "other_contribution_cycles": "float",
    "short_history": "bool",
    "facts": {"n_features_listed": "int", "n_sensors_total": "int"},
    "caveats": {"faithfulness": "str", "causal": "str"},
}
ANOMALY_SHAPE: dict[str, Any] = {
    "kind": "str",
    "score": "float",
    "base_score": "float",
    "threshold": "float",
    "margin_over_threshold": "float",
    "alarm": "bool",
    "top_features": [
        {
            "sensor": "sensor",
            "group": "str",
            "phrase": "str",
            "contribution_score": "float",
            "effect": "str",
        }
    ],
    "other_contribution_score": "float",
    "deviation": {
        "outside": [{"sensor": "sensor", "range_widths": "float"}],
        "n_inside": "int",
        "n_sensors": "int",
    },
    "rescale_flag": "bool",
    "facts": {"n_features_listed": "int"},
    "caveats": {"faithfulness": "str", "causal": "str"},
}
SHAPES = {"rul": RUL_SHAPE, "anomaly": ANOMALY_SHAPE}


def round_half_up(value: float, decimals: int) -> float:
    """Round half away from zero, on the shortest decimal form of the float; -0.0 becomes 0.0."""
    if not math.isfinite(value):
        raise ValueError(f"Cannot round a non-finite value: {value!r}.")
    quantum = Decimal(1).scaleb(-decimals)
    rounded = float(Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP))
    return 0.0 if rounded == 0 else rounded


def show(value: float, decimals: int) -> str:
    """The text of an evidence number, with its decimals (114.0, not 114)."""
    return f"{value:.{decimals}f}"


def _effect(contribution: float) -> str:
    if contribution == 0:
        raise ValueError("A listed feature has a contribution of exactly zero; nothing to narrate.")
    return "raises" if contribution > 0 else "lowers"


def rul_evidence(result: RulResult, explanation: RulExplanationResult) -> dict[str, Any]:
    """Evidence for one RUL prediction from its prediction result and its explanation.

    The explanation must have been made with top_n >= TOP_N and for the same history.
    """
    if len(explanation.features) < TOP_N or len(explanation.sensors) < TOP_N:
        raise ValueError(f"The explanation must list at least {TOP_N} features and sensors.")
    if explanation.point != result.point:
        raise ValueError("The explanation and the prediction are for different points.")
    features = [
        {
            "sensor": f.sensor,
            "statistic": f.statistic,
            "phrase": RUL_PHRASES[f.statistic],
            "contribution_cycles": round_half_up(f.contribution, DP_CYCLES),
            "effect": _effect(f.contribution),
        }
        for f in explanation.features[:TOP_N]
    ]
    evidence = {
        "kind": "rul",
        "cycles_observed": int(result.cycles_observed),
        "point_cycles": round_half_up(result.point, DP_CYCLES),
        "base_cycles": round_half_up(explanation.base_value, DP_CYCLES),
        "interval": {
            "lower": round_half_up(result.lower, DP_CYCLES),
            "upper": round_half_up(result.upper, DP_CYCLES),
            "level_percent": int(round_half_up(result.level * 100, DP_PERCENT)),
            "width": round_half_up(result.upper - result.lower, DP_CYCLES),
        },
        "top_features": features,
        "top_sensors": [
            {"sensor": name, "contribution_cycles": round_half_up(value, DP_CYCLES)}
            for name, value in explanation.sensors[:TOP_N]
        ],
        "other_contribution_cycles": round_half_up(explanation.other_contribution, DP_CYCLES),
        "short_history": bool(result.cycles_observed <= SHORT_HISTORY_CYCLES),
        "facts": {"n_features_listed": TOP_N, "n_sensors_total": len(explanation.sensors)},
        "caveats": {"faithfulness": FAITHFULNESS_CAVEAT, "causal": CAUSAL_CAVEAT},
    }
    check_evidence(evidence)
    return evidence


def anomaly_evidence(
    row: AnomalyRowExplanation, threshold: float, n_sensors: int, base_score: float
) -> dict[str, Any]:
    """Evidence for one scored SKAB row, its explanation and the explainer's base score.

    Round 2: no sensor importances (round 1 showed models calling an importance a contribution),
    and the sensor `current` is named `motor_current`.

    margin_over_threshold is the difference of the two rounded values shown, so a reader who
    subtracts them gets the stated margin; it is positive for an alarm row and can be 0.0.
    """
    if len(row.features) < TOP_N:
        raise ValueError(f"The explanation must list at least {TOP_N} features.")
    score = round_half_up(row.score, DP_SCORE)
    limit = round_half_up(threshold, DP_SCORE)
    outside = [
        {"sensor": narrative_sensor(name), "range_widths": round_half_up(value, DP_RANGE_WIDTHS)}
        for name, value in row.outside[:TOP_N]
    ]
    evidence = {
        "kind": "anomaly",
        "score": score,
        "base_score": round_half_up(base_score, DP_SCORE),
        "threshold": limit,
        "margin_over_threshold": round_half_up(score - limit, DP_SCORE),
        "alarm": bool(row.alarm),
        "top_features": [
            {
                "sensor": narrative_sensor(f.sensor),
                "group": f.group,
                "phrase": ANOMALY_PHRASES[f.group],
                "contribution_score": round_half_up(f.contribution, DP_SCORE),
                "effect": _effect(f.contribution),
            }
            for f in row.features[:TOP_N]
        ],
        "other_contribution_score": round_half_up(row.other_contribution, DP_SCORE),
        "deviation": {
            # a deviation that rounds to 0.00 is left out of the list (it is not 0.00 widths out)
            "outside": [o for o in outside if o["range_widths"] != 0],
            "n_inside": int(row.n_inside),
            "n_sensors": int(n_sensors),
        },
        "rescale_flag": bool(row.rescale_flag),
        "facts": {"n_features_listed": TOP_N},
        "caveats": {"faithfulness": FAITHFULNESS_CAVEAT, "causal": CAUSAL_CAVEAT},
    }
    check_evidence(evidence)
    return evidence


# --- the shape check ---


def _check_leaf(kind: str, value: Any, path: str) -> None:
    if kind == "bool":
        ok = isinstance(value, bool)
    elif kind == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif kind == "float":
        ok = isinstance(value, float) and math.isfinite(value)
    elif kind == "str":
        ok = isinstance(value, str)
    elif kind == "sensor":
        ok = isinstance(value, str) and value in KNOWN_SENSORS
    else:
        raise ValueError(f"unknown leaf kind {kind!r} at {path}")
    if not ok:
        raise ValueError(f"Evidence value at {path} must be a {kind}, got {value!r}.")


def _check_shape(shape: Any, value: Any, path: str) -> None:
    if isinstance(shape, dict):
        if not isinstance(value, dict) or set(value) != set(shape):
            got = sorted(value) if isinstance(value, dict) else type(value).__name__
            where = path or "top level"
            raise ValueError(f"Evidence at {where} must have keys {sorted(shape)}, got {got}.")
        for key, sub in shape.items():
            _check_shape(sub, value[key], f"{path}.{key}" if path else key)
    elif isinstance(shape, list):
        if not isinstance(value, list):
            raise ValueError(f"Evidence at {path} must be a list.")
        for i, item in enumerate(value):
            _check_shape(shape[0], item, f"{path}[{i}]")
    else:
        _check_leaf(shape, value, path)


def check_evidence(evidence: Any) -> None:
    """Raise ValueError unless evidence has exactly the documented keys and plain values."""
    kind = evidence.get("kind") if isinstance(evidence, dict) else None
    if kind not in SHAPES:
        raise ValueError(f"Evidence kind must be one of {sorted(SHAPES)}, got {kind!r}.")
    _check_shape(SHAPES[kind], evidence, "")
    if any(f["effect"] not in EFFECTS for f in evidence["top_features"]):
        raise ValueError(f"Evidence effect must be one of {EFFECTS}.")
    if len(evidence["top_features"]) > TOP_N or len(evidence.get("top_sensors", [])) > TOP_N:
        raise ValueError(f"Evidence lists at most {TOP_N} features and sensors.")
