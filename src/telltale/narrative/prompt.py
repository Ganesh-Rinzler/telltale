"""The prompt: fixed instructions plus the evidence as JSON. Nothing else reaches the model.

The builder takes the evidence object only, and refuses anything that is not exactly the
documented evidence (see evidence.check_evidence), so no path, id, row or environment value can
get into a prompt. The version and the hash of the fixed text are recorded in the narrative config
and are in every cache entry's request (the system text is part of the request).

The prompt is iterated on the development set only. Round 1 used v1 to v4 (v4 chosen; the code is
at the tag stage4-narratives-r1). Round 2 (TAT-89) allows at most two more, v5 and v6, each logged
in docs/decisions.md: v5 is v4 with the anomaly sensor `current` named `motor_current` (the anomaly
evidence no longer carries sensor importances; v4's text never described them). Which version and
model are used is decided by the rule in the plan (highest checker pass rate on the 45
development points, ties to the later prompt), and the prompt is frozen before the evaluation set
is touched.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from telltale.narrative.evidence import check_evidence
from telltale.narrative.llm import LlmRequest

PROMPT_VERSION = "v5"

SYSTEM = (
    "You write two to four plain sentences for an engineer who is reading a model's output. "
    "Use only the facts in the JSON the user sends. "
    "Copy numbers exactly as written, or round them; never compute a new number. "
    "Never write a JSON key name such as point_cycles or level_percent; say it in words. "
    "How to read the JSON. kind rul: a prediction of remaining life in cycles. "
    "point_cycles is the predicted remaining life; interval is the range around it at "
    "level_percent percent; cycles_observed is how many cycles have been seen. "
    "kind anomaly: an alarm score. When alarm is true, say that the score is above the threshold; "
    "do not say why the alarm fired. deviation lists the sensors outside their normal range "
    "(range_widths is how far outside); n_inside of the n_sensors sensors are inside it. "
    "The base value is, for kind rul (base_cycles), the model's average prediction in cycles; "
    "for kind anomaly (base_score), the model's average score on normal training data. "
    "Each contribution says how much a feature raises or lowers the output relative to it. "
    "Name a sensor called sensor_N or setting_N as written; write every other sensor as "
    "'the NAME sensor', for example 'the motor_current sensor' or 'the thermocouple sensor'. "
    "Say what the model's output depends on. "
    "For kind rul only: mention that the interval is not explained. "
    "For kind anomaly, do not mention an interval. "
    "No advice, no predictions in units of time, no lists, no headings, no markdown."
)
USER_PREFIX = "Evidence (JSON):\n"


def prompt_sha256() -> str:
    """Hash of the fixed text (system and the user-message prefix): changes if any word changes."""
    return hashlib.sha256(f"{SYSTEM}\n---\n{USER_PREFIX}".encode()).hexdigest()


def build_prompt(evidence: Mapping[str, Any]) -> str:
    """The user message: the fixed prefix and the evidence as compact JSON, key order kept."""
    check_evidence(evidence)
    return USER_PREFIX + json.dumps(evidence, ensure_ascii=False, separators=(", ", ": "))


def build_request(
    evidence: Mapping[str, Any],
    model: str,
    options: Mapping[str, Any],
    think: bool | None = None,
) -> LlmRequest:
    """The request that is sent and cached: fixed system text, the prompt, model and options."""
    return LlmRequest(
        system=SYSTEM,
        prompt=build_prompt(evidence),
        model=model,
        options=dict(options),
        think=think,
    )
