"""Template narratives for the API: evidence from the explain results, then fixed wording.

Two rounds of evaluation (reports/stage4_validation_narratives.md and
reports/stage4_validation_narratives_round2.md) found that an LLM narrator's text could not be
trusted to match its evidence, so the API publishes the template and nothing else. This module
imports only the evidence builders and the template; it never imports the LLM client, the prompt
or the cache, and no code path here makes a network call. A test pins both facts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from telltale.narrative.evidence import TOP_N, anomaly_evidence, rul_evidence
from telltale.narrative.template import template
from telltale.serving import anomaly as anomaly_serving
from telltale.serving.explain import AnomalyExplanationResult, RulExplanationResult
from telltale.serving.rul import RulResult

SOURCE = "template"
EVALUATION_REPORTS = (
    "reports/stage4_validation_narratives.md",
    "reports/stage4_validation_narratives_round2.md",
)
EVALUATION_NOTE = (
    "Fixed wording filled from the evidence. An LLM narrator was evaluated twice on validation "
    "data and did not pass, so none is used; the two reports give the evaluation."
)


@dataclass(frozen=True)
class Narrative:
    """One narrative and the evidence it was written from."""

    text: str
    evidence: dict[str, Any]


def rul_narrative(result: RulResult, explanation: RulExplanationResult) -> Narrative:
    """The template narrative of one RUL prediction. The explanation must list >= TOP_N features."""
    evidence = rul_evidence(result, explanation)
    return Narrative(template(evidence), evidence)


def anomaly_narratives(explanation: AnomalyExplanationResult) -> list[tuple[int, Narrative]]:
    """(row index, narrative) for each explained row, in the order the rows were asked for."""
    out = []
    for row in explanation.rows:
        evidence = anomaly_evidence(
            row, explanation.threshold, len(anomaly_serving.SENSORS), explanation.base_score
        )
        out.append((row.row_index, Narrative(template(evidence), evidence)))
    return out


__all__ = [
    "EVALUATION_NOTE",
    "EVALUATION_REPORTS",
    "SOURCE",
    "TOP_N",
    "Narrative",
    "anomaly_narratives",
    "rul_narrative",
]
