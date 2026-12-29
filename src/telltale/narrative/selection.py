"""Choose the (prompt version, model) pair on the development set, by the rule fixed in the plan.

The rule (plan version 9, written before the last prompt was run): among all prompt versions in
the cache and the three candidate models, take the pair with the most narratives that pass the
frozen checker on the 45 development points; a tie goes to the later prompt. Nothing else is
looked at. A tie between two models under the same prompt is not covered by the rule, so it raises
and the question goes back to Ganesh.

The functions here read the cache and take the development points' prompts as an argument (the
scripts build them from the validation data with points.py's rule); no Ollama. They choose on
development narratives, never on evaluation-set ones. The prompt versions are the groups of
cache entries that share one system text, ordered by the earliest time each was generated.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from telltale.narrative import checker
from telltale.narrative.candidates import CANDIDATES, GENERATION_OPTIONS, THINK
from telltale.narrative.narrative_config import NarrativeConfig
from telltale.narrative.points import Point
from telltale.narrative.prompt import PROMPT_VERSION, USER_PREFIX, build_prompt, prompt_sha256

DEV_POINTS = 45  # 20 FD001 validation cuts and 25 SKAB alarms (telltale.narrative.points)
SELECTED_ON = "development set"


def system_text_hash(system: str) -> str:
    """The hash of a stored system text, by the same formula as prompt.prompt_sha256."""
    return hashlib.sha256(f"{system}\n---\n{USER_PREFIX}".encode()).hexdigest()


@dataclass(frozen=True)
class PairResult:
    """Checker passes of one model under one prompt (a group of cache entries)."""

    group: int  # 1-based, in order of first appearance of the system text in the cache
    system_hash: str
    letter: str
    model: str
    n: int
    passed: int
    provider: str
    digest: str
    options: dict[str, Any]
    think: bool | None

    @property
    def pass_rate(self) -> float:
        return self.passed / self.n if self.n else 0.0


def prompts_of(evidence: Mapping[Point, Mapping[str, Any]]) -> frozenset[str]:
    """The user messages (prompts) of some points: the evidence of each, as the prompt builder
    writes it. A cache entry belongs to a point if its request's prompt is one of these."""
    return frozenset(build_prompt(e) for e in evidence.values())


def development_prompts(source: Any) -> frozenset[str]:
    """The prompts of the development points of `source` (points.py's rule), nothing else.

    `source` is an inputs.ValidationSource (or anything with points() and evidence()). The cache
    entries carry no point id; the evidence in an entry's prompt identifies its point, so the
    development entries are the ones whose prompt is in this set, in any order of the file.
    """
    development, evaluation = source.points()
    dev = prompts_of(source.evidence(development))
    if dev & prompts_of(source.evidence(evaluation)):
        raise ValueError("A development and an evaluation point have the same prompt.")
    return dev


def development_entries(path: Path, prompts: Collection[str]) -> list[dict[str, Any]]:
    """The cache entries whose prompt is one of the development points' prompts, in file order."""
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            if entry["request"]["prompt"] in prompts:
                entries.append(entry)
    return entries


def prompt_groups(entries: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Entries grouped by the hash of their system text, earliest prompt first.

    The order is by the earliest `created_utc` in each group (ties by first appearance), so it does
    not depend on the order of the lines in the file; "the later prompt" in the selection rule is
    the one first generated later.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        groups.setdefault(system_text_hash(entry["request"]["system"]), []).append(entry)
    first = {h: min(e["response"]["created_utc"] for e in rows) for h, rows in groups.items()}
    order = sorted(groups, key=lambda h: first[h])  # stable: ties keep first appearance
    return {h: groups[h] for h in order}


def tally(path: Path, prompts: Collection[str]) -> list[PairResult]:
    """Run the frozen checker on the development entries and count passes per (prompt, model).

    `prompts` are the development points' prompts (see development_prompts); entries of any other
    point are ignored. Raises ValueError for a model that is not a candidate, or a pair whose
    entries disagree on the weights digest, provider, options or think setting.
    """
    letters = {tag: letter for letter, tag in CANDIDATES.items()}
    groups = prompt_groups(development_entries(path, prompts))
    counts: dict[tuple[str, str], list[int]] = {}
    seen: dict[tuple[str, str], set[str]] = {}
    for system_hash, entries in groups.items():
        for entry in entries:
            request, response = entry["request"], entry["response"]
            if request["model"] not in letters:
                raise ValueError(f"Model {request['model']!r} is not one of the candidates.")
            pair = (system_hash, request["model"])
            evidence = json.loads(request["prompt"][len(USER_PREFIX) :])
            verdict = checker.check(response["text"], evidence, response["finish_reason"])
            count = counts.setdefault(pair, [0, 0])
            count[0] += 1
            count[1] += verdict.accepted
            settings = json.dumps(
                [response["digest"], request["provider"], request["options"], request["think"]],
                sort_keys=True,
            )
            seen.setdefault(pair, set()).add(settings)
    numbers = {h: k for k, h in enumerate(groups, start=1)}
    results = []
    for (system_hash, model), (n, passed) in counts.items():
        if len(seen[(system_hash, model)]) != 1:
            raise ValueError(f"Entries of {model} under one prompt disagree on digest or settings.")
        digest, provider, options, think = json.loads(next(iter(seen[(system_hash, model)])))
        results.append(
            PairResult(
                group=numbers[system_hash],
                system_hash=system_hash,
                letter=letters[model],
                model=model,
                n=n,
                passed=passed,
                provider=provider,
                digest=digest,
                options=options,
                think=think,
            )
        )
    return sorted(results, key=lambda r: (r.group, r.letter))


def choose(results: list[PairResult], expected_n: int = DEV_POINTS) -> PairResult:
    """The pair with the most passes; a tie goes to the later prompt.

    Raises ValueError if a pair does not have exactly expected_n narratives, if a prompt lacks one
    of the candidate models, or if two models tie under the same (latest) prompt.
    """
    if not results:
        raise ValueError("No results to choose from.")
    for result in results:
        if result.n != expected_n:
            raise ValueError(
                f"Group {result.group}, model {result.letter}: {result.n} narratives, "
                f"expected {expected_n}."
            )
    for group in {r.group for r in results}:
        if {r.letter for r in results if r.group == group} != set(CANDIDATES):
            raise ValueError(f"Group {group} does not have all candidate models.")
    best = max(r.passed for r in results)
    tied = [r for r in results if r.passed == best]
    latest = max(r.group for r in tied)
    final = [r for r in tied if r.group == latest]
    if len(final) > 1:
        letters = ", ".join(r.letter for r in final)
        raise ValueError(f"Models {letters} tie under the same prompt; the rule does not decide.")
    return final[0]


def config_for(result: PairResult) -> NarrativeConfig:
    """The narrative config for a chosen pair.

    Raises ValueError if the chosen prompt is not the one in prompt.py now (it must be restored
    first), or if the entries were made with other generation options than the fixed ones.
    """
    if result.system_hash != prompt_sha256():
        raise ValueError(
            "The chosen prompt is not the one in prompt.py: restore its system text from the "
            "cache first."
        )
    if result.options != dict(GENERATION_OPTIONS) or result.think != THINK:
        raise ValueError("The entries were made with other options than candidates.py fixes.")
    return NarrativeConfig(
        provider=result.provider,
        model=result.model,
        digest=result.digest,
        options=dict(result.options),
        think=result.think,
        prompt_version=PROMPT_VERSION,
        prompt_sha256=prompt_sha256(),
        selected_on=SELECTED_ON,
    )


def table(results: list[PairResult]) -> str:
    """Passes out of n for each prompt group and model, as plain text."""
    lines = ["prompt group  model  passed / n   system-text hash"]
    for r in results:
        lines.append(
            f"{r.group:^12}  {r.letter:^5}  {r.passed:>6} / {r.n:<3}  {r.system_hash[:12]}"
        )
    return "\n".join(lines)


def generation_order(config: NarrativeConfig) -> list[str]:
    """The three candidate tags, the chosen (primary) model first, the others in letter order."""
    others = [tag for tag in CANDIDATES.values() if tag != config.model]
    if len(others) != len(CANDIDATES) - 1:
        raise ValueError(f"The chosen model {config.model!r} is not one of the candidates.")
    return [config.model, *others]


def known_digests(results: list[PairResult]) -> dict[str, set[str]]:
    """The weights digests each candidate was run with on the development set."""
    out: dict[str, set[str]] = {}
    for r in results:
        out.setdefault(r.model, set()).add(r.digest)
    return out
