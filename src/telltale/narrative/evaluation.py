"""Narrative consistency evaluation: metrics, the blind label sample, labels and the two verdicts.

Pure functions over the narratives of one model on the evaluation set. The rules are the ones fixed
in docs/plans/28-12-2026_plan_narratives.md (section 5, plan versions 6 to 10); nothing here chooses
a model, a prompt or a checker rule.

What is computed from the cache and the frozen checker alone: the raw violation rate (with a Wilson
and a cluster-bootstrap interval), the counts per rule, the fallback share, the blind sample. What
needs Ganesh's labels: false-rejection, false-accept and catch rates, and the verdicts.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from telltale.narrative import checker
from telltale.narrative.llm import LlmResponse
from telltale.narrative.points import Point

SEED = 2026
SAMPLE_PER_ARM = 20
RUBRIC_VERSION = 3
LABELS = ("consistent", "inconsistent", "unsure")
MIN_INCONSISTENT_FOR_CATCH = 10
H42_MIN_RAW_RATE = 0.05
H42_MIN_CATCH_RATE = 0.90
Z95 = 1.959964


@dataclass(frozen=True)
class Item:
    """One narrative of the model under evaluation, with the frozen checker's verdict."""

    point_id: str
    kind: str  # "rul" or "anomaly"
    cluster: str  # engine id or SKAB file id: points of one cluster are correlated
    text: str
    evidence: dict[str, Any]
    accepted: bool
    rule_ids: tuple[str, ...]
    finish_reason: str
    cache_key: str
    unchecked_direction: int = 0
    unchecked_statistic: int = 0


def build_items(
    points: Sequence[Point],
    evidence: Mapping[Point, Mapping[str, Any]],
    responses: Mapping[Point, LlmResponse],
    keys: Mapping[Point, str],
) -> list[Item]:
    """Run the frozen checker on each point's narrative. Order follows `points`."""
    items = []
    for point in points:
        ev, response = dict(evidence[point]), responses[point]
        verdict = checker.check(response.text, ev, response.finish_reason)
        items.append(
            Item(
                point_id=point.point_id,
                kind=point.kind,
                cluster=f"{point.kind}/{point.group}",
                text=response.text,
                evidence=ev,
                accepted=verdict.accepted,
                rule_ids=tuple(verdict.rule_ids),
                finish_reason=response.finish_reason,
                cache_key=keys[point],
                unchecked_direction=verdict.unchecked_direction,
                unchecked_statistic=verdict.unchecked_statistic,
            )
        )
    return items


# --- shares and intervals ---------------------------------------------------------------------


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes of n; (0, 1) when n is 0."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def cluster_bootstrap_rate(
    items: Sequence[Item], seed: int = SEED, n_boot: int = 2000, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile interval for the rejected share, resampling engines and files with replacement."""
    clusters: dict[str, list[bool]] = {}
    for item in items:
        clusters.setdefault(item.cluster, []).append(not item.accepted)
    if not clusters:
        return (0.0, 1.0)
    names = sorted(clusters)
    rejected = np.array([sum(clusters[c]) for c in names], dtype=float)
    sizes = np.array([len(clusters[c]) for c in names], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(n_boot, len(names)))
    rates = rejected[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    lo, hi = np.quantile(rates, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


@dataclass(frozen=True)
class Share:
    k: int
    n: int
    low: float
    high: float

    @property
    def value(self) -> float:
        return self.k / self.n if self.n else float("nan")


def share(k: int, n: int) -> Share:
    low, high = wilson(k, n)
    return Share(k, n, low, high)


# --- metrics that need no labels --------------------------------------------------------------


def violation_rate(items: Sequence[Item]) -> Share:
    """Share of narratives with at least one checker violation (the raw violation rate)."""
    return share(sum(not i.accepted for i in items), len(items))


def by_kind(items: Sequence[Item]) -> dict[str, Share]:
    """Raw violation rate per kind of point, then in total."""
    out = {k: violation_rate([i for i in items if i.kind == k]) for k in ("rul", "anomaly")}
    out["all"] = violation_rate(items)
    return out


def rule_counts(items: Sequence[Item]) -> dict[str, int]:
    """Narratives with each rule (one narrative can have several), in the checker's rule order."""
    counts = Counter(rule for i in items for rule in i.rule_ids)
    return {rule: counts[rule] for rule in checker.RULE_IDS}


def unchecked_counts(items: Sequence[Item]) -> tuple[int, int]:
    """Sentences the direction and statistic rules could not check."""
    return (sum(i.unchecked_direction for i in items), sum(i.unchecked_statistic for i in items))


# --- the blind sample -------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleEntry:
    sample_id: str
    item: Item


def draw_sample(
    items: Sequence[Item], seed: int = SEED, per_arm: int = SAMPLE_PER_ARM
) -> list[SampleEntry]:
    """Up to `per_arm` rejected and up to `per_arm` accepted narratives, uniformly, in random order.

    All rejected narratives are taken when there are fewer than `per_arm`. The order is shuffled
    with the same seed, so it does not reveal the verdict, and the ids (n01, n02, ...) follow it.
    """
    rng = random.Random(seed)
    rejected = sorted((i for i in items if not i.accepted), key=lambda i: i.point_id)
    accepted = sorted((i for i in items if i.accepted), key=lambda i: i.point_id)
    chosen = rng.sample(rejected, min(per_arm, len(rejected)))
    chosen += rng.sample(accepted, min(per_arm, len(accepted)))
    rng.shuffle(chosen)
    width = max(2, len(str(len(chosen))))
    return [SampleEntry(f"n{k:0{width}d}", item) for k, item in enumerate(chosen, start=1)]


def sample_document(sample: Sequence[SampleEntry]) -> dict[str, Any]:
    """The file Ganesh opens: an id, the evidence and the narrative; no verdict of any kind."""
    return {
        "rubric_version": RUBRIC_VERSION,
        "items": [
            {"id": e.sample_id, "evidence": e.item.evidence, "narrative": e.item.text}
            for e in sample
        ],
    }


def key_document(sample: Sequence[SampleEntry]) -> dict[str, Any]:
    """The key, read only by the report step after the labels exist: id to cache key and verdict."""
    return {
        "items": [
            {
                "id": e.sample_id,
                "point_id": e.item.point_id,
                "cache_key": e.item.cache_key,
                "accepted": e.item.accepted,
                "rule_ids": list(e.item.rule_ids),
            }
            for e in sample
        ]
    }


def write_json_exclusive(path: Path, document: Mapping[str, Any]) -> None:
    """Write JSON with LF endings; raise FileExistsError if the file exists."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(document, indent=2, ensure_ascii=False) + "\n")


# --- labels (Ganesh's file; read only) --------------------------------------------------------


def read_labels(path: Path, sample_ids: Sequence[str]) -> dict[str, dict[str, str]]:
    """Ganesh's labels: {"labels": {id: {"label": ..., "note": ...}}}.

    Raises ValueError unless every sample id has exactly one label from LABELS, an `unsure` label
    has a note, and there is no id outside the sample. The file is never written by this code.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    labels = data.get("labels") if isinstance(data, dict) else None
    if not isinstance(labels, dict):
        raise ValueError('The label file must be {"labels": {id: {"label": ..., "note": ...}}}.')
    missing = sorted(set(sample_ids) - set(labels))
    extra = sorted(set(labels) - set(sample_ids))
    if missing or extra:
        raise ValueError(f"Labels do not cover the sample: missing {missing}, unknown {extra}.")
    out = {}
    for sample_id in sample_ids:
        entry = labels[sample_id]
        label = entry.get("label") if isinstance(entry, dict) else None
        if label not in LABELS:
            raise ValueError(f"{sample_id}: label must be one of {LABELS}, got {label!r}.")
        note = str(entry.get("note", "")).strip()
        if label == "unsure" and not note:
            raise ValueError(f"{sample_id}: an unsure label needs a note.")
        out[sample_id] = {"label": label, "note": note}
    return out


@dataclass(frozen=True)
class LabelMetrics:
    n_rejected: int  # sampled rejected narratives
    n_accepted: int
    unsure: int  # labelled unsure; excluded from every rate below
    false_rejection: Share  # labelled consistent, among the labelled rejected
    false_accept: Share  # labelled inconsistent, among the labelled accepted
    catch: Share  # rejected, among all labelled inconsistent
    inconsistent: int  # labelled inconsistent in the whole sample
    accepted_inconsistent: int
    accepted_labelled: int  # accepted narratives labelled consistent or inconsistent


def label_metrics(key: Mapping[str, Any], labels: Mapping[str, Mapping[str, str]]) -> LabelMetrics:
    """False-rejection, false-accept and catch rates from the key and labels (unsure excluded)."""
    rows = [(e["accepted"], labels[e["id"]]["label"]) for e in key["items"]]
    rej = [label for accepted, label in rows if not accepted and label != "unsure"]
    acc = [label for accepted, label in rows if accepted and label != "unsure"]
    inconsistent = [(accepted, label) for accepted, label in rows if label == "inconsistent"]
    return LabelMetrics(
        n_rejected=sum(not accepted for accepted, _ in rows),
        n_accepted=sum(accepted for accepted, _ in rows),
        unsure=sum(label == "unsure" for _, label in rows),
        false_rejection=share(sum(label == "consistent" for label in rej), len(rej)),
        false_accept=share(sum(label == "inconsistent" for label in acc), len(acc)),
        catch=share(sum(not accepted for accepted, _ in inconsistent), len(inconsistent)),
        inconsistent=len(inconsistent),
        accepted_inconsistent=sum(label == "inconsistent" for label in acc),
        accepted_labelled=len(acc),
    )


# --- the two verdicts, by the rules written in the plan before any run ------------------------


def h42_verdict(raw_violation_rate: float, metrics: LabelMetrics) -> str:
    """H4.2: supported / inconclusive / not supported, by the rule fixed in the plan.

    (a) the raw violation rate is at least 5%; (b) of the narratives labelled inconsistent, the
    checker rejected at least 90%, and (b) counts only if at least 10 were labelled inconsistent.
    """
    if raw_violation_rate < H42_MIN_RAW_RATE:
        return "not supported: the narrator did not misstate often enough to need the checker"
    if metrics.inconsistent < MIN_INCONSISTENT_FOR_CATCH:
        return "inconclusive: fewer than 10 narratives were labelled inconsistent"
    if metrics.catch.value >= H42_MIN_CATCH_RATE:
        return "supported"
    return "not supported: the checker caught fewer than 90% of the inconsistent narratives"


def exit_verdict(
    items: Sequence[Item], template_passes: Sequence[bool], metrics: LabelMetrics
) -> str:
    """The narrative half of the Stage 4 exit: PASS or FAIL, by the rule fixed in the plan.

    PASS if every published narrative passes the checker (an accepted text, or the fallback
    template for a rejected one) and none of the sampled accepted narratives is labelled
    inconsistent. `template_passes` has one entry per rejected narrative: did its template pass.
    """
    rejected = [i for i in items if not i.accepted]
    if len(template_passes) != len(rejected):
        raise ValueError("One template check is needed per rejected narrative.")
    if not all(template_passes):
        return "FAIL: a fallback template does not pass the checker"
    if metrics.accepted_inconsistent > 0:
        return "FAIL: the checker accepted a narrative labelled inconsistent"
    return "PASS"


# --- corrections and a second rater -----------------------------------------------------------


def read_corrections(
    path: Path, labels: Mapping[str, Mapping[str, str]]
) -> dict[str, dict[str, str]]:
    """The original labels with Ganesh's corrections applied; the original is not changed.

    The file is {"corrections": {id: {"was": old label or "any", "label": ..., "note": ...,
    "reason": ...}}}. Raises ValueError for an unknown id, a `was` that does not match the original
    label, an invalid label, an `unsure` without a note, or a missing reason.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    corrections = data.get("corrections") if isinstance(data, dict) else None
    if not isinstance(corrections, dict):
        raise ValueError('The corrections file must be {"corrections": {id: {...}}}.')
    out = {sid: dict(entry) for sid, entry in labels.items()}
    for sid, c in corrections.items():
        if sid not in labels:
            raise ValueError(f"{sid}: not in the labels.")
        if c.get("was") != "any" and c.get("was") != labels[sid]["label"]:
            raise ValueError(
                f"{sid}: the correction says the old label was {c.get('was')!r}, "
                f"the original is {labels[sid]['label']!r}."
            )
        if c.get("label") not in LABELS:
            raise ValueError(f"{sid}: label must be one of {LABELS}, got {c.get('label')!r}.")
        note = str(c.get("note", "")).strip()
        if c["label"] == "unsure" and not note:
            raise ValueError(f"{sid}: an unsure label needs a note.")
        if not str(c.get("reason", "")).strip():
            raise ValueError(f"{sid}: a correction needs a reason.")
        out[sid] = {"label": c["label"], "note": note}
    return out


@dataclass(frozen=True)
class Agreement:
    n: int
    agree: int
    kappa: float  # Cohen's kappa over the three labels; nan if chance agreement is 1
    disagreements: tuple[tuple[str, str, str], ...]  # (id, first rater, second rater)


def agreement(
    first: Mapping[str, Mapping[str, str]], second: Mapping[str, Mapping[str, str]]
) -> Agreement:
    """Exact-label agreement between two raters over the same ids, with Cohen's kappa."""
    ids = sorted(first)
    if set(ids) != set(second):
        raise ValueError("The two raters did not label the same ids.")
    a = [first[i]["label"] for i in ids]
    b = [second[i]["label"] for i in ids]
    n = len(ids)
    agree = sum(x == y for x, y in zip(a, b, strict=True))
    chance = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in LABELS)
    kappa = float("nan") if chance == 1 else (agree / n - chance) / (1 - chance)
    diff = tuple((i, x, y) for i, x, y in zip(ids, a, b, strict=True) if x != y)
    return Agreement(n, agree, kappa, diff)
