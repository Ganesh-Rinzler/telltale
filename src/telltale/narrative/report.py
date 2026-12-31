# ruff: noqa: E501
"""The text of reports/stage4_validation_narratives.md, built from computed results.

Pure: it takes the narratives, the labels and the settings and returns Markdown. Every number in it
is computed by telltale.narrative.evaluation from the cache, the frozen checker and Ganesh's label
files; none is typed here. Validation data only; no test data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from telltale.narrative import evaluation as ev
from telltale.narrative.narrative_config import NarrativeConfig

STATUS = (
    "Numbers below are computed from `llm_cache/eval/narratives_round2.jsonl`, the frozen checker "
    "and Ganesh's label file. They count as reproduced only after Ganesh reruns "
    "`scripts/eval_narratives.py` and gets the same numbers."
)


def pct(s: ev.Share) -> str:
    """`value [Wilson low, high]` for a share."""
    return f"{s.value:.3f} [{s.low:.3f}, {s.high:.3f}]"


def raw_table(items: Sequence[ev.Item]) -> list[str]:
    rates = ev.by_kind(items)
    lines = [
        "| Kind | Narratives | Rejected (raw violation rate) | Wilson 95% |",
        "| --- | --- | --- | --- |",
    ]
    for kind, s in rates.items():
        lines.append(f"| {kind} | {s.n} | {s.k} ({s.value:.3f}) | [{s.low:.3f}, {s.high:.3f}] |")
    return lines


def rule_line(items: Sequence[ev.Item]) -> str:
    return ", ".join(f"{rule} {n}" for rule, n in ev.rule_counts(items).items())


def label_section(title: str, items, key, labels, template_passes) -> list[str]:
    m = ev.label_metrics(key, labels)
    rate = ev.violation_rate(items)
    return [
        f"### {title}",
        "",
        f"Sample: {m.n_rejected} rejected and {m.n_accepted} accepted narratives; "
        f"{m.unsure} labelled `unsure` (excluded from every rate below).",
        "",
        "| Measure | Count | Share [Wilson 95%] |",
        "| --- | --- | --- |",
        f"| False rejection: labelled consistent, among labelled rejected | "
        f"{m.false_rejection.k}/{m.false_rejection.n} | {pct(m.false_rejection)} |",
        f"| False accept: labelled inconsistent, among labelled accepted | "
        f"{m.false_accept.k}/{m.false_accept.n} | {pct(m.false_accept)} |",
        f"| Catch rate: rejected, among all labelled inconsistent | "
        f"{m.catch.k}/{m.catch.n} | {pct(m.catch)} |",
        "",
        f"Labelled inconsistent in the whole sample: {m.inconsistent}. "
        f"Accepted narratives labelled consistent or inconsistent: {m.accepted_labelled}.",
        "",
        f"- **H4.2:** {ev.h42_verdict(rate.value, m)}.",
        f"- **Narrative half of the Stage 4 exit:** {ev.exit_verdict(items, template_passes, m)}.",
        "",
    ]


def build_report(
    *,
    config: NarrativeConfig,
    checker_sha256: str,
    points_sha256: str,
    items_by_model: Mapping[str, Sequence[ev.Item]],
    letters: Mapping[str, str],
    key: Mapping[str, Any],
    labels: Mapping[str, Mapping[str, str]],
    rater2: Mapping[str, Mapping[str, str]] | None,
    rater2_info: Mapping[str, str] | None,
    template_passes: Sequence[bool],
    examples: Sequence[tuple[str, str, str]],
    template_examples: Sequence[tuple[str, str]],
    tight_strata: Sequence[tuple[int, int, int]],
) -> str:
    """The round-2 report text. `items_by_model` has the primary model first.

    tight_strata: (engine, stratum, allowed cycles) for the strata of the RUL draw with the fewest
    allowed cycles, as computed by the points script's rule; the report states them.
    """
    primary_tag = config.model
    primary = items_by_model[primary_tag]
    n_rul = sum(i.kind == "rul" for i in primary)
    n_rej = sum(not e["accepted"] for e in key["items"])
    n_acc = len(key["items"]) - n_rej
    engines = len({i.cluster for i in primary if i.kind == "rul"})
    files = len({i.cluster for i in primary if i.kind == "anomaly"})
    out: list[str] = [
        "# Stage 4, round 2: narrative consistency, validation data",
        "",
        STATUS,
        "",
        "Validation files only; no test file was read or scored. Hand labels are Ganesh's. "
        "Round 1's report (`reports/stage4_validation_narratives.md`) is unchanged; its code is "
        "reproduced from the tag `stage4-narratives-r1`.",
        "",
        "## What was evaluated",
        "",
        f"- Evaluation set: {n_rul} FD001 validation cuts ({engines} engines) and "
        f"{len(primary) - n_rul} SKAB validation alarms ({files} files), from "
        f"`data/splits/narrative_round2_points.json` (sha256 `{points_sha256[:12]}...`). None is "
        "one of the 45 development points or one of round 1's 140 evaluation points.",
        f"- **The fresh RUL cuts are on the same {engines} engines as round 1's, so they are "
        "correlated with round 1's.** Each is at least 7 cycles from every round-1 cut on its "
        "engine (7, not the 10 first planned: at 10, one stratum of one engine had no allowed "
        "cycle; decisions.md, 2026-12-31). The fresh alarms are in runs (stretches of consecutive "
        "alarmed rows) with no round-1 evaluation alarm, one alarm per run, up to 10 per file.",
        "- RUL strata with the fewest allowed cycles (engine, stratum, allowed cycles): "
        + ", ".join(f"({u}, {j}, {n})" for u, j, n in tight_strata)
        + ".",
        f"- Primary model: {primary_tag} (letter {letters[primary_tag]}), prompt {config.prompt_version} "
        f"(prompt sha256 `{config.prompt_sha256[:12]}...`), weights digest "
        f"`{config.digest[:12]}...`, temperature 0, seed 2026, one draw per point. Chosen on the "
        "development set by the pass rate of the frozen checker (the rule fixed before the run; "
        "decisions.md). The choice of the checker's negated-cause exception (F2) was made on "
        "rubric rule 4 after per-model counts had been seen; the primary model's lead on the "
        "development set partly rests on it (decisions.md, TAT-92).",
        f"- Checker: `src/telltale/narrative/checker.py`, round-2 version, frozen, sha256 "
        f"`{checker_sha256[:12]}...`.",
        "- The blind sample, the H4.2 metrics and the exit use the primary model only. The other two "
        "models are context and were never used for a choice.",
        "",
        "## How the labels were produced",
        "",
        f"- Ganesh labelled {len(key['items'])} narratives of the primary model ({n_rej} drawn "
        f"uniformly from the {ev.violation_rate(primary).k} rejected (all of them if there are "
        f"fewer than {ev.SAMPLE_PER_ARM}), {n_acc} from the accepted, seed {ev.SEED}), blind: his "
        "file showed an id, the evidence and the narrative, with no checker verdict, rule id, "
        "template or source. Labels: `consistent`, `inconsistent`, `unsure` (note required), by the "
        "round-1 rubric, unchanged (rubric version 3 with its final clauses). **The labels are "
        "final when committed: there was no correction round**, and no second rater's view was "
        "used to change a label.",
    ]
    if rater2 is not None and rater2_info is not None:
        out.append(
            f"- A second rater labelled the same {len(key['items'])}. As recorded in its file, the rater is "
            f'"{rater2_info.get("rater", "not recorded")}" and the conditions were: '
            f"{rater2_info.get('conditions', 'not recorded').rstrip('. ')}. Agreement is reported below; "
            "disagreements are reported only."
        )
    else:
        out.append("- No second rater was used.")
    out += [
        "",
        "## Raw consistency of the primary model (no labels needed)",
        "",
        "Share of narratives with at least one checker violation, per kind and in total. "
        "Points inside an engine or a file are correlated; the cluster bootstrap resamples engines "
        "and files.",
        "",
        *raw_table(primary),
        "",
    ]
    low, high = ev.cluster_bootstrap_rate(primary)
    d, s_ = ev.unchecked_counts(primary)
    cut = sum(i.finish_reason != "stop" for i in primary)
    out += [
        f"- Cluster bootstrap (seed {ev.SEED}) for the overall rate: [{low:.3f}, {high:.3f}].",
        f"- Narratives with each rule (one narrative can have several): {rule_line(primary)}.",
        f"- Sentences the rules could not check: direction {d}, statistic {s_}.",
        f"- Fallback share (rejected, the template would be shown): "
        f"{ev.violation_rate(primary).k}/{len(primary)}. Cut off by the length limit: {cut}.",
        "",
        "## Hand labels of the primary model",
        "",
        *label_section("Ganesh's labels", primary, key, labels, template_passes),
        f"With {n_rej} rejected and {n_acc} accepted narratives labelled, the intervals are wide. "
        "Zero misses among 20 accepted narratives would bound the false-accept rate only to about "
        "14% (exact one-sided) or 16.1% (two-sided Wilson).",
        "",
        "H4.2's verdict is decided by its first condition, the raw violation rate against 5%, "
        "before any label is used; the catch rate above is reported but did not enter the verdict.",
        "",
        "### `unsure` labels, verbatim",
        "",
    ]
    unsure = [(sid, c["note"]) for sid, c in labels.items() if c["label"] == "unsure"]
    out += [f"- {sid}: {note}" for sid, note in sorted(unsure)] or ["- none"]
    if rater2 is not None:
        agree = ev.agreement(labels, rater2)
        out += [
            "",
            "## Second rater",
            "",
            f"Exact-label agreement with Ganesh's labels {agree.agree}/{agree.n}, Cohen's kappa "
            f"{agree.kappa:.2f}. Disagreements are reported only; no label was changed.",
            "",
            "| Id | Ganesh | Second rater |",
            "| --- | --- | --- |",
            *[f"| {i} | {x} | {y} |" for i, x, y in agree.disagreements],
        ]
    out += [
        "",
        "## Other models (context only)",
        "",
        "Same checker, same evaluation points. Never sampled for labels, never used for H4.2, the "
        "exit or a choice.",
        "",
        "| Model | Narratives | Rejected (rate) | Rules | Cut off |",
        "| --- | --- | --- | --- | --- |",
    ]
    for tag, items in items_by_model.items():
        if tag == primary_tag:
            continue
        s = ev.violation_rate(items)
        out.append(
            f"| {letters[tag]} {tag} | {s.n} | {s.k} ({s.value:.3f}) | {rule_line(items)} | "
            f"{sum(i.finish_reason != 'stop' for i in items)} |"
        )
    out += [
        "",
        "## Description only: examples",
        "",
        "Rejected narratives of the primary model, one per rule that fired, **shown as rejected "
        "examples; they are never shown by the API**. The checker's rule ids come first.",
        "",
    ]
    for point_id, rules, text in examples:
        out += [f"- `{point_id}` ({rules}): {text}", ""]
    out += [
        "The fallback template for two points (what the API shows when the model's text is rejected):",
        "",
    ]
    for point_id, text in template_examples:
        out += [f"- `{point_id}`: {text}", ""]
    out += [
        "## Limitations",
        "",
        f"- {len(key['items'])} labelled narratives ({n_rej} rejected, {n_acc} accepted): intervals "
        "are wide, and the false-accept and catch rates are estimates from a sample of the "
        "primary model's 140 narratives.",
        "- One labeller (Ganesh); labels final when committed.",
        "- The fresh RUL cuts are on round 1's engines; the fresh alarms are in other runs of "
        "round 1's files. Round 2 is a re-test on partly the same units, not on new ones.",
        "- The checker, the evidence and the prompt were revised after round 1's labelled "
        "narratives were seen; those narratives motivated the changes and are not a test of them. "
        "The checker was developed and its negated-cause exception widened on the development "
        "set only.",
        "- This report does not analyse why the checker missed or wrongly rejected narratives; the "
        "labelled notes are in `data/labels/`.",
        "- Nothing here changes the checker. A rule change after this report is a recorded change "
        "that needs a new sample. This is the last round (plan, decision 6).",
        "- No test data was used.",
    ]
    return "\n".join(out)
