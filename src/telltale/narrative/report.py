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
    "Numbers below are computed from `llm_cache/eval/narratives.jsonl`, the frozen checker and "
    "Ganesh's label files. They count as reproduced only after Ganesh reruns "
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
    items_by_model: Mapping[str, Sequence[ev.Item]],
    letters: Mapping[str, str],
    key: Mapping[str, Any],
    original: Mapping[str, Mapping[str, str]],
    corrected: Mapping[str, Mapping[str, str]],
    corrections: Mapping[str, Mapping[str, str]],
    rater2: Mapping[str, Mapping[str, str]],
    rater2_info: Mapping[str, str],
    template_passes: Sequence[bool],
    examples: Sequence[tuple[str, str, str]],
    template_examples: Sequence[tuple[str, str]],
) -> str:
    """The report text. `items_by_model` has the primary model first."""
    primary_tag = config.model
    primary = items_by_model[primary_tag]
    n_rul = sum(i.kind == "rul" for i in primary)
    agree = ev.agreement(original, rater2)
    to_rater2 = [sid for sid in corrections if corrected[sid]["label"] == rater2[sid]["label"]]
    out: list[str] = [
        "# Stage 4: narrative consistency, validation data",
        "",
        STATUS,
        "",
        "Validation files only; no test file was read or scored. Hand labels are Ganesh's.",
        "",
        "## What was evaluated",
        "",
        f"- Evaluation set: {n_rul} FD001 validation cuts (16 engines) and {len(primary) - n_rul} "
        "SKAB validation alarms (6 files, 10 each), none of them in the 45 development points "
        "on which the prompt and the model were chosen.",
        f"- Primary model: {primary_tag} (letter {letters[primary_tag]}), prompt {config.prompt_version} "
        f"(system-text sha256 `{config.prompt_sha256[:12]}...`), weights digest "
        f"`{config.digest[:12]}...`, temperature 0, seed 2026, one draw per point. Chosen on the "
        "development set by the pass rate of the frozen checker (plan version 9).",
        f"- Checker: `src/telltale/narrative/checker.py`, frozen, sha256 `{checker_sha256[:12]}...`.",
        "- The blind sample, the H4.2 metrics and the exit use the primary model only. The other two "
        "models are context and were never used for a choice.",
        "",
        "## How the labels were produced",
        "",
        "- Ganesh labelled 40 narratives of the primary model (20 drawn uniformly from the "
        f"{ev.violation_rate(primary).k} rejected, 20 from the accepted, seed {ev.SEED}), blind: his "
        "file showed an id, the evidence and the narrative, with no checker verdict, rule id, "
        "template or source. Labels: `consistent`, `inconsistent`, `unsure` (note required), by the "
        "final rubric (plan version 12). These are the **original labels** (commit `fcc1a55`).",
        "- A second rater labelled the same 40 after `fcc1a55`. As recorded in its file, the rater "
        f'is "{rater2_info.get("rater", "not recorded")}" and the conditions were: '
        f"{rater2_info.get('conditions', 'not recorded')} It is **not** independent of the original "
        "labels.",
        f"- After reviewing the disagreements Ganesh corrected {len(corrections)} labels as slips "
        "(table below). The original file is unchanged. **Primary results use the corrected "
        "labels; the original labels are reported as secondary.** This choice was fixed before any "
        "metric was computed from either set.",
        f"- All {len(corrections)} corrections adopt the second rater's label ({len(to_rater2)} of "
        f"{len(corrections)}), so the corrected labels agree with it by construction; that is not a "
        "measure of reliability. Agreement is reported on the original labels only.",
        "",
        "| Id | Original -> corrected | Reason |",
        "| --- | --- | --- |",
    ]
    for sid, c in sorted(corrections.items()):
        out.append(
            f"| {sid} | {original[sid]['label']} -> {corrected[sid]['label']} | {c['reason']} |"
        )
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
        *label_section("Primary: corrected labels", primary, key, corrected, template_passes),
        *label_section(
            "Secondary: original labels (`fcc1a55`)", primary, key, original, template_passes
        ),
        "With 20 narratives per arm the intervals are wide. Zero misses among 20 accepted "
        "narratives would bound the false-accept rate only to about 14% (exact one-sided) or 16.1% "
        "(two-sided Wilson).",
        "",
        "### `unsure` labels (corrected set), verbatim",
        "",
    ]
    unsure = [(sid, c["note"]) for sid, c in corrected.items() if c["label"] == "unsure"]
    out += [f"- {sid}: {note}" for sid, note in sorted(unsure)] or ["- none"]
    out += [
        "",
        "## Second rater (original labels)",
        "",
        f"Exact-label agreement {agree.agree}/{agree.n}, Cohen's kappa {agree.kappa:.2f}. "
        "The second rater saw the original labels, so this overstates independent agreement.",
        "",
        "| Id | Original | Second rater |",
        "| --- | --- | --- |",
        *[f"| {i} | {x} | {y} |" for i, x, y in agree.disagreements],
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
        "- 40 labelled narratives, 20 per arm: intervals are wide, and the false-accept and catch "
        "rates are estimates from a sample of the primary model's 140 narratives.",
        "- One labeller (Ganesh); labels corrected once after a second rater's disagreements; the "
        "second rater was not blind to the original labels.",
        "- This report does not analyse why the checker missed or wrongly rejected narratives; the "
        "labelled notes are in `data/labels/`.",
        "- Development points chose the model and the prompt; evaluation points were generated only "
        "after both were frozen. Points of one engine or file are correlated.",
        "- Nothing here changes the checker. A rule change after this report is a recorded change "
        "that needs a new sample.",
        "- No test data was used.",
    ]
    return "\n".join(out)
