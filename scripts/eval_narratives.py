"""Evaluate the narratives of the evaluation set from the cache (replay only: no Ollama).

Usage:
    uv run python scripts/eval_narratives.py [--draw-sample]

Rebuilds the evidence of the 140 evaluation points, looks every narrative up in
llm_cache/eval/narratives.jsonl (a miss is an error), runs the frozen checker and prints, for the
primary model (the one in configs/narrative.json) and then for the two others as secondary context:
the raw violation rate per kind with its Wilson and cluster-bootstrap intervals, the narratives
with each rule, the sentences the direction and statistic rules could not check, and the fallback
share. Only the primary model's narratives are ever sampled or used for H4.2 and the exit (plan
version 10).

--show-labels reads Ganesh's labels (data/labels/narratives_validation.json), his corrections
(data/labels/narratives_validation_corrections.json) and, if given, a second rater's labels, and
prints the label metrics and the two verdicts for the corrected labels (primary) and the original
labels (secondary). It writes nothing. The report file is a later step.

--print-report builds the report text from the same inputs and prints it. --write-report does the
same, logs an MLflow run (parameters, metrics, data version, git commit) and then writes
reports/stage4_validation_narratives.md, which it refuses to overwrite. The second rater's labels
default to data/labels/narratives_validation_rater2.json.

--draw-sample draws the blind sample (seed 2026: up to 20 rejected and 20 accepted narratives of the
primary model) and writes reports/narrative_label_sample.json (id, evidence, narrative; no verdict)
and reports/narrative_label_key.json (read only after the labels exist). It refuses to overwrite
either file. Run it only after Ganesh has confirmed the final rubric. The labels go in
data/labels/narratives_validation.json, written by Ganesh only. Reads the model folder, the FD001
training file and SKAB validation files; no test file. Numbers printed are unreproduced until
Ganesh reruns this.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from telltale.config import (
    CMAPSS_RAW_DIR,
    CONFIGS_DIR,
    LLM_CACHE_EVAL_DIR,
    MODELS_DIR,
    NARRATIVE_CACHE_FILE,
    PROJECT_ROOT,
    SKAB_RAW_DIR,
    SPLITS_DIR,
)
from telltale.eval.tracking import tracked_run
from telltale.narrative import checker
from telltale.narrative import evaluation as ev
from telltale.narrative.candidates import CANDIDATES, GENERATION_OPTIONS, THINK
from telltale.narrative.generate import narrate_points
from telltale.narrative.inputs import ValidationSource
from telltale.narrative.llm import CachedClient, ResponseCache
from telltale.narrative.narrative_config import read_narrative_config
from telltale.narrative.prompt import build_request, prompt_sha256
from telltale.narrative.report import build_report
from telltale.narrative.selection import generation_order, known_digests, prompts_of, tally
from telltale.narrative.template import template

LETTERS = {tag: letter for letter, tag in CANDIDATES.items()}
SAMPLE_PATH = PROJECT_ROOT / "reports" / "narrative_label_sample.json"
KEY_PATH = PROJECT_ROOT / "reports" / "narrative_label_key.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "stage4_validation_narratives.md"
RATER2_PATH = PROJECT_ROOT / "data" / "labels" / "narratives_validation_rater2.json"
EXPERIMENT = "stage4-narratives"
LABELS_PATH = PROJECT_ROOT / "data" / "labels" / "narratives_validation.json"
CORRECTIONS_PATH = PROJECT_ROOT / "data" / "labels" / "narratives_validation_corrections.json"


def print_model(label: str, items: list[ev.Item]) -> None:
    """Print the metrics that need no labels for one model."""
    print(f"\n== {label} ({len(items)} narratives) ==")
    for kind, s in ev.by_kind(items).items():
        print(
            f"  raw violation rate, {kind:7}: {s.k}/{s.n} = {s.value:.3f}"
            f"  Wilson [{s.low:.3f}, {s.high:.3f}]"
        )
    low, high = ev.cluster_bootstrap_rate(items)
    print(f"  cluster bootstrap (engines and files, seed {ev.SEED}), all: [{low:.3f}, {high:.3f}]")
    print(
        "  narratives with each rule: "
        + ", ".join(f"{r} {n}" for r, n in ev.rule_counts(items).items())
    )
    d, s_ = ev.unchecked_counts(items)
    print(f"  sentences not checkable: direction {d}, statistic {s_}")
    n_rej = sum(not i.accepted for i in items)
    print(f"  fallback share (rejected, would show the template): {n_rej}/{len(items)}")
    cut = sum(i.finish_reason != "stop" for i in items)
    print(f"  cut off (finish reason not stop): {cut}")


def print_label_results(title: str, items: list[ev.Item], key: dict, labels: dict) -> None:
    """Label metrics and the two verdicts for one set of labels (primary model only)."""
    m = ev.label_metrics(key, labels)
    rate = ev.violation_rate(items).value
    template_passes = [
        checker.check(template(i.evidence), i.evidence).accepted for i in items if not i.accepted
    ]

    def line(name: str, sh: ev.Share) -> str:
        return f"  {name}: {sh.k}/{sh.n} = {sh.value:.3f}  Wilson [{sh.low:.3f}, {sh.high:.3f}]"

    print(f"\n== {title} ==")
    print(f"  sample: {m.n_rejected} rejected, {m.n_accepted} accepted; unsure {m.unsure}")
    print(line("false rejection (consistent among labelled rejected)", m.false_rejection))
    print(line("false accept (inconsistent among labelled accepted)", m.false_accept))
    print(line("catch rate (rejected among labelled inconsistent)", m.catch))
    print(
        f"  labelled inconsistent in all: {m.inconsistent}; "
        f"accepted labelled: {m.accepted_labelled}"
    )
    print(f"  H4.2: {ev.h42_verdict(rate, m)}")
    print(f"  narrative half of the exit: {ev.exit_verdict(items, template_passes, m)}")


def show_labels(items: list[ev.Item], rater2: Path | None) -> int:
    """Print the label results; the primary set is the corrected labels."""
    key = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    ids = [e["id"] for e in key["items"]]
    original = ev.read_labels(LABELS_PATH, ids)
    corrected = ev.read_corrections(CORRECTIONS_PATH, original)
    changed = [i for i in ids if corrected[i] != original[i]]
    print(f"\ncorrections applied to {len(changed)} labels: {', '.join(changed)}")
    print_label_results("PRIMARY: corrected labels", items, key, corrected)
    print_label_results("SECONDARY: original labels (fcc1a55)", items, key, original)
    if rater2 is None:
        print("\nsecond rater: no file given; its 31/40 is not reproducible from the repo")
        return 0
    other = ev.read_labels(rater2, ids)
    a = ev.agreement(original, other)
    print(f"\nsecond rater vs original labels: {a.agree}/{a.n} agree, kappa {a.kappa:.2f}")
    print(
        "  disagreeing ids (original, second): "
        + ", ".join(f"{i} ({x}, {y})" for i, x, y in a.disagreements)
    )
    return 0


def report_inputs(config, by_model: dict, rater2: Path):
    """Everything build_report needs, computed from the cache and the label files."""
    primary = by_model[config.model]
    key = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    ids = [e["id"] for e in key["items"]]
    original = ev.read_labels(LABELS_PATH, ids)
    corrected = ev.read_corrections(CORRECTIONS_PATH, original)
    corrections = json.loads(CORRECTIONS_PATH.read_text(encoding="utf-8"))["corrections"]
    rater2_doc = json.loads(rater2.read_text(encoding="utf-8"))
    rater2_labels = ev.read_labels(rater2, ids)
    passes = [
        checker.check(template(i.evidence), i.evidence).accepted for i in primary if not i.accepted
    ]
    rejected = sorted((i for i in primary if not i.accepted), key=lambda i: i.point_id)
    examples, shown = [], set()
    for rule in checker.RULE_IDS:
        first = next((i for i in rejected if rule in i.rule_ids and i.point_id not in shown), None)
        if first is not None:
            shown.add(first.point_id)
            examples.append((first.point_id, ", ".join(first.rule_ids), first.text.strip()))
    by_kind = {
        k: next(i for i in sorted(primary, key=lambda i: i.point_id) if i.kind == k)
        for k in ("rul", "anomaly")
    }
    templates = [(i.point_id, template(i.evidence)) for i in by_kind.values()]
    sha = hashlib.sha256(Path(checker.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    text = build_report(
        config=config,
        checker_sha256=sha,
        items_by_model=by_model,
        letters=LETTERS,
        key=key,
        original=original,
        corrected=corrected,
        corrections=corrections,
        rater2=rater2_labels,
        rater2_info=rater2_doc,
        template_passes=passes,
        examples=examples,
        template_examples=templates,
    )
    metrics = {}
    for name, labels in (("corrected", corrected), ("original", original)):
        m = ev.label_metrics(key, labels)
        metrics.update(
            {
                f"false_rejection_{name}": m.false_rejection.value,
                f"false_accept_{name}": m.false_accept.value,
                f"catch_rate_{name}": m.catch.value,
                f"n_inconsistent_{name}": float(m.inconsistent),
                f"n_unsure_{name}": float(m.unsure),
            }
        )
    for kind, sh in ev.by_kind(primary).items():
        metrics[f"raw_violation_rate_{kind}"] = sh.value
    metrics["rater2_agreement_original"] = ev.agreement(original, rater2_labels).agree / len(ids)
    return text, metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=LLM_CACHE_EVAL_DIR / NARRATIVE_CACHE_FILE)
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "narrative.json")
    parser.add_argument("--draw-sample", action="store_true", help="write the blind label sample")
    parser.add_argument("--show-labels", action="store_true", help="print the label results")
    parser.add_argument("--rater2", type=Path, default=None, help="second rater's labels file")
    parser.add_argument("--print-report", action="store_true", help="print the report text")
    parser.add_argument("--write-report", action="store_true", help="write the report file")
    args = parser.parse_args(argv)

    config = read_narrative_config(args.config)
    if config.prompt_sha256 != prompt_sha256():
        print("PROBLEM: the prompt in prompt.py is not the one configs/narrative.json pins.")
        return 1
    source = ValidationSource(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR, CMAPSS_RAW_DIR, SKAB_RAW_DIR)
    development, evaluation = source.points()
    evidence = source.evidence(evaluation)
    cache = ResponseCache(args.cache)
    known = known_digests(tally(args.cache, prompts_of(source.evidence(development))))

    by_model: dict[str, list[ev.Item]] = {}
    for tag in generation_order(config):
        digests = {config.digest} if tag == config.model else known.get(tag, set())
        if len(digests) != 1:
            print(f"PROBLEM: {tag} has {len(digests)} development digests; expected one.")
            return 1
        client = CachedClient(None, cache, expected_digest=next(iter(digests)))
        responses = narrate_points(client, tag, evidence)  # a cache miss raises CacheMiss
        keys = {
            p: build_request(evidence[p], tag, GENERATION_OPTIONS, THINK).key() for p in evaluation
        }
        by_model[tag] = ev.build_items(evaluation, evidence, responses, keys)

    primary = by_model[config.model]
    print_model(f"primary: model {LETTERS[config.model]} {config.model}", primary)
    for tag, items in by_model.items():
        if tag != config.model:
            print_model(f"secondary, context only: model {LETTERS[tag]} {tag}", items)

    if args.show_labels:
        return show_labels(primary, args.rater2)

    if args.print_report or args.write_report:
        rater2 = args.rater2 or RATER2_PATH
        text, metrics = report_inputs(config, by_model, rater2)
        if args.print_report and not args.write_report:
            print(text)
            return 0
        if REPORT_PATH.exists():
            print(f"PROBLEM: {REPORT_PATH} exists; a report is written once.")
            return 1
        params = {
            "model": config.model,
            "prompt_version": config.prompt_version,
            "sample_seed": ev.SEED,
            "sample_per_arm": ev.SAMPLE_PER_ARM,
            "rubric_version": ev.RUBRIC_VERSION,
            "n_points": len(primary),
        }
        with tracked_run(
            EXPERIMENT, "validation", params, config_files=[args.config]
        ) as mlflow_run:
            mlflow_run.log_metrics(metrics)
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with REPORT_PATH.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
        print(f"wrote {REPORT_PATH}")
        return 0

    if args.draw_sample:
        sample = ev.draw_sample(primary)
        try:
            ev.write_json_exclusive(SAMPLE_PATH, ev.sample_document(sample))
            ev.write_json_exclusive(KEY_PATH, ev.key_document(sample))
        except FileExistsError as problem:
            print(f"PROBLEM: {problem}; the sample is drawn once.")
            return 1
        n_rej = sum(not e.item.accepted for e in sample)
        print(
            f"\nwrote {SAMPLE_PATH.name} ({len(sample)} narratives: {n_rej} from the rejected, "
            f"{len(sample) - n_rej} from the accepted) and {KEY_PATH.name}"
        )
        print("Open only the sample file. Labels go in data/labels/narratives_validation.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
