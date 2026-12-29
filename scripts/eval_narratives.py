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
from telltale.narrative import evaluation as ev
from telltale.narrative.candidates import CANDIDATES, GENERATION_OPTIONS, THINK
from telltale.narrative.generate import narrate_points
from telltale.narrative.inputs import ValidationSource
from telltale.narrative.llm import CachedClient, ResponseCache
from telltale.narrative.narrative_config import read_narrative_config
from telltale.narrative.prompt import build_request, prompt_sha256
from telltale.narrative.selection import generation_order, known_digests, prompts_of, tally

LETTERS = {tag: letter for letter, tag in CANDIDATES.items()}
SAMPLE_PATH = PROJECT_ROOT / "reports" / "narrative_label_sample.json"
KEY_PATH = PROJECT_ROOT / "reports" / "narrative_label_key.json"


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=LLM_CACHE_EVAL_DIR / NARRATIVE_CACHE_FILE)
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "narrative.json")
    parser.add_argument("--draw-sample", action="store_true", help="write the blind label sample")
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
