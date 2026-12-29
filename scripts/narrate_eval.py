"""Narrate the evaluation set with the frozen prompt and the three candidate models.

Usage (Ollama must be running and the three models pulled; run this only after
configs/narrative.json is committed):
    uv run python scripts/narrate_eval.py [--counts-only] [--cache PATH] [--url URL]

The evaluation set is the 80 FD001 validation cuts of the 16 validation engines that are not in the
development set, and the first 10 selected alarms of each SKAB validation file other than the
development file (see telltale.narrative.points). The point counts are printed before anything is
generated. Prompt v4 and the chosen model are read from configs/narrative.json; the script refuses
if the prompt in prompt.py is not the one the config pins, or if a pulled model's weights digest is
not the one the development run used. Every response goes into llm_cache/eval/narratives.jsonl
(committed); a repeated run reads the cache and calls nothing.

This script prints no narrative text and no checker verdict: the evaluation narratives are not read
before Ganesh labels a blind sample (plan, section 5). Reads the model folder, the FD001 training
file and SKAB validation files. No test file. Sends only the evidence to the local Ollama server.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from telltale.config import (
    CMAPSS_RAW_DIR,
    CONFIGS_DIR,
    LLM_CACHE_EVAL_DIR,
    MODELS_DIR,
    NARRATIVE_CACHE_FILE,
    SKAB_RAW_DIR,
    SPLITS_DIR,
)
from telltale.narrative.candidates import CANDIDATES
from telltale.narrative.generate import narrate_points
from telltale.narrative.inputs import ValidationSource
from telltale.narrative.llm import (
    DEFAULT_URL,
    CachedClient,
    LlmUnavailable,
    OllamaClient,
    ResponseCache,
)
from telltale.narrative.narrative_config import read_narrative_config
from telltale.narrative.points import Point
from telltale.narrative.prompt import PROMPT_VERSION, prompt_sha256
from telltale.narrative.selection import generation_order, known_digests, prompts_of, tally

LETTERS = {tag: letter for letter, tag in CANDIDATES.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--cache", type=Path, default=LLM_CACHE_EVAL_DIR / NARRATIVE_CACHE_FILE)
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / "narrative.json")
    parser.add_argument(
        "--counts-only", action="store_true", help="print the point counts and stop"
    )
    args = parser.parse_args(argv)

    if not args.config.exists():
        print(f"PROBLEM: {args.config} does not exist; choose the model first (TAT-87).")
        return 1
    config = read_narrative_config(args.config)
    if config.prompt_sha256 != prompt_sha256():
        print("PROBLEM: the prompt in prompt.py is not the one configs/narrative.json pins.")
        return 1
    print(f"prompt {PROMPT_VERSION} (as pinned); primary model {config.model}")

    source = ValidationSource(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR, CMAPSS_RAW_DIR, SKAB_RAW_DIR)
    development, evaluation = source.points()
    if set(development) & set(evaluation):
        print("PROBLEM: development and evaluation points overlap.")
        return 1
    n_rul = sum(p.kind == "rul" for p in evaluation)
    files = Counter(p.group for p in evaluation if p.kind == "anomaly")
    print(f"evaluation set: {n_rul} RUL cuts and {sum(files.values())} anomaly alarms")
    print("  anomaly alarms per file: " + ", ".join(f"{f} {n}" for f, n in sorted(files.items())))
    print(f"  ({len(development)} development points are not narrated here)")
    if args.counts_only:
        return 0

    evidence = source.evidence(evaluation)
    known = known_digests(tally(args.cache, prompts_of(source.evidence(development))))
    cache = ResponseCache(args.cache)
    client = OllamaClient(args.url, timeout=300.0)
    for tag in generation_order(config):
        try:
            digest = client.digest(tag)
        except LlmUnavailable as problem:
            print(f"PROBLEM: {problem}\n  (is {tag} pulled? `ollama pull {tag}`)")
            return 1
        expected = {config.digest} if tag == config.model else known.get(tag, set())
        if digest not in expected:
            print(f"PROBLEM: {tag} digest {digest[:12]}... is not the development run's.")
            return 1
        print(f"model {LETTERS[tag]}: {tag}  digest {digest[:12]}...")
        cached = CachedClient(client, cache, expected_digest=digest)
        done: list[tuple[bool, str]] = []

        def note(point: Point, response, done=done) -> None:
            done.append((response.cache_hit, response.finish_reason))

        narrate_points(cached, tag, evidence, note)
        reasons = Counter(reason for _, reason in done)
        print(
            f"  {len(done)} narratives ({sum(hit for hit, _ in done)} from the cache); "
            f"finish reasons {dict(reasons)}; cache now {len(cache)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
