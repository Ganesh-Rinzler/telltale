"""Narrate the development set with the three candidate models and print the results.

Usage (Ollama must be running and the three models pulled):
    uv run python scripts/narrate_dev.py [--show 6] [--cache PATH] [--url URL]
    uv run python scripts/narrate_dev.py --no-llm      # evidence and template only; no Ollama

The development set is the 20 FD001 validation cuts of the 4 smallest validation engine ids and
the selected alarms of the first SKAB validation file that has any (see telltale.narrative.points).
Every response goes into the cache (llm_cache/eval/narratives_round2.jsonl, committed); a repeated run
reads the cache and calls nothing. For --show points spread over the set, the script prints the
evidence, the fallback template and each model's text. No checker verdicts yet: you read them.

Reads the model folder (after its manifest verifies), the FD001 training file and SKAB validation
files. No test file. Sends only the evidence (derived numbers and sensor names) to the local
Ollama server. Texts and times printed are unreproduced until you rerun from the cache.
"""

from __future__ import annotations

import argparse
import json
import sys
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
from telltale.narrative.points import Point, spread
from telltale.narrative.prompt import PROMPT_VERSION, prompt_sha256
from telltale.narrative.template import template


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--cache", type=Path, default=LLM_CACHE_EVAL_DIR / NARRATIVE_CACHE_FILE)
    parser.add_argument("--show", type=int, default=6, help="points printed in full")
    parser.add_argument("--no-llm", action="store_true", help="evidence and template only")
    args = parser.parse_args(argv)

    source = ValidationSource(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR, CMAPSS_RAW_DIR, SKAB_RAW_DIR)
    development, evaluation = source.points()
    n_rul = sum(p.kind == "rul" for p in development)
    print(
        f"development set: {n_rul} RUL cuts and {len(development) - n_rul} anomaly alarms "
        f"({len(evaluation)} points are kept for the evaluation set and not touched here)"
    )
    print(f"prompt {PROMPT_VERSION}, sha256 {prompt_sha256()[:12]}...")
    evidence = source.evidence(development)

    texts: dict[str, dict[Point, object]] = {}
    if not args.no_llm:
        cache = ResponseCache(args.cache)
        client = OllamaClient(args.url, timeout=300.0)
        for letter, tag in CANDIDATES.items():
            try:
                digest = client.digest(tag)
            except LlmUnavailable as problem:
                print(f"PROBLEM: {problem}\n  (is {tag} pulled? `ollama pull {tag}`)")
                return 1
            print(f"model {letter}: {tag}  digest {digest[:12]}...")
            cached = CachedClient(client, cache, expected_digest=digest)
            done = []

            def note(point: Point, response, done=done) -> None:
                done.append(response.cache_hit)

            texts[letter] = narrate_points(cached, tag, evidence, note)  # type: ignore[assignment]
            print(f"  {len(done)} narratives ({sum(done)} from the cache); cache now {len(cache)}")

    rul_shown = spread([p for p in development if p.kind == "rul"], args.show // 2)
    anomaly_shown = spread(
        [p for p in development if p.kind == "anomaly"], args.show - args.show // 2
    )
    for point in [*rul_shown, *anomaly_shown]:
        print(f"\n=== {point.point_id} ===")
        print("evidence:", json.dumps(evidence[point], separators=(", ", ": ")))
        print("template:", template(evidence[point]))
        for letter, by_point in texts.items():
            r = by_point[point]
            print(f"[{letter}] ({r.finish_reason}, {r.seconds:.1f} s) {r.text.strip()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
