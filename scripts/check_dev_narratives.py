"""Run the frozen narrative checker over the cached development narratives and count by rule.

Usage:
    uv run python scripts/check_dev_narratives.py [--cache llm_cache/eval/narratives.jsonl]

Reads the cache and, to tell the 45 development points from the evaluation ones, rebuilds the
evidence of the points (validation files only; no Ollama, no test file). Only development
narratives are read; evaluation entries are never checked here. For each cached response it takes
the evidence from the prompt, runs telltale.narrative.checker, and prints: rejected and accepted,
the number of narratives with each rule, the same by model and kind of point, how many sentences the
direction and statistic rules could and could not check, and the SHA-256 of checker.py (the
frozen file). The cache can hold several prompt versions; the counts are printed once per hash of
the stored system text, earliest prompt first (by generation time), and the current prompt is
marked.
It chooses nothing and writes nothing. Counts printed are unreproduced until you rerun this
and get the same numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Collection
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
from telltale.narrative import checker
from telltale.narrative.candidates import CANDIDATES
from telltale.narrative.inputs import ValidationSource
from telltale.narrative.prompt import PROMPT_VERSION, USER_PREFIX, prompt_sha256
from telltale.narrative.selection import (
    development_entries,
    development_prompts,
    prompt_groups,
)

LETTERS = {tag: letter for letter, tag in CANDIDATES.items()}


def read_groups(
    path: Path, prompts: Collection[str]
) -> dict[str, list[tuple[str, str, str, checker.Verdict]]]:
    """The development entries grouped by prompt version, earliest prompt first.

    `prompts` are the development points' prompts; other entries are the evaluation set and are
    never read. Each row is (model letter, kind, text, verdict).
    """
    groups: dict[str, list[tuple[str, str, str, checker.Verdict]]] = {}
    for version, entries in prompt_groups(development_entries(path, prompts)).items():
        for entry in entries:
            request, response = entry["request"], entry["response"]
            evidence = json.loads(request["prompt"][len(USER_PREFIX) :])
            verdict = checker.check(response["text"], evidence, response["finish_reason"])
            letter = LETTERS.get(request["model"], request["model"])
            groups.setdefault(version, []).append(
                (letter, evidence["kind"], response["text"], verdict)
            )
    return groups


def sentences_with(text: str) -> tuple[int, int]:
    """(sentences with a direction word, sentences with a statistic phrase)."""
    direction = statistic = 0
    for start, end in checker.sentence_spans(text):
        sentence = text[start:end]
        direction += bool(checker.UP_WORDS.search(sentence) or checker.DOWN_WORDS.search(sentence))
        statistic += bool(
            checker.GAP_PHRASE.search(sentence)
            or any(pattern.search(sentence) for pattern, _ in checker.STATISTIC_PHRASES)
        )
    return direction, statistic


def report(
    rows: list[tuple[str, str, str, checker.Verdict]], cache_name: str, by_model: bool = False
) -> None:
    """Print the counts of one group of narratives.

    The per-model table is off by default: during round 2 it is shown only at the selection step
    (TAT-93), so that no checker or prompt choice is made while looking at it.
    """
    print(f"{len(rows)} narratives in {cache_name}")
    print(
        f"rejected {sum(not v.accepted for *_, v in rows)}, "
        f"accepted {sum(v.accepted for *_, v in rows)}"
    )
    totals = Counter(rule for *_, v in rows for rule in v.rule_ids)
    print("narratives with each rule (one narrative can have several):")
    for rule in checker.RULE_IDS:
        print(f"  {rule:12} {totals[rule]}")
    for kind in ("rul", "anomaly"):
        sub = [v for _, k, _, v in rows if k == kind]
        if sub:
            per_rule = Counter(rule for v in sub for rule in v.rule_ids)
            rejected = sum(not v.accepted for v in sub)
            print(f"{kind:8} {rejected:2}/{len(sub)} rejected  {dict(per_rule)}")
    if by_model:
        print("by model and kind (rejected / narratives, narratives with each rule):")
        for letter in sorted({r[0] for r in rows}):
            for kind in ("rul", "anomaly"):
                sub = [v for m, k, _, v in rows if m == letter and k == kind]
                if not sub:
                    continue
                per_rule = Counter(rule for v in sub for rule in v.rule_ids)
                rejected = sum(not v.accepted for v in sub)
                print(f"  {letter} {kind:8} {rejected:2}/{len(sub)}  {dict(per_rule)}")
    direction = sum(sentences_with(text)[0] for _, _, text, _ in rows)
    statistic = sum(sentences_with(text)[1] for _, _, text, _ in rows)
    not_direction = sum(v.unchecked_direction for *_, v in rows)
    not_statistic = sum(v.unchecked_statistic for *_, v in rows)
    print(
        f"direction rule: {direction - not_direction} of {direction} sentences with a direction "
        f"word checked; statistic rule: {statistic - not_statistic} of {statistic} checked"
    )


def main(argv: list[str] | None = None, prompts: Collection[str] | None = None) -> int:
    """Print the counts; `prompts` (the development points' prompts) default to the real ones."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=LLM_CACHE_EVAL_DIR / NARRATIVE_CACHE_FILE)
    parser.add_argument("--by-model", action="store_true", help="also print the per-model table")
    args = parser.parse_args(argv)
    if prompts is None:
        source = ValidationSource(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR, CMAPSS_RAW_DIR, SKAB_RAW_DIR)
        prompts = development_prompts(source)
    groups = read_groups(args.cache, prompts)
    digest = hashlib.sha256(Path(checker.__file__).read_bytes().replace(b"\r\n", b"\n"))
    print(f"checker.py sha256 {digest.hexdigest()}")
    for number, (version, rows) in enumerate(groups.items(), start=1):
        current = " (the prompt in prompt.py now)" if version == PROMPT_VERSION else ""
        digest = prompt_sha256(version)[:12]
        print(f"\n== prompt group {number}: {version}, prompt hash {digest}{current} ==")
        report(rows, args.cache.name, args.by_model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
