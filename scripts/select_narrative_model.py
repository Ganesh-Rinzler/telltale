"""Choose the (prompt version, model) pair on the development set and write configs/narrative.json.

Usage:
    uv run python scripts/select_narrative_model.py [--cache PATH] [--config PATH] [--dry-run]

Reads the cache and, to tell the 45 development points from the evaluation ones, rebuilds the
evidence of the development points (validation files only; no Ollama, no test file). Runs the
frozen checker on every development entry, prints passes out of 45 for each prompt group and
model, applies the rule fixed in the plan (most passes; a tie goes to the later prompt) and writes
the chosen model, its weights digest, the generation options and the prompt hash to
configs/narrative.json. It refuses to overwrite an existing config. Settings only: no metric is
written. Counts printed are unreproduced until you rerun this and get the same table.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Collection
from pathlib import Path

from telltale.config import (
    CMAPSS_RAW_DIR,
    CONFIGS_DIR,
    LLM_CACHE_EVAL_DIR,
    MODELS_DIR,
    NARRATIVE_CACHE_FILE,
    NARRATIVE_CONFIG_FILE,
    SKAB_RAW_DIR,
    SPLITS_DIR,
)
from telltale.narrative import checker
from telltale.narrative.inputs import ValidationSource
from telltale.narrative.narrative_config import write_narrative_config
from telltale.narrative.selection import choose, config_for, development_prompts, table, tally

CONFIG_FILE = NARRATIVE_CONFIG_FILE  # configs/narrative_round2.json; round 1's stays as a record


def main(argv: list[str] | None = None, prompts: Collection[str] | None = None) -> int:
    """Choose and write the config; `prompts` (the development points' prompts) default to real."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=LLM_CACHE_EVAL_DIR / NARRATIVE_CACHE_FILE)
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / CONFIG_FILE)
    parser.add_argument("--dry-run", action="store_true", help="print the choice, write nothing")
    args = parser.parse_args(argv)

    digest = hashlib.sha256(Path(checker.__file__).read_bytes().replace(b"\r\n", b"\n"))
    print(f"checker.py sha256 {digest.hexdigest()}")
    if prompts is None:
        source = ValidationSource(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR, CMAPSS_RAW_DIR, SKAB_RAW_DIR)
        prompts = development_prompts(source)
    results = tally(args.cache, prompts)
    print(table(results))
    try:
        chosen = choose(results)
        config = config_for(chosen)
    except ValueError as problem:
        print(f"PROBLEM: {problem}")
        return 1
    print(
        f"chosen: prompt group {chosen.group} ({config.prompt_version}), model {chosen.letter} "
        f"{chosen.model}, {chosen.passed} of {chosen.n} passed"
    )
    print(f"digest {config.digest[:12]}..., prompt sha256 {config.prompt_sha256[:12]}...")
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    try:
        write_narrative_config(config, args.config)
    except FileExistsError:
        print(f"PROBLEM: {args.config} exists; remove it first if you mean to choose again.")
        return 1
    print(f"wrote {args.config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
