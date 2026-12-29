"""Choose the (prompt version, model) pair on the development set and write configs/narrative.json.

Usage:
    uv run python scripts/select_narrative_model.py [--cache PATH] [--config PATH] [--dry-run]

Reads only the cache of development narratives (no Ollama, no data file). Runs the frozen checker
on every entry, prints passes out of 45 for each prompt group and model, applies the rule fixed in
the plan (most passes; a tie goes to the later prompt) and writes the chosen model, its weights
digest, the generation options and the prompt hash to configs/narrative.json. It refuses to
overwrite an existing config. Settings only: no metric is written. Counts printed are unreproduced
until you rerun this and get the same table.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from telltale.config import CONFIGS_DIR, LLM_CACHE_EVAL_DIR, NARRATIVE_CACHE_FILE
from telltale.narrative import checker
from telltale.narrative.narrative_config import write_narrative_config
from telltale.narrative.selection import choose, config_for, table, tally

CONFIG_FILE = "narrative.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=LLM_CACHE_EVAL_DIR / NARRATIVE_CACHE_FILE)
    parser.add_argument("--config", type=Path, default=CONFIGS_DIR / CONFIG_FILE)
    parser.add_argument("--dry-run", action="store_true", help="print the choice, write nothing")
    args = parser.parse_args(argv)

    digest = hashlib.sha256(Path(checker.__file__).read_bytes().replace(b"\r\n", b"\n"))
    print(f"checker.py sha256 {digest.hexdigest()}")
    results = tally(args.cache)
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
