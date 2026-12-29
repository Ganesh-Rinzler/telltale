"""The candidate models and the generation settings, fixed in the plan before any run.

Tags are the 4-bit builds listed in docs/plans/28-12-2026_plan_narratives.md section 1. The tag is
only a name: what counts as "this model" is the weights digest that Ollama reports and the cache
records. Reserves (not run unless A to C all do badly): qwen3.5:4b-q4_K_M (thinking must be off)
and llama3.2:3b-instruct-q4_K_M.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

CANDIDATES: dict[str, str] = {
    "A": "qwen3:4b-instruct-2507-q4_K_M",
    "B": "gemma3:4b-it-q4_K_M",
    "C": "phi4-mini:3.8b-q4_K_M",
}

# Narration needs no creativity, and the same evidence should give the same text. Greedy decoding
# (temperature 0, top_k 1) with a fixed seed; reproducibility still comes from the cache.
GENERATION_OPTIONS: Mapping[str, Any] = {
    "temperature": 0,
    "seed": 2026,
    "top_k": 1,
    "num_predict": 220,  # a narrative is at most about 120 words; a cut-off one is rejected
    "num_ctx": 4096,
}
THINK: bool | None = None  # none of A to C has a thinking mode; a reserve that has needs False
