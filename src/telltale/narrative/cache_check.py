"""Does a cache entry hold only what it may hold? (the privacy check of the committed cache)

A cache entry is committed to the repository, so it may hold evidence values (derived numbers
and sensor names), the fixed prompt text, and the model's answer, and nothing else: never a row of
a dataset, a timestamp, an id or a path. `problems_in_entry` returns what is wrong with one entry;
the tests run it over synthetic entries always and over the committed file when it exists.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from telltale.narrative.evidence import check_evidence
from telltale.narrative.llm import LlmRequest
from telltale.narrative.prompt import USER_PREFIX

ENTRY_KEYS = {"key", "request", "response"}
REQUEST_KEYS = {"provider", "model", "options", "think", "system", "prompt"}
RESPONSE_KEYS = {
    "text",
    "model",
    "digest",
    "provider",
    "provider_version",
    "finish_reason",
    "created_utc",
    "seconds",
}
OPTION_KEYS = {"temperature", "seed", "top_k", "top_p", "num_predict", "num_ctx"}
FINISH_REASONS = {"stop", "length", "unknown"}
MAX_SYSTEM_CHARS = 2000
CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def problems_in_entry(entry: Any) -> list[str]:
    """Everything wrong with one cache entry (empty if it is fine)."""
    if not isinstance(entry, dict) or set(entry) != ENTRY_KEYS:
        return [f"entry keys must be {sorted(ENTRY_KEYS)}"]
    request, response = entry["request"], entry["response"]
    if not isinstance(request, dict) or set(request) != REQUEST_KEYS:
        return [f"request keys must be {sorted(REQUEST_KEYS)}"]
    if not isinstance(response, dict) or set(response) != RESPONSE_KEYS:
        return [f"response keys must be {sorted(RESPONSE_KEYS)}"]
    problems: list[str] = []

    options = request["options"]
    if not isinstance(options, dict) or not set(options) <= OPTION_KEYS:
        problems.append(f"options must be a mapping with keys among {sorted(OPTION_KEYS)}")
    system = request["system"]
    if not isinstance(system, str) or not system or len(system) > MAX_SYSTEM_CHARS:
        problems.append("system must be a short fixed text")
    elif "{" in system or "}" in system:
        problems.append("system holds braces: it must be fixed instructions, not data")

    prompt = request["prompt"]
    if not isinstance(prompt, str) or not prompt.startswith(USER_PREFIX):
        problems.append("prompt must be the fixed prefix and the evidence")
    else:
        try:
            check_evidence(json.loads(prompt[len(USER_PREFIX) :]))
        except ValueError as why:
            problems.append(f"prompt is not exactly the documented evidence: {why}")

    try:
        expected = LlmRequest(system, prompt, request["model"], options, request["think"]).key(
            request["provider"]
        )
        if entry["key"] != expected:
            problems.append("key is not the hash of the request")
    except (TypeError, ValueError):
        problems.append("request cannot be hashed")

    text = response["text"]
    if not isinstance(text, str):
        problems.append("response text must be a string")
    elif CONTROL_CHARACTERS.search(text):
        problems.append("response text holds control characters")
    if response["finish_reason"] not in FINISH_REASONS:
        problems.append(f"finish_reason must be one of {sorted(FINISH_REASONS)}")
    digest = response["digest"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{12,64}", digest):
        problems.append("digest must be lowercase hex")
    if response["provider"] != request["provider"] or response["model"] != request["model"]:
        problems.append("response provider and model must equal the request's")
    return problems


def problems_in_file(path: Path) -> dict[int, list[str]]:
    """Problems per line number of a cache file (a cut-off last line is not a problem)."""
    out: dict[int, list[str]] = {}
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            if number != len(lines):
                out[number] = ["not valid JSON"]
            continue
        problems = problems_in_entry(entry)
        if problems:
            out[number] = problems
    return out
