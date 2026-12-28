"""scripts/check_dev_narratives.py: counts by rule from a cache, on synthetic entries."""

import importlib.util
from pathlib import Path

import pytest

from telltale.narrative.candidates import CANDIDATES, GENERATION_OPTIONS
from telltale.narrative.llm import CachedClient, LlmResponse, ResponseCache
from telltale.narrative.prompt import build_request
from telltale.narrative.template import template

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_dev_narratives.py"


def load_script():
    spec = importlib.util.spec_from_file_location("check_dev_narratives", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Scripted:
    """A client that answers each evidence with a prepared text."""

    def __init__(self, texts):
        self.texts = texts

    def generate(self, request):
        return LlmResponse(
            text=self.texts[request.model],
            model=request.model,
            digest="ab" * 32,
            provider="ollama",
            provider_version="0",
            finish_reason="stop",
            created_utc="2026-12-28T10:00:00+00:00",
            seconds=0.0,
        )


@pytest.fixture
def cache_path(narrative_world, tmp_path):
    good = template(narrative_world.rul_evidence)
    texts = {CANDIDATES["A"]: good, CANDIDATES["B"]: "You should inspect the engine."}
    cache = ResponseCache(tmp_path / "c.jsonl")
    client = CachedClient(Scripted(texts), cache)
    for tag in (CANDIDATES["A"], CANDIDATES["B"]):
        client.generate(build_request(narrative_world.rul_evidence, tag, GENERATION_OPTIONS))
    return tmp_path / "c.jsonl"


def test_counts_by_rule_model_and_kind(cache_path, capsys):
    assert load_script().main(["--cache", str(cache_path)]) == 0
    out = capsys.readouterr().out
    assert "2 narratives" in out
    assert "rejected 1, accepted 1" in out
    assert "unsupported" in out
    assert "  A rul" in out and "  B rul" in out
    assert "checker.py sha256 " in out


def test_the_printed_hash_is_the_frozen_one(cache_path, capsys):
    from test_narrative_checker_frozen import FROZEN_SHA256

    load_script().main(["--cache", str(cache_path)])
    assert f"sha256 {FROZEN_SHA256}" in capsys.readouterr().out
