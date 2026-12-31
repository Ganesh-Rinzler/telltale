"""scripts/check_dev_narratives.py: counts by rule from a cache, on synthetic entries."""

import importlib.util
import json
from pathlib import Path

import pytest
from test_narrative_checker_frozen import FROZEN_SHA256

from telltale.narrative import prompt as pr
from telltale.narrative.candidates import CANDIDATES, GENERATION_OPTIONS
from telltale.narrative.llm import CachedClient, LlmResponse, ResponseCache
from telltale.narrative.prompt import build_prompt, build_request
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


@pytest.fixture
def dev_prompts(narrative_world):
    return {build_prompt(narrative_world.rul_evidence)}


def test_counts_by_rule_model_and_kind(cache_path, dev_prompts, capsys):
    assert load_script().main(["--cache", str(cache_path)], dev_prompts) == 0
    out = capsys.readouterr().out
    assert "2 narratives" in out
    assert "rejected 1, accepted 1" in out
    assert "unsupported" in out
    assert "checker.py sha256 " in out
    assert "rul " in out and "by model and kind" not in out  # no per-model table by default
    assert "  A rul" not in out and "  B rul" not in out
    assert load_script().main(["--cache", str(cache_path), "--by-model"], dev_prompts) == 0
    out = capsys.readouterr().out
    assert "  A rul" in out and "  B rul" in out


@pytest.mark.xfail(FROZEN_SHA256 is None, strict=True, reason="round-2 checker not frozen yet")
def test_the_printed_hash_is_the_frozen_one(cache_path, dev_prompts, capsys):

    load_script().main(["--cache", str(cache_path)], dev_prompts)
    assert f"sha256 {FROZEN_SHA256}" in capsys.readouterr().out


def test_entries_with_another_system_text_are_reported_in_their_own_group(
    cache_path, dev_prompts, capsys
):
    entry = json.loads(cache_path.read_text(encoding="utf-8").splitlines()[0])
    entry["request"]["system"] = pr.system_for("rul", "v5")
    entry["key"] = "0" * 64
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    script = load_script()
    groups = script.read_groups(cache_path, dev_prompts)
    assert [len(rows) for rows in groups.values()] == [2, 1]
    script.main(["--cache", str(cache_path)], dev_prompts)
    out = capsys.readouterr().out
    assert "prompt group 1" in out and "prompt group 2" in out
    assert out.count("narratives in c.jsonl") == 2
    assert out.count("(the prompt in prompt.py now)") == 1


def test_entries_of_other_points_are_never_read(cache_path, narrative_world, dev_prompts, capsys):
    entry = json.loads(cache_path.read_text(encoding="utf-8").splitlines()[0])
    entry["request"]["prompt"] = build_prompt(narrative_world.anomaly_evidence)
    entry["key"] = "1" * 64
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    load_script().main(["--cache", str(cache_path)], dev_prompts)
    assert "2 narratives in c.jsonl" in capsys.readouterr().out
