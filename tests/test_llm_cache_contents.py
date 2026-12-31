"""A cache entry holds only evidence values, fixed prompt text and the model's answer.

The cache is committed, so no row of a dataset, timestamp, id or path may get into it. These tests
run the check over synthetic entries always, and over the committed cache whenever it exists.
"""

import copy
import json
from pathlib import Path

import pytest

from telltale.config import LLM_CACHE_EVAL_DIR, NARRATIVE_CACHE_FILE
from telltale.narrative.cache_check import problems_in_entry, problems_in_file
from telltale.narrative.candidates import CANDIDATES, GENERATION_OPTIONS
from telltale.narrative.llm import CachedClient, LlmResponse, ResponseCache
from telltale.narrative.prompt import USER_PREFIX, build_request

DIGEST = "ab" * 32


class FakeClient:
    def generate(self, request):
        return LlmResponse(
            text="The model predicts about 100.0 cycles.",
            model=request.model,
            digest=DIGEST,
            provider="ollama",
            provider_version="0.0.0",
            finish_reason="stop",
            created_utc="2026-12-28T10:00:00+00:00",
            seconds=0.1,
        )


@pytest.fixture
def entries(narrative_world, tmp_path):
    """Real entries, made by the real cache from the real request builder."""
    cache = ResponseCache(tmp_path / "c.jsonl")
    client = CachedClient(FakeClient(), cache)
    for e in (narrative_world.rul_evidence, narrative_world.anomaly_evidence):
        client.generate(build_request(e, CANDIDATES["A"], GENERATION_OPTIONS))
    return [json.loads(line) for line in (tmp_path / "c.jsonl").read_text().splitlines()]


def rekeyed(entry):
    """The entry with its key recomputed, so that only the change under test is wrong."""
    from telltale.narrative.llm import LlmRequest

    r = entry["request"]
    request = LlmRequest(r["system"], r["prompt"], r["model"], r["options"], r["think"])
    return {**entry, "key": request.key(r["provider"])}


def test_entries_made_by_the_real_cache_are_fine(entries):
    assert len(entries) == 2
    for entry in entries:
        assert problems_in_entry(entry) == []


def test_a_raw_history_in_the_prompt_is_found(entries):
    entry = copy.deepcopy(entries[0])
    evidence = json.loads(entry["request"]["prompt"][len(USER_PREFIX) :])
    evidence["cycles"] = [1.0, 2.0, 3.0]
    entry["request"]["prompt"] = USER_PREFIX + json.dumps(evidence)
    problems = problems_in_entry(rekeyed(entry))
    assert any("documented evidence" in p for p in problems)


@pytest.mark.parametrize("extra", ["datetime", "unit", "rows", "setting_1", "row_index"])
def test_each_forbidden_key_in_the_prompt_is_found(entries, extra):
    entry = copy.deepcopy(entries[1])
    evidence = json.loads(entry["request"]["prompt"][len(USER_PREFIX) :])
    evidence["top_features"][0][extra] = 1.0
    entry["request"]["prompt"] = USER_PREFIX + json.dumps(evidence)
    assert any("documented evidence" in p for p in problems_in_entry(rekeyed(entry)))


def test_a_prompt_that_is_not_json_evidence_is_found(entries):
    entry = copy.deepcopy(entries[0])
    entry["request"]["prompt"] = USER_PREFIX + "2020-03-09 10:00:00,1.2,3.4"
    assert any("documented evidence" in p for p in problems_in_entry(rekeyed(entry)))


def test_a_prompt_without_the_fixed_prefix_is_found(entries):
    entry = copy.deepcopy(entries[0])
    entry["request"]["prompt"] = "Please narrate: " + entry["request"]["prompt"]
    assert any("fixed prefix" in p for p in problems_in_entry(rekeyed(entry)))


def test_extra_fields_anywhere_are_found(entries):
    top = copy.deepcopy(entries[0]) | {"history": [1, 2]}
    assert problems_in_entry(top)
    request = copy.deepcopy(entries[0])
    request["request"]["path"] = "D:/data"
    assert problems_in_entry(request)
    response = copy.deepcopy(entries[0])
    response["response"]["rows"] = [[1.0]]
    assert problems_in_entry(response)


def test_a_key_that_is_not_the_hash_of_the_request_is_found(entries):
    entry = copy.deepcopy(entries[0])
    entry["key"] = "0" * 64
    assert any("key" in p for p in problems_in_entry(entry))


def test_system_text_must_be_fixed_instructions_not_data(entries):
    entry = copy.deepcopy(entries[0])
    entry["request"]["system"] = "Data: " + json.dumps({"a": 1})
    assert any("braces" in p for p in problems_in_entry(rekeyed(entry)))
    entry["request"]["system"] = "x" * 5000
    assert any("short fixed" in p for p in problems_in_entry(rekeyed(entry)))


def test_unknown_options_and_odd_responses_are_found(entries):
    entry = copy.deepcopy(entries[0])
    entry["request"]["options"] = {"temperature": 0, "stop": ["x"]}
    assert any("options" in p for p in problems_in_entry(rekeyed(entry)))
    entry = copy.deepcopy(entries[0])
    entry["response"]["finish_reason"] = "other"
    assert any("finish_reason" in p for p in problems_in_entry(entry))
    entry = copy.deepcopy(entries[0])
    entry["response"]["digest"] = "not-hex!"
    assert any("digest" in p for p in problems_in_entry(entry))
    entry = copy.deepcopy(entries[0])
    entry["response"]["text"] = "bell\x07"
    assert any("control" in p for p in problems_in_entry(entry))
    entry = copy.deepcopy(entries[0])
    entry["response"]["model"] = "another-model"
    assert any("must equal" in p for p in problems_in_entry(entry))


@pytest.mark.parametrize("bad", [None, [], "text", {}, {"key": "x"}])
def test_things_that_are_not_entries_are_found(bad):
    assert problems_in_entry(bad)


def test_a_file_of_real_entries_has_no_problems_and_a_cut_off_last_line_is_ignored(
    entries, tmp_path
):
    path = tmp_path / "cache.jsonl"
    text = "".join(json.dumps(e) + "\n" for e in entries)
    path.write_text(text + '{"key": "cut off', encoding="utf-8")
    assert problems_in_file(path) == {}
    path.write_text("not json\n" + text, encoding="utf-8")
    assert list(problems_in_file(path)) == [1]


def test_the_committed_cache_holds_only_what_it_may_hold():
    # Round 2's cache (fills during TAT-91 to TAT-94). Round 1's cache is a committed record with
    # the old anomaly evidence shape (sensor importances); its contents check runs at the tag
    # stage4-narratives-r1 and is retired here.
    path = Path(LLM_CACHE_EVAL_DIR) / NARRATIVE_CACHE_FILE
    if not path.exists():
        pytest.skip("no committed round-2 narrative cache yet")
    assert problems_in_file(path) == {}
