"""The prompt holds the fixed instructions and the evidence, and nothing else."""

import copy
import json
import os
from pathlib import Path

import pytest

from telltale.config import PROJECT_ROOT
from telltale.narrative import prompt as pr
from telltale.narrative.candidates import CANDIDATES, GENERATION_OPTIONS, THINK
from telltale.narrative.evidence import ANOMALY_SHAPE, RUL_SHAPE


def all_keys(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from all_keys(value)
    elif isinstance(node, list):
        for item in node:
            yield from all_keys(item)


def schema_keys(shape):
    if isinstance(shape, dict):
        for key, value in shape.items():
            yield key
            yield from schema_keys(value)
    elif isinstance(shape, list):
        yield from schema_keys(shape[0])


def test_the_prompt_is_the_fixed_prefix_and_the_evidence(narrative_world):
    for e in (narrative_world.rul_evidence, narrative_world.anomaly_evidence):
        text = pr.build_prompt(e)
        assert text.startswith(pr.USER_PREFIX)
        assert json.loads(text[len(pr.USER_PREFIX) :]) == e


def test_every_key_in_the_prompt_is_an_evidence_key(narrative_world):
    allowed = set(schema_keys(RUL_SHAPE)) | set(schema_keys(ANOMALY_SHAPE))
    for e in (narrative_world.rul_evidence, narrative_world.anomaly_evidence):
        parsed = json.loads(pr.build_prompt(e)[len(pr.USER_PREFIX) :])
        assert set(all_keys(parsed)) <= allowed


def test_the_builder_refuses_anything_that_is_not_the_evidence(narrative_world):
    extra = copy.deepcopy(narrative_world.rul_evidence) | {"path": "D:/data/FD001.txt"}
    with pytest.raises(ValueError, match="keys"):
        pr.build_prompt(extra)
    with pytest.raises(ValueError):
        pr.build_request(extra, "m", GENERATION_OPTIONS)
    with pytest.raises(ValueError):
        pr.build_prompt({"history": [1.0, 2.0]})


def test_the_prompt_has_no_path_user_or_environment_value(narrative_world):
    texts = [pr.SYSTEM, pr.USER_PREFIX]
    texts += [
        pr.build_prompt(e) for e in (narrative_world.rul_evidence, narrative_world.anomaly_evidence)
    ]
    private = {
        str(PROJECT_ROOT),
        str(Path.home()),
        os.environ.get("USERNAME", "\0"),
        "C:\\",
        "D:\\",
    }
    for text in texts:
        for fragment in private:
            assert fragment.lower() not in text.lower()
        assert "@" not in text
        assert "http" not in text


def test_the_hash_changes_when_any_word_changes(monkeypatch):
    base = pr.prompt_sha256()
    assert base == pr.prompt_sha256()
    for name in ("SYSTEM", "USER_PREFIX"):
        original = getattr(pr, name)
        words = original.split(" ")
        for i in range(len(words)):
            changed = " ".join(words[:i] + [words[i] + "x"] + words[i + 1 :])
            monkeypatch.setattr(pr, name, changed)
            assert pr.prompt_sha256() != base
        monkeypatch.setattr(pr, name, original)
    assert pr.prompt_sha256() == base


def test_the_system_text_carries_the_rules_the_checker_enforces():
    text = pr.SYSTEM.lower()
    for fragment in ("only the facts", "never compute", "exactly as written"):
        assert fragment in text
    # v4: the prompt never raises causes, and does not invite an explanation of the alarm
    assert "caus" not in text and "because" not in text
    assert "do not say why the alarm fired" in text
    assert "sensor_n" in text and "the name sensor" in text  # how sensors are written
    assert "base value" in text
    assert len(pr.SYSTEM) < 2000
    assert "{" not in pr.SYSTEM


def test_the_request_carries_the_fixed_system_text_model_and_options(narrative_world):
    e = narrative_world.rul_evidence
    tag = CANDIDATES["A"]
    request = pr.build_request(e, tag, GENERATION_OPTIONS, THINK)
    assert request.system == pr.SYSTEM
    assert request.prompt == pr.build_prompt(e)
    assert request.model == tag
    assert dict(request.options) == dict(GENERATION_OPTIONS)
    assert request.think is THINK


def test_the_key_changes_with_the_evidence_the_model_and_the_options(narrative_world):
    e = narrative_world.rul_evidence
    base = pr.build_request(e, CANDIDATES["A"], GENERATION_OPTIONS).key()
    assert base == pr.build_request(copy.deepcopy(e), CANDIDATES["A"], GENERATION_OPTIONS).key()
    changed = copy.deepcopy(e)
    changed["point_cycles"] += 0.1
    assert pr.build_request(changed, CANDIDATES["A"], GENERATION_OPTIONS).key() != base
    assert pr.build_request(e, CANDIDATES["B"], GENERATION_OPTIONS).key() != base
    assert pr.build_request(e, CANDIDATES["A"], {**GENERATION_OPTIONS, "seed": 7}).key() != base


def test_the_generation_options_are_the_frozen_ones():
    assert dict(GENERATION_OPTIONS) == {
        "temperature": 0,
        "seed": 2026,
        "top_k": 1,
        "num_predict": 220,
        "num_ctx": 4096,
    }
    assert THINK is None
    assert list(CANDIDATES) == ["A", "B", "C"]
    assert len(set(CANDIDATES.values())) == 3
