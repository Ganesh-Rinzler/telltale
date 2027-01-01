"""The narrative settings file: settings only, no metrics, exact keys, never overwritten."""

from dataclasses import fields

import pytest

from telltale.narrative.narrative_config import (
    NarrativeConfig,
    read_narrative_config,
    write_narrative_config,
)


def sample() -> NarrativeConfig:
    return NarrativeConfig(
        provider="ollama",
        model="qwen3:4b-instruct-2507-q4_K_M",
        digest="a" * 64,
        options={"temperature": 0, "seed": 2026},
        think=None,
        prompt_version="v1",
        prompt_sha256="b" * 64,
        selected_on="development set",
    )


def test_a_config_round_trips_and_is_not_overwritten(tmp_path):
    path = tmp_path / "narrative.json"
    write_narrative_config(sample(), path)
    assert read_narrative_config(path) == sample()
    with pytest.raises(FileExistsError):
        write_narrative_config(sample(), path)
    write_narrative_config(sample(), path, force=True)


def test_missing_or_extra_keys_are_refused(tmp_path):
    path = tmp_path / "narrative.json"
    path.write_text('{"provider": "ollama"}', encoding="utf-8")
    with pytest.raises(ValueError, match="keys must be"):
        read_narrative_config(path)


def test_the_config_holds_settings_and_no_metric():
    names = {f.name for f in fields(NarrativeConfig)}
    forbidden = ("rate", "share", "f1", "coverage", "accuracy", "consisten", "rejection", "score")
    assert not any(any(word in name for word in forbidden) for name in names)
