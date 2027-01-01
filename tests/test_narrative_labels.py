"""The label sample and key files: no verdict in the file Ganesh opens; the key maps every id."""

import json

import pytest
from test_narrative_evaluation import many

from telltale.config import PROJECT_ROOT
from telltale.narrative import evaluation as ev

FORBIDDEN = ("accepted", "rule_id", "rule", "template", "source", "verdict", "violation", "model")


def sample():
    items = many(30, 100) + many(5, 5, "anomaly")
    return ev.draw_sample(items)


def test_the_sample_file_holds_only_id_evidence_and_narrative():
    doc = ev.sample_document(sample())
    assert set(doc) == {"rubric_version", "items"}
    assert doc["rubric_version"] == 3
    assert all(set(entry) == {"id", "evidence", "narrative"} for entry in doc["items"])


def test_the_sample_file_text_has_no_verdict_rule_template_or_source_word():
    text = json.dumps(ev.sample_document(sample())).lower()
    for word in FORBIDDEN:
        assert word not in text


def test_the_key_maps_every_sample_id_once():
    s = sample()
    key = ev.key_document(s)
    assert [e["id"] for e in key["items"]] == [e.sample_id for e in s]
    assert all(
        {"id", "point_id", "cache_key", "accepted", "rule_ids"} == set(e) for e in key["items"]
    )
    assert {e["point_id"] for e in key["items"]} == {e.item.point_id for e in s}


def test_ids_do_not_encode_the_verdict_or_the_point():
    s = sample()
    assert [e.sample_id for e in s] == [f"n{k:02d}" for k in range(1, len(s) + 1)]


def test_writing_the_files_refuses_to_overwrite(tmp_path):
    path = tmp_path / "reports" / "sample.json"
    ev.write_json_exclusive(path, ev.sample_document(sample()))
    with pytest.raises(FileExistsError):
        ev.write_json_exclusive(path, {})
    assert path.read_bytes().endswith(b"}\n") and b"\r" not in path.read_bytes()


def test_labels_must_cover_every_sample_id(tmp_path):
    s = sample()
    ids = [e.sample_id for e in s]
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({"labels": {i: {"label": "consistent"} for i in ids[:-1]}}))
    with pytest.raises(ValueError, match="missing"):
        ev.read_labels(path, ids)


def test_the_label_reader_never_writes(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({"labels": {"n01": {"label": "consistent"}}}))
    before = path.read_bytes()
    ev.read_labels(path, ["n01"])
    assert path.read_bytes() == before


def test_no_code_in_src_or_scripts_writes_the_labels_files():
    for name in ("narratives_validation.json", "narratives_round2_validation.json"):
        for folder in ("src", "scripts"):
            for source in (PROJECT_ROOT / folder).rglob("*.py"):
                text = source.read_text(encoding="utf-8")
                if name in text:
                    assert "write" not in text.split(name)[1][:200]
