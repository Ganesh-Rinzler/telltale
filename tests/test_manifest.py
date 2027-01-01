"""Tests for the model-folder manifest: what it records and what a check catches."""

import json

import pytest

from telltale.serving import manifest as m


def check(w):
    return m.verify_manifest(w.models_dir, w.configs_dir, w.splits_dir)


def test_an_untouched_folder_verifies(world):
    assert check(world) == []


def test_the_manifest_records_every_file_of_every_family(world):
    manifest = m.read_manifest(world.models_dir)
    for family, files in m.FAMILIES.items():
        for group in m.GROUPS:
            assert set(manifest["families"][family][group]) == set(files[group])
        assert len(manifest["families"][family]["version"]) == m.VERSION_LENGTH


def test_one_changed_byte_in_a_config_is_caught_and_only_for_its_family(tampered):
    path = tampered.configs_dir / "iforest.json"
    path.write_bytes(path.read_bytes() + b" ")  # a trailing space, nothing else
    problems = check(tampered)
    assert len(problems) == 1
    assert "anomaly" in problems[0] and "iforest.json" in problems[0]


def test_one_changed_byte_in_an_artifact_is_caught(tampered):
    path = tampered.models_dir / "rul_point.joblib"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    assert any("rul_point.joblib differs" in p for p in check(tampered))


def test_a_changed_split_file_is_caught(tampered):
    (tampered.splits_dir / "skab.json").write_text("{}", encoding="utf-8")
    assert any("skab.json differs" in p for p in check(tampered))


def test_a_missing_artifact_is_caught(tampered):
    (tampered.models_dir / "iforest.joblib").unlink()
    assert any("iforest.joblib is missing" in p for p in check(tampered))


def test_a_missing_manifest_is_caught(tampered):
    (tampered.models_dir / m.MANIFEST_NAME).unlink()
    (problem,) = check(tampered)
    assert "build_models.py" in problem


def test_a_different_library_version_is_caught(tampered):
    path = tampered.models_dir / m.MANIFEST_NAME
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["sklearn_version"] = "0.0.1"
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert any("scikit-learn is" in p for p in check(tampered))


def test_an_edited_version_string_is_caught(tampered):
    path = tampered.models_dir / m.MANIFEST_NAME
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["families"]["rul"]["version"] = "0" * m.VERSION_LENGTH
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert any("recorded version" in p for p in check(tampered))


def test_a_manifest_that_is_not_json_is_a_problem_not_a_crash(tampered):
    (tampered.models_dir / m.MANIFEST_NAME).write_text("not json", encoding="utf-8")
    assert len(check(tampered)) == 1


def test_the_version_changes_with_any_hash_and_not_with_order():
    base = {"artifacts": {"a": "1", "b": "2"}, "configs": {"c": "3"}, "splits": {"s": "4"}}
    flipped = {**base, "artifacts": {"b": "2", "a": "1"}}
    changed = {**base, "configs": {"c": "9"}}
    assert m.model_version(base) == m.model_version(flipped)
    assert m.model_version(base) != m.model_version(changed)


def test_reading_a_manifest_with_the_wrong_families_is_refused(tampered):
    path = tampered.models_dir / m.MANIFEST_NAME
    path.write_text(json.dumps({"format": m.FORMAT, "families": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="families"):
        m.read_manifest(tampered.models_dir)


def test_a_missing_or_changed_ranges_file_is_caught(tampered):
    path = tampered.models_dir / "deviation_ranges.json"
    path.write_bytes(path.read_bytes() + b" ")
    assert any("deviation_ranges.json differs" in p for p in check(tampered))
    path.unlink()
    assert any("deviation_ranges.json is missing" in p for p in check(tampered))


def test_a_manifest_from_before_the_ranges_file_existed_is_refused(tampered):
    path = tampered.models_dir / m.MANIFEST_NAME
    doc = json.loads(path.read_text(encoding="utf-8"))
    del doc["families"]["anomaly"]["artifacts"]["deviation_ranges.json"]
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert any("wrong artifacts files" in p for p in check(tampered))
