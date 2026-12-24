"""Tests for writing the model folder and for the config checks of the build."""

import shutil
from dataclasses import replace

import pytest

from telltale.serving import build
from telltale.serving import manifest as m
from telltale.serving import rul as rul_serving


def write(w, models_dir):
    return build.write_models(
        models_dir, w.bundle, w.forest, w.configs_dir, w.splits_dir, "abc", True
    )


def test_write_models_makes_a_folder_that_verifies(world, tmp_path):
    out = tmp_path / "models"
    manifest = write(world, out)
    assert m.verify_manifest(out, world.configs_dir, world.splits_dir) == []
    assert manifest["git_commit"] == "abc" and manifest["git_dirty"] is True
    assert not (tmp_path / "models.building").exists()


def test_an_existing_folder_is_replaced_as_a_whole(world, tmp_path):
    out = tmp_path / "models"
    out.mkdir()
    (out / "stale.txt").write_text("old", encoding="utf-8")
    write(world, out)
    assert not (out / "stale.txt").exists()


def test_a_failed_write_leaves_the_existing_folder_untouched(world, tmp_path, monkeypatch):
    out = tmp_path / "models"
    shutil.copytree(world.models_dir, out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(rul_serving, "save_bundle", boom)
    with pytest.raises(OSError):
        write(world, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert not (tmp_path / "models.building").exists()


def test_the_same_inputs_give_the_same_model_versions(world, tmp_path):
    first = write(world, tmp_path / "a")
    second = write(world, tmp_path / "b")
    for family in m.FAMILIES:
        assert first["families"][family]["version"] == second["families"][family]["version"]


def test_refuse_if_lists_every_problem_and_passes_on_none():
    build.refuse_if([])
    with pytest.raises(build.Refused) as error:
        build.refuse_if(["one", "two"])
    assert "one" in str(error.value) and "two" in str(error.value)


def test_the_iforest_config_check_finds_each_mismatch(world):
    c = world.iforest
    good = dict(
        manifest_sha=c.manifest_sha256,
        window_rows=c.window_rows,
        sklearn_version=c.sklearn_version,
    )
    # The synthetic config says feature_set "synthetic", so the real code's rule must object.
    assert any("feature_set" in p for p in build.check_iforest_config(c, **good))
    assert any(
        "window_rows" in p
        for p in build.check_iforest_config(c, **{**good, "window_rows": c.window_rows + 1})
    )
    assert any(
        "random_state" in p for p in build.check_iforest_config(replace(c, random_state=1), **good)
    )
    assert any(
        "manifest_sha256" in p
        for p in build.check_iforest_config(c, **{**good, "manifest_sha": "f" * 64})
    )
