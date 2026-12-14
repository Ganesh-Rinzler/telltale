"""MLflow tracking helper on a temporary SQLite store. Git state is stubbed, except in one test."""

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from telltale.config import SPLITS_DIR
from telltale.data.splits import HASHES_FILENAME
from telltale.eval import tracking
from telltale.eval.tracking import GitState, store_uri, tracked_run

CLEAN = GitState(commit="a" * 40, dirty=False)
DIRTY = GitState(commit="b" * 40, dirty=True)


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> Path:
    """One store for the read-back tests: creating a SQLite store takes a few seconds."""
    return tmp_path_factory.mktemp("mlruns")


@pytest.fixture
def git(monkeypatch):
    """Stub git state; tests change it through the returned setter."""

    def set_state(state: GitState) -> None:
        monkeypatch.setattr(tracking, "git_state", lambda: state)

    set_state(CLEAN)
    return set_state


def _run(store: Path, run_id: str):
    return MlflowClient(tracking_uri=store_uri(store)).get_run(run_id)


def test_run_records_provenance_params_and_metrics(store, git) -> None:
    git(DIRTY)
    with tracked_run("unit", "validation", {"seed": 2026, "window": 30}, store_dir=store) as run:
        run.log_metrics({"f1": 0.5, "precision": 0.25})
    data = _run(store, run.run_id).data

    assert data.tags["git_commit"] == "b" * 40
    assert data.tags["git_dirty"] == "true"
    assert data.tags["split"] == "validation"
    assert data.tags["final_test"] == "false"

    recorded = json.loads((SPLITS_DIR / HASHES_FILENAME).read_text(encoding="utf-8"))
    for name, digest in recorded.items():
        assert data.params[f"manifest_sha256.{name}"] == digest
    source = json.loads((SPLITS_DIR / "skab_source.json").read_text(encoding="utf-8"))
    assert data.params["skab_source_commit"] == source["commit"]

    assert data.params["seed"] == "2026"
    assert data.params["window"] == "30"
    assert data.metrics == {"f1": 0.5, "precision": 0.25}
    assert _run(store, run.run_id).info.status == "FINISHED"


def test_failed_body_marks_run_failed(store, git) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with tracked_run("unit", "train", store_dir=store) as run:
            raise RuntimeError("boom")
    assert _run(store, run.run_id).info.status == "FAILED"


def test_final_test_run_is_allowed_and_tagged(store, git) -> None:
    with tracked_run("unit", "test", final_test=True, store_dir=store) as run:
        pass
    assert _run(store, run.run_id).data.tags["final_test"] == "true"


# --- refusals: no run is created (the store is not even opened) ---


def _assert_no_store(store_dir: Path) -> None:
    assert not (store_dir / "mlflow.db").exists()


def test_test_split_without_flag_is_refused(tmp_path, git) -> None:
    with pytest.raises(PermissionError, match="final_test=True"):
        with tracked_run("unit", "test", store_dir=tmp_path):
            pass
    _assert_no_store(tmp_path)


def test_final_test_flag_on_another_split_is_refused(tmp_path, git) -> None:
    with pytest.raises(ValueError, match="only for the test split"):
        with tracked_run("unit", "validation", final_test=True, store_dir=tmp_path):
            pass
    _assert_no_store(tmp_path)


def test_final_test_on_dirty_tree_is_refused(tmp_path, git) -> None:
    git(DIRTY)
    with pytest.raises(PermissionError, match="clean git tree"):
        with tracked_run("unit", "test", final_test=True, store_dir=tmp_path):
            pass
    _assert_no_store(tmp_path)


def test_unknown_split_is_refused(tmp_path, git) -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        with tracked_run("unit", "holdout", store_dir=tmp_path):
            pass
    _assert_no_store(tmp_path)


def test_reserved_param_is_refused(tmp_path, git) -> None:
    with pytest.raises(ValueError, match="reserved"):
        with tracked_run("unit", "train", {"manifest_sha256.skab.json": "x"}, store_dir=tmp_path):
            pass
    _assert_no_store(tmp_path)


def test_reserved_config_hash_param_is_refused(tmp_path, git) -> None:
    with pytest.raises(ValueError, match="reserved"):
        with tracked_run("unit", "train", {"config_sha256.x.json": "x"}, store_dir=tmp_path):
            pass
    _assert_no_store(tmp_path)


# --- config file hashes ---


def _config(folder: Path, name: str, text: str) -> Path:
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(text.encode("utf-8"))
    return path


def test_config_hashes_are_the_sha256_of_each_file(tmp_path) -> None:
    first = _config(tmp_path, "a.json", '{"k": 1}\n')
    second = _config(tmp_path, "b.json", '{"k": 2}\n')
    hashes = tracking.config_hashes([first, second])
    assert hashes == {
        "config_sha256.a.json": hashlib.sha256(b'{"k": 1}\n').hexdigest(),
        "config_sha256.b.json": hashlib.sha256(b'{"k": 2}\n').hexdigest(),
    }
    assert tracking.config_hashes([]) == {}


def test_changing_a_config_changes_its_hash(tmp_path) -> None:
    path = _config(tmp_path, "a.json", '{"k": 1}\n')
    before = tracking.config_hashes([path])
    path.write_bytes(b'{"k": 2}\n')
    assert tracking.config_hashes([path]) != before


def test_missing_config_file_is_refused(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="gone.json"):
        tracking.config_hashes([tmp_path / "gone.json"])


def test_two_configs_with_the_same_name_are_refused(tmp_path) -> None:
    one = _config(tmp_path / "one", "a.json", "{}")
    two = _config(tmp_path / "two", "a.json", "{}")
    with pytest.raises(ValueError, match="Two config files"):
        tracking.config_hashes([one, two])


def test_run_records_config_hashes(store, git, tmp_path) -> None:
    first = _config(tmp_path, "a.json", '{"k": 1}\n')
    second = _config(tmp_path, "b.json", '{"k": 2}\n')
    with tracked_run("unit", "validation", config_files=[first, second], store_dir=store) as run:
        pass
    params = _run(store, run.run_id).data.params
    assert params["config_sha256.a.json"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert params["config_sha256.b.json"] == hashlib.sha256(second.read_bytes()).hexdigest()
    assert "manifest_sha256.skab.json" in params  # the frozen-file hashes are still there


def test_run_without_config_files_logs_no_config_hash(store, git) -> None:
    with tracked_run("unit", "validation", store_dir=store) as run:
        pass
    params = _run(store, run.run_id).data.params
    assert not [key for key in params if key.startswith("config_sha256.")]


def test_run_after_a_config_change_records_a_different_hash(store, git, tmp_path) -> None:
    path = _config(tmp_path, "a.json", '{"k": 1}\n')
    with tracked_run("unit", "validation", config_files=[path], store_dir=store) as first:
        pass
    path.write_bytes(b'{"k": 2}\n')
    with tracked_run("unit", "validation", config_files=[path], store_dir=store) as second:
        pass
    one = _run(store, first.run_id).data.params["config_sha256.a.json"]
    two = _run(store, second.run_id).data.params["config_sha256.a.json"]
    assert one != two


def test_missing_config_file_creates_no_run(tmp_path, git) -> None:
    with pytest.raises(FileNotFoundError, match="gone.json"):
        with tracked_run(
            "unit", "validation", config_files=[tmp_path / "gone.json"], store_dir=tmp_path / "s"
        ):
            pass
    _assert_no_store(tmp_path / "s")


def test_config_files_do_not_relax_the_test_split_guard(tmp_path, git) -> None:
    path = _config(tmp_path, "a.json", "{}")
    with pytest.raises(PermissionError, match="final_test=True"):
        with tracked_run("unit", "test", config_files=[path], store_dir=tmp_path / "s"):
            pass
    _assert_no_store(tmp_path / "s")


def _copy_splits(tmp_path: Path) -> Path:
    copy = tmp_path / "splits"
    shutil.copytree(SPLITS_DIR, copy)
    return copy


def test_changed_frozen_file_is_refused(tmp_path, git) -> None:
    splits_dir = _copy_splits(tmp_path)
    manifest = splits_dir / "skab.json"
    manifest.write_bytes(manifest.read_bytes() + b" ")
    store = tmp_path / "store"
    with pytest.raises(ValueError, match="skab.json differs"):
        with tracked_run("unit", "train", store_dir=store, splits_dir=splits_dir):
            pass
    _assert_no_store(store)


def test_missing_frozen_file_is_refused(tmp_path, git) -> None:
    splits_dir = _copy_splits(tmp_path)
    (splits_dir / "cmapss_fd001.json").unlink()
    with pytest.raises(FileNotFoundError, match="cmapss_fd001.json"):
        tracking.verified_hashes(splits_dir)


# --- real git ---


def test_git_state_reads_this_repo() -> None:
    state = tracking.git_state()
    assert re.fullmatch(r"[0-9a-f]{40}", state.commit)
    assert isinstance(state.dirty, bool)
