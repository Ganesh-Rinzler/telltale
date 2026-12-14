"""Smoke tests: the package installs, imports and points at the right folders."""

import importlib
from pathlib import Path

import pytest

import telltale
from telltale import config


def test_package_imports() -> None:
    assert telltale.__name__ == "telltale"


def test_version_is_string() -> None:
    assert isinstance(telltale.__version__, str)
    assert telltale.__version__


def test_project_root_is_repo_root() -> None:
    assert (config.PROJECT_ROOT / "pyproject.toml").is_file()


def test_config_paths_inside_repo() -> None:
    for path in (config.DATA_DIR, config.SPLITS_DIR):
        assert path.is_absolute()
        assert path.is_relative_to(config.PROJECT_ROOT)


@pytest.fixture
def reload_config(monkeypatch):
    """Restore the environment, then reload config, so later tests see the original paths."""
    yield
    monkeypatch.undo()
    importlib.reload(config)


def test_raw_dir_defaults_to_data_raw(monkeypatch, reload_config) -> None:
    monkeypatch.delenv("TELLTALE_RAW_DATA_DIR", raising=False)
    fresh = importlib.reload(config)
    assert fresh.RAW_DATA_DIR == fresh.DATA_DIR / "raw"
    assert fresh.SKAB_RAW_DIR == fresh.DATA_DIR / "raw" / "skab"


def test_raw_dir_override_moves_raw_only(monkeypatch, reload_config, tmp_path: Path) -> None:
    monkeypatch.setenv("TELLTALE_RAW_DATA_DIR", str(tmp_path))
    fresh = importlib.reload(config)
    assert fresh.RAW_DATA_DIR == tmp_path
    assert fresh.CMAPSS_RAW_DIR == tmp_path / "cmapss"
    assert fresh.SPLITS_DIR == fresh.PROJECT_ROOT / "data" / "splits"
