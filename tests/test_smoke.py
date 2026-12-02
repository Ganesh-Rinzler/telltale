"""Smoke tests: the package installs, imports and points at the right folders."""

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
    for path in (config.DATA_DIR, config.RAW_DATA_DIR, config.SPLITS_DIR):
        assert path.is_absolute()
        assert path.is_relative_to(config.PROJECT_ROOT)
