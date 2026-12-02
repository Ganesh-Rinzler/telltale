"""Tests for the network-free helpers in scripts/download_*.py. No downloads happen here."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from telltale.config import PROJECT_ROOT


def _load_script(name: str) -> ModuleType:
    """Import scripts/<name>.py as a module (scripts/ is not a package)."""
    path = PROJECT_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


skab = _load_script("download_skab")


def _expected_skab_paths() -> list[str]:
    """Synthetic path list with the expected 1/16/4/14 layout."""
    paths = ["data/anomaly-free/anomaly-free.csv"]
    paths += [f"data/valve1/{i}.csv" for i in range(16)]
    paths += [f"data/valve2/{i}.csv" for i in range(4)]
    paths += [f"data/other/{i}.csv" for i in range(1, 15)]
    return paths


# --- SKAB: check_counts ---


def test_skab_expected_total_is_35() -> None:
    assert skab.EXPECTED_TOTAL == 35


def test_skab_check_counts_accepts_expected_layout() -> None:
    skab.check_counts(_expected_skab_paths())


def test_skab_check_counts_rejects_missing_file() -> None:
    paths = _expected_skab_paths()
    paths.remove("data/valve2/3.csv")
    with pytest.raises(ValueError, match="valve2: expected 4, found 3"):
        skab.check_counts(paths)


def test_skab_check_counts_rejects_extra_file() -> None:
    paths = _expected_skab_paths() + ["data/other/15.csv"]
    with pytest.raises(ValueError, match="other: expected 14, found 15"):
        skab.check_counts(paths)


def test_skab_check_counts_rejects_unknown_folder() -> None:
    paths = _expected_skab_paths() + ["data/valve3/0.csv"]
    with pytest.raises(ValueError, match="valve3: expected 0, found 1"):
        skab.check_counts(paths)


# --- SKAB: list_csv_paths ---


def test_skab_list_csv_paths_keeps_only_data_csv_blobs() -> None:
    tree = {
        "truncated": False,
        "tree": [
            {"path": "data", "type": "tree"},
            {"path": "data/valve1", "type": "tree"},
            {"path": "data/valve1/1.csv", "type": "blob"},
            {"path": "data/valve1/0.csv", "type": "blob"},
            {"path": "data/README.md", "type": "blob"},
            {"path": "data/valve1/notes.txt", "type": "blob"},
            {"path": "data/a/b/deep.csv", "type": "blob"},
            {"path": "core/utils.csv", "type": "blob"},
            {"path": "README.md", "type": "blob"},
        ],
    }
    assert skab.list_csv_paths(tree) == ["data/valve1/0.csv", "data/valve1/1.csv"]


def test_skab_list_csv_paths_rejects_truncated_tree() -> None:
    with pytest.raises(ValueError, match="truncated"):
        skab.list_csv_paths({"truncated": True, "tree": []})


def test_skab_local_path_mirrors_subfolder(tmp_path: Path) -> None:
    assert skab.local_path("data/valve1/0.csv", tmp_path) == tmp_path / "valve1" / "0.csv"
