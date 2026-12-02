"""Tests for the network-free helpers in scripts/download_*.py. No downloads happen here."""

import importlib.util
import io
import zipfile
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
cmapss = _load_script("download_cmapss")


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


# --- C-MAPSS: extract_expected ---


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    """Build a zip in memory from {member_name: content}."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def _dummy_content(name: str) -> bytes:
    return f"dummy {name}\n".encode()


def _nested_cmapss_zip(skip: str | None = None) -> io.BytesIO:
    """Outer zip: a folder holding an inner zip with the expected files, plus noise members."""
    inner = {
        f"CMAPSSData/{name}": _dummy_content(name) for name in cmapss.EXPECTED_FILES if name != skip
    }
    inner["CMAPSSData/readme.txt"] = b"readme"
    outer = {
        "Turbofan Data Set/CMAPSSData.zip": _zip_bytes(inner),
        "Turbofan Data Set/paper.pdf": b"%PDF dummy",
        "../../escape.txt": b"must not be written",
    }
    return io.BytesIO(_zip_bytes(outer))


def test_cmapss_expects_12_files() -> None:
    assert len(cmapss.EXPECTED_FILES) == 12
    assert set(cmapss.FD001_FILES) <= set(cmapss.EXPECTED_FILES)


def test_cmapss_extract_flattens_nested_zip(tmp_path: Path) -> None:
    dest = tmp_path / "out"
    written = cmapss.extract_expected(_nested_cmapss_zip(), dest)

    assert sorted(p.name for p in written) == sorted(cmapss.EXPECTED_FILES)
    assert sorted(p.name for p in dest.iterdir()) == sorted(cmapss.EXPECTED_FILES)
    assert (dest / "RUL_FD001.txt").read_bytes() == _dummy_content("RUL_FD001.txt")


def test_cmapss_extract_writes_nothing_outside_dest(tmp_path: Path) -> None:
    dest = tmp_path / "a" / "out"
    cmapss.extract_expected(_nested_cmapss_zip(), dest)

    assert [p.name for p in tmp_path.iterdir()] == ["a"]
    assert [p.name for p in (tmp_path / "a").iterdir()] == ["out"]
    assert not list(tmp_path.rglob("escape.txt"))


def test_cmapss_extract_uses_basename_for_traversal_paths(tmp_path: Path) -> None:
    members = {f"../../{name}": _dummy_content(name) for name in cmapss.EXPECTED_FILES}
    dest = tmp_path / "a" / "out"
    cmapss.extract_expected(io.BytesIO(_zip_bytes(members)), dest)

    assert sorted(p.name for p in dest.iterdir()) == sorted(cmapss.EXPECTED_FILES)
    assert [p.name for p in tmp_path.iterdir()] == ["a"]


def test_cmapss_extract_raises_when_file_missing(tmp_path: Path) -> None:
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match="test_FD003.txt"):
        cmapss.extract_expected(_nested_cmapss_zip(skip="test_FD003.txt"), dest)
    assert not dest.exists()


def test_cmapss_extract_rejects_conflicting_duplicates(tmp_path: Path) -> None:
    members = {f"a/{name}": _dummy_content(name) for name in cmapss.EXPECTED_FILES}
    members["b/train_FD001.txt"] = b"different"
    with pytest.raises(ValueError, match="more than once"):
        cmapss.extract_expected(io.BytesIO(_zip_bytes(members)), tmp_path / "out")


def test_cmapss_list_members_shows_nested_names() -> None:
    with zipfile.ZipFile(_nested_cmapss_zip()) as archive:
        names = cmapss.list_members(archive)
    assert "Turbofan Data Set/CMAPSSData.zip!CMAPSSData/train_FD001.txt" in names
    assert "Turbofan Data Set/paper.pdf" in names
