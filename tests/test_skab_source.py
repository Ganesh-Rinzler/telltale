"""Tests for the SKAB source record: synthetic fixtures, then checks on the real frozen file."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from telltale.config import PROJECT_ROOT, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data import skab_source as source
from telltale.data import splits

COMMIT = "c" * 40
URL = "https://example.org/skab"
IDS = ["anomaly-free/anomaly-free", "other/1", "other/2", "other/10", "valve1/0", "valve2/0"]


def _make_data(root: Path, ids: list[str] = IDS) -> dict[str, str]:
    """Write tiny invented files and a SOURCE.txt; return {id: SHA-256}."""
    hashes = {}
    for number, file_id in enumerate(ids):
        path = root / f"{file_id}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        content = f"invented file {number}\n".encode()
        path.write_bytes(content)
        hashes[file_id] = hashlib.sha256(content).hexdigest()
    lines = [f"source: {URL}", f"commit: {COMMIT}", "files: 6", "", "sha256  path"]
    lines += [f"{digest}  {file_id}.csv" for file_id, digest in hashes.items()]
    (root / "SOURCE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hashes


@pytest.fixture
def data(tmp_path: Path) -> Path:
    root = tmp_path / "skab"
    _make_data(root)
    return root


# --- build ---


def test_build_records_commit_url_ids_and_hashes(data: Path) -> None:
    record = source.build_skab_source(data)
    assert record["source"] == URL
    assert record["commit"] == COMMIT
    assert list(record["files"]) == [
        "anomaly-free/anomaly-free",
        "other/1",
        "other/2",
        "other/10",
        "valve1/0",
        "valve2/0",
    ]
    assert record["files"]["other/1"] == hashlib.sha256(b"invented file 1\n").hexdigest()


def test_build_reads_bytes_only(data: Path) -> None:
    """A file that is not valid CSV (or UTF-8) is still hashed."""
    (data / "other/1.csv").write_bytes(b"\xff\xfe not a csv")
    lines = (data / "SOURCE.txt").read_text(encoding="utf-8").splitlines()
    digest = hashlib.sha256(b"\xff\xfe not a csv").hexdigest()
    lines = [f"{digest}  other/1.csv" if line.endswith("  other/1.csv") else line for line in lines]
    (data / "SOURCE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert source.build_skab_source(data)["files"]["other/1"] == digest


def test_build_refuses_a_file_changed_since_download(data: Path) -> None:
    (data / "other/2.csv").write_bytes(b"edited\n")
    with pytest.raises(ValueError, match=r"changed since download.*other/2"):
        source.build_skab_source(data)


def test_build_refuses_when_listings_differ(data: Path) -> None:
    (data / "valve2" / "1.csv").write_bytes(b"extra\n")
    with pytest.raises(ValueError, match="Only on disk: .*valve2/1"):
        source.build_skab_source(data)


def test_build_needs_commit_in_download_record(data: Path) -> None:
    text = (data / "SOURCE.txt").read_text(encoding="utf-8")
    (data / "SOURCE.txt").write_text(text.replace("commit:", "revision:"), encoding="utf-8")
    with pytest.raises(ValueError, match="commit"):
        source.build_skab_source(data)


def test_build_needs_download_record(data: Path) -> None:
    (data / "SOURCE.txt").unlink()
    with pytest.raises(FileNotFoundError, match="download_skab"):
        source.build_skab_source(data)


# --- validate ---


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.pop("commit"), "keys"),
        (lambda r: r.update(extra=1), "keys"),
        (lambda r: r.update(dataset="nab"), "dataset"),
        (lambda r: r.update(version=2), "version"),
        (lambda r: r.update(source="http://example.org"), "https"),
        (lambda r: r.update(commit="abc"), "40 lowercase hex"),
        (lambda r: r.update(commit="C" * 40), "40 lowercase hex"),
        (lambda r: r["files"].update({"other/1": "XYZ"}), "SHA-256"),
        (lambda r: r["files"].update({"noslash": "a" * 64}), "Bad file id"),
        (lambda r: r.update(files={}), "non-empty"),
        (lambda r: r["files"].pop("other/1"), "Missing"),
        (lambda r: r["files"].update({"other/99": "a" * 64}), "Unknown"),
    ],
)
def test_validator_rejects_broken_records(data: Path, change, message: str) -> None:
    broken = copy.deepcopy(source.build_skab_source(data))
    change(broken)
    with pytest.raises(ValueError, match=message):
        source.validate_skab_source(broken, IDS)


# --- write, load, changed_files ---


def test_write_load_round_trip_and_never_overwrites(data: Path, tmp_path: Path) -> None:
    record = source.build_skab_source(data)
    path = tmp_path / "skab_source.json"
    source.write_skab_source(record, path)
    assert b"\r" not in path.read_bytes()
    assert source.load_skab_source(path, IDS) == record

    before = path.read_bytes()
    other = copy.deepcopy(record)
    other["commit"] = "d" * 40
    with pytest.raises(FileExistsError):
        source.write_skab_source(other, path)
    assert path.read_bytes() == before


def test_changed_files_finds_edited_and_missing_files(data: Path) -> None:
    record = source.build_skab_source(data)
    assert source.changed_files(record, data) == []
    (data / "other/2.csv").write_bytes(b"edited\n")
    (data / "valve1/0.csv").unlink()
    assert source.changed_files(record, data) == ["other/2", "valve1/0"]


# --- script ---


@pytest.fixture
def script(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "make_skab_source.py"
    spec = importlib.util.spec_from_file_location("make_skab_source", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "splits").mkdir()
    monkeypatch.setattr(module, "SKAB_RAW_DIR", data)
    monkeypatch.setattr(module, "SPLITS_DIR", tmp_path / "splits")
    return module


def test_script_writes_once_and_prints_the_hash(
    script: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main([]) == 0
    path = script.SPLITS_DIR / source.SOURCE_FILENAME
    before = path.read_bytes()
    assert hashlib.sha256(before).hexdigest() in capsys.readouterr().out
    assert not (script.SPLITS_DIR / splits.HASHES_FILENAME).exists()

    assert script.main([]) == 1
    captured = capsys.readouterr()
    assert "already exists" in captured.err
    assert captured.out == ""
    assert path.read_bytes() == before


def test_script_reports_a_changed_file(
    script: ModuleType, data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (data / "other/1.csv").write_bytes(b"edited\n")
    assert script.main([]) == 1
    assert "changed since download" in capsys.readouterr().err
    assert not (script.SPLITS_DIR / source.SOURCE_FILENAME).exists()


# --- the real, frozen record (fails until the file exists; never skips for a missing file) ---


def _real_path() -> Path:
    path = SPLITS_DIR / source.SOURCE_FILENAME
    assert path.exists(), f"{path} is missing: run scripts/make_skab_source.py"
    return path


def test_real_source_hash_matches_manifest_hashes() -> None:
    path = _real_path()
    hashes_path = SPLITS_DIR / splits.HASHES_FILENAME
    assert hashes_path.exists(), f"{hashes_path.name} is missing"
    recorded = json.loads(hashes_path.read_text(encoding="utf-8"))
    assert path.name in recorded, f"no hash recorded for {path.name}"
    assert splits.manifest_sha256(path) == recorded[path.name]


def test_real_source_ids_equal_the_skab_manifest_ids() -> None:
    manifest = splits.load_manifest(SPLITS_DIR / "skab.json", expected_ids=None)
    ids = [file_id for members in manifest["splits"].values() for file_id in members]
    source.load_skab_source(_real_path(), expected_ids=ids)


def test_real_downloaded_files_match_the_record() -> None:
    record = source.load_skab_source(_real_path())
    if not (SKAB_RAW_DIR / source.DOWNLOAD_RECORD).exists():
        pytest.skip("raw SKAB data is not downloaded")
    assert source.changed_files(record, SKAB_RAW_DIR) == []
