"""Record which SKAB data the frozen split was made from: upstream commit and per-file SHA-256.

skab.json lists which files are in each split; it says nothing about their bytes. The source
record (data/splits/skab_source.json) pins the upstream repo and commit and the SHA-256 of
every CSV, keyed by the same file ids as the manifest. Files are hashed as bytes, never parsed,
so no sensor value or label is read.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from telltale.config import SKAB_RAW_DIR
from telltale.data.skab import file_sort_key, list_skab_files

SourceRecord = dict[str, Any]

SOURCE_FILENAME = "skab_source.json"
SOURCE_VERSION = 1
DOWNLOAD_RECORD = "SOURCE.txt"  # written by scripts/download_skab.py

_KEYS = frozenset({"dataset", "version", "source", "commit", "files"})
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_download_record(path: Path) -> tuple[str, str, dict[str, str]]:
    """Read SOURCE.txt: (repo URL, commit, {file id: SHA-256 recorded at download time})."""
    source = commit = None
    hashes: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if line.startswith("source: ") and len(parts) == 2:
            source = parts[1]
        elif line.startswith("commit: ") and len(parts) == 2:
            commit = parts[1]
        elif len(parts) == 2 and _SHA256.fullmatch(parts[0]) and parts[1].endswith(".csv"):
            hashes[parts[1].removesuffix(".csv")] = parts[0]
    if source is None or commit is None or not hashes:
        raise ValueError(f"{path}: needs 'source:', 'commit:' and a SHA-256 line per file.")
    return source, commit, hashes


def build_skab_source(data_dir: Path | None = None) -> SourceRecord:
    """Hash every downloaded SKAB file and combine it with the upstream URL and commit.

    Refuses if a file's current hash differs from the one SOURCE.txt recorded at download
    time, or if SOURCE.txt and the folder do not list the same files.
    """
    root = Path(data_dir) if data_dir is not None else SKAB_RAW_DIR
    ids = list_skab_files(root)
    record_path = root / DOWNLOAD_RECORD
    if not record_path.is_file():
        raise FileNotFoundError(f"{record_path} not found. Run scripts/download_skab.py first.")
    source, commit, downloaded = read_download_record(record_path)

    if set(downloaded) != set(ids):
        raise ValueError(
            f"{DOWNLOAD_RECORD} and the files on disk differ. "
            f"Only in {DOWNLOAD_RECORD}: {sorted(set(downloaded) - set(ids)) or 'none'}. "
            f"Only on disk: {sorted(set(ids) - set(downloaded)) or 'none'}."
        )

    files = {file_id: sha256_file(root / f"{file_id}.csv") for file_id in ids}
    changed = sorted(file_id for file_id in ids if files[file_id] != downloaded[file_id])
    if changed:
        raise ValueError(f"Files changed since download ({DOWNLOAD_RECORD}): {changed}.")

    record: SourceRecord = {
        "dataset": "skab",
        "version": SOURCE_VERSION,
        "source": source,
        "commit": commit,
        "files": dict(sorted(files.items(), key=lambda item: file_sort_key(item[0]))),
    }
    validate_skab_source(record, ids)
    return record


def validate_skab_source(record: SourceRecord, expected_ids: Iterable[str] | None = None) -> None:
    """Raise ValueError unless the record is well formed.

    With expected_ids (for example the ids in skab.json), the files must match them exactly.
    """
    if not isinstance(record, dict) or set(record) != _KEYS:
        found = sorted(record) if isinstance(record, dict) else type(record).__name__
        raise ValueError(f"Source record keys must be {sorted(_KEYS)}, found {found}.")
    if record["dataset"] != "skab":
        raise ValueError(f"Source record dataset must be 'skab', found {record['dataset']!r}.")
    version = record["version"]
    if isinstance(version, bool) or version != SOURCE_VERSION:
        raise ValueError(f"Source record version must be {SOURCE_VERSION}.")
    if not isinstance(record["source"], str) or not record["source"].startswith("https://"):
        raise ValueError("Source record 'source' must be an https URL.")
    if not isinstance(record["commit"], str) or not _COMMIT.fullmatch(record["commit"]):
        raise ValueError("Source record 'commit' must be 40 lowercase hex characters.")

    files = record["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError("Source record 'files' must be a non-empty object.")
    for file_id, digest in files.items():
        if not isinstance(file_id, str) or "/" not in file_id:
            raise ValueError(f"Bad file id {file_id!r}; expected '<folder>/<name>'.")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ValueError(f"{file_id}: needs a lowercase SHA-256.")

    if expected_ids is not None:
        expected = set(expected_ids)
        missing = sorted(expected - set(files))
        unknown = sorted(set(files) - expected)
        if missing or unknown:
            raise ValueError(
                f"Source record does not match the expected files. "
                f"Missing: {missing or 'none'}. Unknown: {unknown or 'none'}."
            )


def load_skab_source(path: Path, expected_ids: Iterable[str] | None = None) -> SourceRecord:
    """Read and validate a source record."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_skab_source(record, expected_ids)
    return record


def write_skab_source(record: SourceRecord, path: Path) -> None:
    """Validate, then write a new file with LF line endings. Never overwrites."""
    validate_skab_source(record)
    text = json.dumps(record, indent=2) + "\n"
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def changed_files(record: SourceRecord, data_dir: Path | None = None) -> list[str]:
    """Ids of recorded files that are missing from disk or whose SHA-256 differs."""
    root = Path(data_dir) if data_dir is not None else SKAB_RAW_DIR
    bad = []
    for file_id, digest in record["files"].items():
        path = root / f"{file_id}.csv"
        if not path.is_file() or sha256_file(path) != digest:
            bad.append(file_id)
    return sorted(bad, key=file_sort_key)
