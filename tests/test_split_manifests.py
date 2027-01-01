"""Checks on the real, frozen manifests. Read-only.

A missing frozen file FAILS. Only checks that need the downloaded raw data may skip, and each
says why.
"""

import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from telltale.config import CMAPSS_RAW_DIR, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data import cuts, splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.data.skab import list_skab_files
from telltale.data.skab_source import SOURCE_FILENAME

# Files whose bytes are hashed in manifest_hashes.json.
HASHED_FILES = (
    splits.manifest_filename(splits.SKAB),
    splits.manifest_filename(splits.FD001),
    cuts.CUTS_FILENAME,
    cuts.CALIBRATION_CUTS_FILENAME,
    SOURCE_FILENAME,
)
FROZEN_FILES = (*HASHED_FILES, splits.HASHES_FILENAME)

RAW_DIRS = {splits.SKAB: SKAB_RAW_DIR, splits.FD001: CMAPSS_RAW_DIR}
# Raw files a check needs before it can run.
RAW_MARKERS = {
    splits.SKAB: ("SOURCE.txt",),
    splits.FD001: ("train_FD001.txt", "SOURCE.txt"),
}


def _require(path: Path) -> Path:
    """Return the path, failing (not skipping) if a frozen file is missing."""
    assert path.exists(), f"frozen file {path.name} is missing from {path.parent}"
    return path


def _manifest_path(dataset: str) -> Path:
    return _require(SPLITS_DIR / splits.manifest_filename(dataset))


def _require_raw(dataset: str) -> Path:
    """Return the raw data folder, skipping if the data is not downloaded."""
    root = RAW_DIRS[dataset]
    missing = [name for name in RAW_MARKERS[dataset] if not (root / name).exists()]
    if missing:
        pytest.skip(f"raw data for {dataset} is not downloaded ({', '.join(missing)} missing)")
    return root


def test_require_fails_on_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="missing"):
        _require(tmp_path / "skab.json")


@pytest.mark.parametrize("name", FROZEN_FILES)
def test_frozen_file_exists(name: str) -> None:
    _require(SPLITS_DIR / name)


@pytest.mark.parametrize("dataset", splits.DATASETS)
def test_manifest_is_valid_and_has_no_overlap(dataset: str) -> None:
    manifest = splits.load_manifest(_manifest_path(dataset), expected_ids=None)
    assert manifest["dataset"] == dataset


def optional_name() -> str:
    return "narrative_round2_points.json"


def _recorded_hashes() -> dict[str, str]:
    path = _require(SPLITS_DIR / splits.HASHES_FILENAME)
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", HASHED_FILES)
def test_frozen_file_hash_matches(name: str) -> None:
    path = _require(SPLITS_DIR / name)
    recorded = _recorded_hashes()
    assert name in recorded, f"no hash recorded for {name}"
    assert splits.manifest_sha256(path) == recorded[name]


def test_hashes_file_lists_exactly_the_frozen_files() -> None:
    # narrative_round2_points.json (TAT-90) is hashed once Ganesh has committed it.
    optional = ("narrative_round2_points.json",) if (SPLITS_DIR / optional_name()).exists() else ()
    assert sorted(_recorded_hashes()) == sorted((*HASHED_FILES, *optional))


@pytest.mark.parametrize("dataset", splits.DATASETS)
def test_manifest_matches_the_data_listing(dataset: str) -> None:
    path = _manifest_path(dataset)
    root = _require_raw(dataset)
    splits.load_manifest(path, splits.list_dataset_ids(dataset, root))


def test_fd001_final_test_files_are_the_pinned_ones() -> None:
    manifest = splits.load_manifest(_manifest_path(splits.FD001), expected_ids=None)
    root = _require_raw(splits.FD001)
    for name, digest in manifest["final_test"].items():
        path = root / name
        if not path.exists():
            pytest.skip(f"{name} is not downloaded")
        # Bytes are hashed, never parsed.
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name


# --- rebuild: the stored seed, the builders and the raw listing give the committed file ---


def test_skab_manifest_rebuilds_from_seed_and_listing() -> None:
    manifest = splits.load_manifest(_manifest_path(splits.SKAB), expected_ids=None)
    root = _require_raw(splits.SKAB)
    rebuilt = splits.build_skab_manifest(
        list_skab_files(root), manifest["seed"], date.fromisoformat(manifest["created"])
    )
    assert rebuilt == manifest


def test_fd001_manifest_rebuilds_from_seed_and_training_lifetimes() -> None:
    manifest = splits.load_manifest(_manifest_path(splits.FD001), expected_ids=None)
    root = _require_raw(splits.FD001)
    # Training file only. The test files are never opened: SOURCE.txt supplies their hashes.
    train = load_cmapss("FD001", "train", root)
    lifetimes = {int(unit): int(life) for unit, life in engine_lifetimes(train).items()}
    final_test = splits.read_source_hashes(root / "SOURCE.txt", splits.FD001_TEST_FILES)
    rebuilt = splits.build_fd001_manifest(
        lifetimes, manifest["seed"], date.fromisoformat(manifest["created"]), final_test
    )
    assert rebuilt == manifest
