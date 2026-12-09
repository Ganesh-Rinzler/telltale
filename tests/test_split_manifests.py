"""Checks on the real, frozen manifests. Read-only; each is skipped until its manifest exists."""

import hashlib
import json
from pathlib import Path

import pytest

from telltale.config import CMAPSS_RAW_DIR, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data import splits

RAW_DIRS = {splits.SKAB: SKAB_RAW_DIR, splits.FD001: CMAPSS_RAW_DIR}
RAW_MARKERS = {splits.SKAB: "SOURCE.txt", splits.FD001: "train_FD001.txt"}


def _manifest_path(dataset: str) -> Path:
    path = SPLITS_DIR / splits.manifest_filename(dataset)
    if not path.exists():
        pytest.skip(f"{path.name} has not been created yet")
    return path


@pytest.mark.parametrize("dataset", splits.DATASETS)
def test_manifest_is_valid_and_has_no_overlap(dataset: str) -> None:
    manifest = splits.load_manifest(_manifest_path(dataset), expected_ids=None)
    assert manifest["dataset"] == dataset


@pytest.mark.parametrize("dataset", splits.DATASETS)
def test_manifest_hash_matches(dataset: str) -> None:
    path = _manifest_path(dataset)
    hashes_path = SPLITS_DIR / splits.HASHES_FILENAME
    assert hashes_path.exists(), f"{path.name} exists but {splits.HASHES_FILENAME} does not"
    recorded = json.loads(hashes_path.read_text(encoding="utf-8"))
    assert path.name in recorded, f"no hash recorded for {path.name}"
    assert splits.manifest_sha256(path) == recorded[path.name]


@pytest.mark.parametrize("dataset", splits.DATASETS)
def test_manifest_matches_the_data_listing(dataset: str) -> None:
    path = _manifest_path(dataset)
    if not (RAW_DIRS[dataset] / RAW_MARKERS[dataset]).exists():
        pytest.skip(f"raw data for {dataset} is not downloaded")
    splits.load_manifest(path, splits.list_dataset_ids(dataset, RAW_DIRS[dataset]))


def test_fd001_final_test_files_are_the_pinned_ones() -> None:
    manifest = splits.load_manifest(_manifest_path(splits.FD001), expected_ids=None)
    for name, digest in manifest["final_test"].items():
        path = CMAPSS_RAW_DIR / name
        if not path.exists():
            pytest.skip(f"{name} is not downloaded")
        # Bytes are hashed, never parsed.
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
