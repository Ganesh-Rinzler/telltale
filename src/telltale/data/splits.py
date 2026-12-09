"""Build, validate and read the frozen split manifests in data/splits/.

A manifest lists, once, which SKAB files or FD001 training engines belong to each split.
The builders see only identifiers (and, for FD001, training-engine lifetimes), never sensor
values or labels. Validation checks that a manifest is well formed; the SHA-256 recorded in
manifest_hashes.json checks that it has not changed since it was frozen.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from telltale.data.cmapss import load_cmapss
from telltale.data.skab import ANOMALY_FREE_ID, file_sort_key, list_skab_files

Manifest = dict[str, Any]

MANIFEST_VERSION = 1
SKAB = "skab"
FD001 = "cmapss_fd001"
DATASETS: tuple[str, ...] = (SKAB, FD001)
HASHES_FILENAME = "manifest_hashes.json"

SKAB_SPLITS: tuple[str, ...] = ("train", "validation", "test")
# Files per folder in (train, validation, test) order. anomaly-free is not here: always train.
SKAB_COUNTS: dict[str, tuple[int, int, int]] = {
    "other": (8, 3, 3),
    "valve1": (10, 3, 3),
    "valve2": (2, 1, 1),
}
SKAB_PROTOCOL: dict[str, int] = {
    "standardization_window_rows": 100,
    "unscored_prefix_rows": 100,
}

# Engines per lifetime band in each split.
FD001_RATIOS: dict[str, int] = {"fit": 3, "validation": 1, "calibration": 1}
FD001_SPLITS: tuple[str, ...] = tuple(FD001_RATIOS)
FD001_BAND_SIZE = sum(FD001_RATIOS.values())  # 5
FD001_ENGINES = 100
FD001_PROTOCOL: dict[str, Any] = {"band_size": FD001_BAND_SIZE, "ratios": FD001_RATIOS}
FD001_TEST_FILES: tuple[str, ...] = ("test_FD001.txt", "RUL_FD001.txt")

SPLIT_NAMES: dict[str, tuple[str, ...]] = {SKAB: SKAB_SPLITS, FD001: FD001_SPLITS}

_COMMON_KEYS = frozenset({"dataset", "version", "seed", "created", "protocol", "splits"})
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def manifest_filename(dataset: str) -> str:
    """File name of a dataset's manifest inside data/splits/."""
    return f"{dataset}.json"


def seeded_order[T: (str, int)](ids: Iterable[T], seed: int) -> list[T]:
    """Order ids by SHA-256 of "<seed>:<id>": looks random, depends only on seed and id."""
    return sorted(ids, key=lambda item: hashlib.sha256(f"{seed}:{item}".encode()).hexdigest())


def build_skab_manifest(file_ids: Iterable[str], seed: int, created: date) -> Manifest:
    """Assign SKAB files to train, validation and test, stratified by folder."""
    ids = list(file_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("SKAB file ids contain duplicates.")
    if ANOMALY_FREE_ID not in ids:
        raise ValueError(f"SKAB file ids must include {ANOMALY_FREE_ID!r}.")

    folders: dict[str, list[str]] = {}
    for file_id in ids:
        if file_id != ANOMALY_FREE_ID:
            folders.setdefault(file_id.split("/", 1)[0], []).append(file_id)

    found = {folder: len(members) for folder, members in folders.items()}
    expected = {folder: sum(counts) for folder, counts in SKAB_COUNTS.items()}
    if found != expected:
        raise ValueError(f"SKAB files per folder must be {expected}, found {found}.")

    splits: dict[str, list[str]] = {name: [] for name in SKAB_SPLITS}
    splits["train"].append(ANOMALY_FREE_ID)
    for folder, counts in SKAB_COUNTS.items():
        ordered = seeded_order(folders[folder], seed)
        start = 0
        for name, count in zip(SKAB_SPLITS, counts, strict=True):
            splits[name] += ordered[start : start + count]
            start += count

    return {
        "dataset": SKAB,
        "version": MANIFEST_VERSION,
        "seed": seed,
        "created": created.isoformat(),
        "protocol": dict(SKAB_PROTOCOL),
        "splits": {name: sorted(members, key=file_sort_key) for name, members in splits.items()},
    }


def fd001_bands(lifetimes: Mapping[int, int] | pd.Series) -> list[list[int]]:
    """Units sorted by (lifetime, unit), cut into consecutive bands of FD001_BAND_SIZE."""
    pairs = sorted((int(life), int(unit)) for unit, life in lifetimes.items())
    units = [unit for _, unit in pairs]
    return [units[i : i + FD001_BAND_SIZE] for i in range(0, len(units), FD001_BAND_SIZE)]


def build_fd001_manifest(
    lifetimes: Mapping[int, int] | pd.Series,
    seed: int,
    created: date,
    final_test: Mapping[str, str],
) -> Manifest:
    """Assign FD001 training engines to fit, validation and calibration, by lifetime band.

    lifetimes maps unit number to cycles to failure. final_test maps the official test and
    RUL file names to their SHA-256; those files are recorded, not split.
    """
    if len(lifetimes) != FD001_ENGINES:
        raise ValueError(f"Expected {FD001_ENGINES} engines, found {len(lifetimes)}.")

    splits: dict[str, list[int]] = {name: [] for name in FD001_SPLITS}
    for band in fd001_bands(lifetimes):
        ordered = seeded_order(band, seed)
        start = 0
        for name, count in FD001_RATIOS.items():
            splits[name] += ordered[start : start + count]
            start += count

    return {
        "dataset": FD001,
        "version": MANIFEST_VERSION,
        "seed": seed,
        "created": created.isoformat(),
        "protocol": {"band_size": FD001_BAND_SIZE, "ratios": dict(FD001_RATIOS)},
        "final_test": {name: final_test[name] for name in FD001_TEST_FILES},
        "splits": {name: sorted(members) for name, members in splits.items()},
    }


def read_source_hashes(source_path: Path, names: Iterable[str]) -> dict[str, str]:
    """Return the SHA-256 that a SOURCE.txt file records for each named file."""
    recorded: dict[str, str] = {}
    for line in Path(source_path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and _SHA256_PATTERN.fullmatch(parts[0]):
            recorded[parts[1]] = parts[0]
    wanted = list(names)
    missing = [name for name in wanted if name not in recorded]
    if missing:
        raise ValueError(f"{source_path}: no SHA-256 recorded for {missing}.")
    return {name: recorded[name] for name in wanted}


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_header(manifest: Manifest) -> str:
    """Check keys, scalar fields and protocol; return the dataset name."""
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object.")
    dataset = manifest.get("dataset")
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; expected one of {DATASETS}.")

    expected_keys = _COMMON_KEYS | ({"final_test"} if dataset == FD001 else set())
    if set(manifest) != expected_keys:
        raise ValueError(
            f"Manifest keys must be {sorted(expected_keys)}, found {sorted(manifest)}."
        )
    if not _is_int(manifest["version"]) or manifest["version"] != MANIFEST_VERSION:
        raise ValueError(f"Manifest version must be {MANIFEST_VERSION}.")
    if not _is_int(manifest["seed"]):
        raise ValueError("Manifest seed must be a whole number.")
    try:
        date.fromisoformat(manifest["created"])
    except (TypeError, ValueError) as error:
        raise ValueError("Manifest created must be a YYYY-MM-DD date.") from error

    protocol = SKAB_PROTOCOL if dataset == SKAB else FD001_PROTOCOL
    if manifest["protocol"] != protocol:
        raise ValueError(f"Manifest protocol must be {protocol}, found {manifest['protocol']}.")
    return dataset


def _check_id_lists(manifest: Manifest, dataset: str) -> list:
    """Check the split names, id types and that no id appears twice; return all ids."""
    splits = manifest["splits"]
    names = SPLIT_NAMES[dataset]
    if not isinstance(splits, dict) or set(splits) != set(names):
        raise ValueError(f"Manifest splits must be exactly {list(names)}.")

    all_ids: list = []
    for name in names:
        members = splits[name]
        if not isinstance(members, list):
            raise ValueError(f"Split {name!r} must be a list.")
        for member in members:
            valid = isinstance(member, str) if dataset == SKAB else _is_int(member)
            if not valid:
                raise ValueError(f"Split {name!r} has an id of the wrong type: {member!r}.")
        all_ids += members

    repeated = [item for item, count in Counter(all_ids).items() if count > 1]
    if repeated:
        raise ValueError(f"Ids listed more than once: {repeated}.")
    return all_ids


def _check_skab_counts(splits: Mapping[str, list[str]]) -> None:
    if ANOMALY_FREE_ID not in splits["train"]:
        raise ValueError(f"{ANOMALY_FREE_ID!r} must be in train.")
    for position, name in enumerate(SKAB_SPLITS):
        found = Counter(item.split("/", 1)[0] for item in splits[name] if item != ANOMALY_FREE_ID)
        expected = {folder: counts[position] for folder, counts in SKAB_COUNTS.items()}
        if dict(found) != expected:
            raise ValueError(f"Split {name!r} must hold {expected}, found {dict(found)}.")


def _check_fd001(manifest: Manifest) -> None:
    for name, per_band in FD001_RATIOS.items():
        expected = per_band * FD001_ENGINES // FD001_BAND_SIZE
        found = len(manifest["splits"][name])
        if found != expected:
            raise ValueError(f"Split {name!r} must hold {expected} engines, found {found}.")

    final_test = manifest["final_test"]
    if not isinstance(final_test, dict) or set(final_test) != set(FD001_TEST_FILES):
        raise ValueError(f"final_test must name exactly {list(FD001_TEST_FILES)}.")
    for name, digest in final_test.items():
        if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
            raise ValueError(f"final_test: {name} needs a lowercase SHA-256.")


def validate_manifest(manifest: Manifest, expected_ids: Iterable | None = None) -> None:
    """Raise ValueError unless the manifest is well formed.

    With expected_ids (the data listing), every one of them must be listed exactly once and
    no other id may appear. Without it, that check is skipped.
    """
    dataset = _check_header(manifest)
    all_ids = _check_id_lists(manifest, dataset)

    if expected_ids is not None:
        expected = set(expected_ids)
        missing = sorted(expected - set(all_ids))
        unknown = sorted(set(all_ids) - expected)
        if missing or unknown:
            raise ValueError(
                f"Manifest does not match the data listing. Missing: {missing or 'none'}. "
                f"Unknown: {unknown or 'none'}."
            )

    if dataset == SKAB:
        _check_skab_counts(manifest["splits"])
    else:
        _check_fd001(manifest)


def list_dataset_ids(dataset: str, data_dir: Path | None = None) -> list:
    """Ids present in the downloaded data: SKAB file ids or FD001 training unit numbers."""
    if dataset == SKAB:
        return list_skab_files(data_dir)
    if dataset == FD001:
        units = load_cmapss("FD001", "train", data_dir)["unit"].unique()
        return sorted(int(unit) for unit in units)
    raise ValueError(f"Unknown dataset {dataset!r}; expected one of {DATASETS}.")


def load_manifest(path: Path, expected_ids: Iterable | None) -> Manifest:
    """Read and validate a manifest. Pass expected_ids=None to skip the data-listing check."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_manifest(manifest, expected_ids)
    return manifest


def split_ids(manifest: Manifest, split: str) -> list:
    """A copy of the ids in one split."""
    if split not in manifest["splits"]:
        raise ValueError(f"Unknown split {split!r}; expected one of {list(manifest['splits'])}.")
    return list(manifest["splits"][split])


def write_manifest(manifest: Manifest, path: Path) -> None:
    """Validate, then write a new file with LF line endings. Never overwrites."""
    validate_manifest(manifest)
    text = json.dumps(manifest, indent=2) + "\n"
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def manifest_sha256(path: Path) -> str:
    """Hex SHA-256 of the manifest file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
