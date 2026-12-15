"""The only code path that loads the FD001 test data and its true RUL file.

Use it for final scoring only, once (Stage 2, TAT-53). The ordinary loader in
telltale.data.cmapss refuses the test split. Before anything is parsed, the bytes of both files
are hashed and compared with the SHA-256 values frozen in data/splits/cmapss_fd001.json, so a
swapped or edited file is caught. A test scans src/ and scripts/ so that only final-scoring
scripts import this module.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from telltale.config import CMAPSS_RAW_DIR, SPLITS_DIR
from telltale.data import splits
from telltale.data.cmapss import OUTPUT_COLUMNS, read_cycle_file, read_table

CYCLE_FILE = "test_FD001.txt"
RUL_FILE = "RUL_FD001.txt"


def pinned_hashes(manifest_path: Path | None = None) -> dict[str, str]:
    """The SHA-256 of the two test files, as frozen in the FD001 manifest."""
    path = manifest_path or SPLITS_DIR / splits.manifest_filename(splits.FD001)
    manifest = splits.load_manifest(path, expected_ids=None)
    return dict(manifest["final_test"])


def _check_bytes(root: Path, pinned: Mapping[str, str]) -> None:
    """Raise unless each file exists and its bytes hash to the pinned value. Nothing is parsed."""
    for name in (CYCLE_FILE, RUL_FILE):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(
                f"C-MAPSS file not found: {path}. Run scripts/download_cmapss.py first."
            )
        if name not in pinned:
            raise ValueError(f"No pinned SHA-256 for {name}.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != pinned[name]:
            raise ValueError(f"{name} does not match the SHA-256 frozen in the manifest.")


def _read_true_rul(path: Path, units: list[int]) -> pd.Series:
    """Read the RUL file as a Series indexed by unit; line i belongs to the i-th smallest unit."""
    table = read_table(path)
    if table.shape[1] != 1:
        raise ValueError(f"{path.name}: expected 1 column, found {table.shape[1]}.")
    values = table.iloc[:, 0]
    if not pd.api.types.is_integer_dtype(values) or (values < 0).any():
        raise ValueError(f"{path.name}: RUL values must be non-negative whole numbers.")
    if len(values) != len(units):
        raise ValueError(
            f"{path.name}: has {len(values)} RUL values but the test file has {len(units)} units."
        )
    return pd.Series(values.to_numpy(), index=units)


def load_final_test(
    data_dir: Path | None = None, pinned: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """Load the FD001 test recordings with the true, uncapped RUL at every cycle.

    Columns are those of load_cmapss. Each test engine stops before failure; the RUL file gives
    the true RUL at its last recorded cycle, and earlier cycles add the distance to it.
    pinned maps the two file names to SHA-256 values; the default reads the frozen manifest.
    """
    root = Path(data_dir) if data_dir is not None else CMAPSS_RAW_DIR
    _check_bytes(root, pinned if pinned is not None else pinned_hashes())

    df = read_cycle_file(root / CYCLE_FILE)
    units = sorted(int(unit) for unit in df["unit"].unique())
    true_last_rul = _read_true_rul(root / RUL_FILE, units)
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = (last_cycle - df["cycle"] + df["unit"].map(true_last_rul)).astype("int64")
    return df[OUTPUT_COLUMNS]
