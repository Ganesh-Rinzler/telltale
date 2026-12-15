"""Load NASA C-MAPSS training files into DataFrames with uncapped remaining-useful-life labels.

Each row is one operating cycle of one engine. The files are whitespace-separated, have
trailing spaces and no header. Train engines run to failure. No RUL cap is applied here: that
is a Stage 2 modelling choice.

Test data is not loaded here. The official test recordings and their true RUL file have one
entry point, telltale.data.final_test, used only for final scoring; asking this module for the
test split raises.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from telltale.config import CMAPSS_RAW_DIR

SUBSETS: tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004")
SPLITS: tuple[str, ...] = ("train", "test")

INDEX_COLUMNS: list[str] = ["unit", "cycle"]
FEATURE_COLUMNS: list[str] = [f"setting_{i}" for i in range(1, 4)] + [
    f"sensor_{i}" for i in range(1, 22)
]
COLUMNS: list[str] = [*INDEX_COLUMNS, *FEATURE_COLUMNS]  # the 26 raw columns
OUTPUT_COLUMNS: list[str] = [*COLUMNS, "rul"]


TEST_DATA_MESSAGE = (
    "C-MAPSS test data is only available through telltale.data.final_test.load_final_test; "
    "it is used once, for final scoring."
)


def _resolve_dir(data_dir: Path | None) -> Path:
    return Path(data_dir) if data_dir is not None else CMAPSS_RAW_DIR


def read_table(path: Path, usecols: list[int] | None = None) -> pd.DataFrame:
    """Read a headerless whitespace-separated file, optionally only some columns."""
    if not path.is_file():
        raise FileNotFoundError(
            f"C-MAPSS file not found: {path}. Run scripts/download_cmapss.py first."
        )
    return pd.read_csv(path, sep=r"\s+", header=None, usecols=usecols)


def read_cycle_file(path: Path) -> pd.DataFrame:
    """Read a cycle file into the 26 named columns, sorted by unit and cycle (no RUL)."""
    df = read_table(path)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: expected {len(COLUMNS)} columns, found {df.shape[1]}.")
    df.columns = COLUMNS
    if df.isna().any().any():
        raise ValueError(f"{path.name}: contains missing values (is a row cut short?).")
    for column in INDEX_COLUMNS:
        if not pd.api.types.is_integer_dtype(df[column]):
            raise ValueError(f"{path.name}: column {column!r} must contain whole numbers.")
    df = df.astype(
        {**dict.fromkeys(INDEX_COLUMNS, "int64"), **dict.fromkeys(FEATURE_COLUMNS, "float64")}
    )
    if df.duplicated(INDEX_COLUMNS).any():
        raise ValueError(f"{path.name}: the same unit and cycle appears more than once.")
    return df.sort_values(INDEX_COLUMNS, ignore_index=True)


def _validate_request(subset: str, split: str) -> None:
    if subset not in SUBSETS:
        raise ValueError(f"Unknown subset {subset!r}; expected one of {SUBSETS}.")
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}.")
    if split == "test":
        raise ValueError(TEST_DATA_MESSAGE)


def count_units(subset: str = "FD001", split: str = "train", data_dir: Path | None = None) -> int:
    """Number of engines in a training cycle file, reading only its unit column."""
    _validate_request(subset, split)
    path = _resolve_dir(data_dir) / f"{split}_{subset}.txt"
    units = read_table(path, usecols=[0]).iloc[:, 0]
    if not pd.api.types.is_integer_dtype(units):
        raise ValueError(f"{path.name}: column 'unit' must contain whole numbers.")
    return int(units.nunique())


def load_cmapss(
    subset: str = "FD001", split: str = "train", data_dir: Path | None = None
) -> pd.DataFrame:
    """Load one subset's training file with columns unit, cycle, settings, sensors and rul."""
    _validate_request(subset, split)
    df = read_cycle_file(_resolve_dir(data_dir) / f"{split}_{subset}.txt")
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = (last_cycle - df["cycle"]).astype("int64")
    return df[OUTPUT_COLUMNS]
