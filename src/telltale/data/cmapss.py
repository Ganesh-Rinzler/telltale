"""Load NASA C-MAPSS files into DataFrames with uncapped remaining-useful-life (RUL) labels.

Each row is one operating cycle of one engine. The files are whitespace-separated, have
trailing spaces and no header. Train engines run to failure; test recordings stop earlier and
RUL_FDxxx.txt gives the true RUL at each test engine's last recorded cycle, one line per unit
in ascending unit order. No RUL cap is applied here: that is a Stage 2 modelling choice.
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


def _resolve_dir(data_dir: Path | None) -> Path:
    return Path(data_dir) if data_dir is not None else CMAPSS_RAW_DIR


def _read_table(path: Path, usecols: list[int] | None = None) -> pd.DataFrame:
    """Read a headerless whitespace-separated file, optionally only some columns."""
    if not path.is_file():
        raise FileNotFoundError(
            f"C-MAPSS file not found: {path}. Run scripts/download_cmapss.py first."
        )
    return pd.read_csv(path, sep=r"\s+", header=None, usecols=usecols)


def _read_cycles(path: Path) -> pd.DataFrame:
    """Read a train/test file into the 26 named columns, sorted by unit and cycle."""
    df = _read_table(path)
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


def _read_true_rul(path: Path, units: list[int]) -> pd.Series:
    """Read RUL_FDxxx.txt as a Series indexed by unit; line i belongs to the i-th smallest unit."""
    table = _read_table(path)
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


def _validate_request(subset: str, split: str) -> None:
    if subset not in SUBSETS:
        raise ValueError(f"Unknown subset {subset!r}; expected one of {SUBSETS}.")
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}.")


def count_units(subset: str = "FD001", split: str = "train", data_dir: Path | None = None) -> int:
    """Number of engines in a cycle file, reading only its unit column.

    Use this to size the test set without loading its sensor values or the true RUL file.
    """
    _validate_request(subset, split)
    path = _resolve_dir(data_dir) / f"{split}_{subset}.txt"
    units = _read_table(path, usecols=[0]).iloc[:, 0]
    if not pd.api.types.is_integer_dtype(units):
        raise ValueError(f"{path.name}: column 'unit' must contain whole numbers.")
    return int(units.nunique())


def load_cmapss(
    subset: str = "FD001", split: str = "train", data_dir: Path | None = None
) -> pd.DataFrame:
    """Load one C-MAPSS subset and split with columns unit, cycle, settings, sensors and rul."""
    _validate_request(subset, split)
    root = _resolve_dir(data_dir)

    df = _read_cycles(root / f"{split}_{subset}.txt")
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    rul = last_cycle - df["cycle"]

    if split == "test":
        units = sorted(int(unit) for unit in df["unit"].unique())
        true_last_rul = _read_true_rul(root / f"RUL_{subset}.txt", units)
        rul = rul + df["unit"].map(true_last_rul)

    df["rul"] = rul.astype("int64")
    return df[OUTPUT_COLUMNS]
