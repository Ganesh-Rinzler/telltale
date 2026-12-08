"""Load SKAB CSV files into DataFrames with one fixed, validated schema.

Each file is one experiment: a semicolon-separated CSV with a datetime column, 8 sensors and
two labels (anomaly, changepoint). The anomaly-free file has no label columns; the loader adds
them as 0 so every file has the same schema.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from telltale.config import SKAB_RAW_DIR

TIME_COLUMN = "datetime"

# Raw header name -> snake_case name, in output order.
SENSOR_COLUMNS: dict[str, str] = {
    "Accelerometer1RMS": "accelerometer1_rms",
    "Accelerometer2RMS": "accelerometer2_rms",
    "Current": "current",
    "Pressure": "pressure",
    "Temperature": "temperature",
    "Thermocouple": "thermocouple",
    "Voltage": "voltage",
    "Volume Flow RateRMS": "volume_flow_rate_rms",
}
LABEL_COLUMNS: tuple[str, ...] = ("anomaly", "changepoint")

RAW_COLUMNS: frozenset[str] = frozenset({TIME_COLUMN, *SENSOR_COLUMNS, *LABEL_COLUMNS})
OUTPUT_COLUMNS: list[str] = [*SENSOR_COLUMNS.values(), *LABEL_COLUMNS]

ANOMALY_FREE_ID = "anomaly-free/anomaly-free"


def _resolve_dir(data_dir: Path | None) -> Path:
    return Path(data_dir) if data_dir is not None else SKAB_RAW_DIR


def file_sort_key(file_id: str) -> tuple[str, int, int, str]:
    """Sort by folder, then numeric stems by value (2 before 10), then other stems by name."""
    folder, stem = file_id.split("/", 1)
    if stem.isdigit():
        return (folder, 0, int(stem), "")
    return (folder, 1, 0, stem)


def list_skab_files(data_dir: Path | None = None) -> list[str]:
    """Return file ids like "valve1/0" for every <subfolder>/<name>.csv, in a stable order."""
    root = _resolve_dir(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"SKAB data folder not found: {root}. Run scripts/download_skab.py first."
        )
    file_ids = [f"{path.parent.name}/{path.stem}" for path in root.glob("*/*.csv")]
    return sorted(file_ids, key=file_sort_key)


def _validate_columns(columns: pd.Index, file_id: str) -> None:
    """Raise ValueError unless the header is exactly the expected set of raw columns."""
    expected = set(RAW_COLUMNS)
    if file_id == ANOMALY_FREE_ID:
        expected -= set(LABEL_COLUMNS)
    found = set(columns)
    missing = sorted(expected - found)
    unexpected = sorted(found - expected)
    if missing or unexpected:
        raise ValueError(
            f"SKAB file {file_id!r} has unexpected columns. "
            f"Missing: {missing or 'none'}. Unexpected: {unexpected or 'none'}."
        )


def load_skab_file(file_id: str, data_dir: Path | None = None) -> pd.DataFrame:
    """Load one SKAB file: datetime index, 8 float sensors (snake_case), int anomaly/changepoint."""
    root = _resolve_dir(data_dir)
    if file_id not in list_skab_files(root):
        raise ValueError(f"Unknown SKAB file id {file_id!r} in {root}. See list_skab_files().")

    df = pd.read_csv(root / f"{file_id}.csv", sep=";")
    _validate_columns(df.columns, file_id)

    if file_id == ANOMALY_FREE_ID:
        for label in LABEL_COLUMNS:
            df[label] = 0

    df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN], format="ISO8601")
    df = df.set_index(TIME_COLUMN).rename(columns=SENSOR_COLUMNS)

    sensors = list(SENSOR_COLUMNS.values())
    df[sensors] = df[sensors].astype("float64")
    df[list(LABEL_COLUMNS)] = df[list(LABEL_COLUMNS)].astype("int64")

    for label in LABEL_COLUMNS:
        bad = sorted({int(value) for value in df[label].unique()} - {0, 1})
        if bad:
            raise ValueError(f"SKAB file {file_id!r}: {label} must be 0 or 1, found {bad}.")

    return df[OUTPUT_COLUMNS]
