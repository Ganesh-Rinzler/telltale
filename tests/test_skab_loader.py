"""Tests for telltale.data.skab on synthetic fixtures (tests/fixtures/skab*). Never real data."""

from pathlib import Path

import pandas as pd
import pytest

from telltale.data.skab import OUTPUT_COLUMNS, list_skab_files, load_skab_file

FIXTURES = Path(__file__).parent / "fixtures"
GOOD = FIXTURES / "skab"
BAD = FIXTURES / "skab_bad"

SENSORS = [
    "accelerometer1_rms",
    "accelerometer2_rms",
    "current",
    "pressure",
    "temperature",
    "thermocouple",
    "voltage",
    "volume_flow_rate_rms",
]


# --- list_skab_files ---


def test_list_returns_ids_in_folder_then_numeric_order() -> None:
    assert list_skab_files(GOOD) == [
        "anomaly-free/anomaly-free",
        "valve1/0",
        "valve1/2",
        "valve1/10",
        "valve2/2",
    ]


def test_list_missing_folder_points_to_download_script(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_skab.py"):
        list_skab_files(tmp_path / "does-not-exist")


# --- load_skab_file: schema ---


def test_load_columns_are_snake_case_in_fixed_order() -> None:
    df = load_skab_file("valve1/0", GOOD)
    assert list(df.columns) == [*SENSORS, "anomaly", "changepoint"]
    assert list(df.columns) == OUTPUT_COLUMNS


def test_load_dtypes() -> None:
    df = load_skab_file("valve1/0", GOOD)
    for sensor in SENSORS:
        assert df[sensor].dtype == "float64", sensor
    assert df["anomaly"].dtype == "int64"
    assert df["changepoint"].dtype == "int64"


def test_load_index_is_parsed_datetime() -> None:
    df = load_skab_file("valve1/0", GOOD)
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.name == "datetime"
    assert df.index[0] == pd.Timestamp("2020-01-01 00:00:00")
    assert len(df) == 5


# --- load_skab_file: values ---


def test_load_preserves_labels_row_by_row() -> None:
    df = load_skab_file("valve1/0", GOOD)
    assert df["anomaly"].tolist() == [0, 0, 1, 1, 0]
    assert df["changepoint"].tolist() == [0, 0, 1, 0, 0]


def test_load_preserves_sensor_values() -> None:
    df = load_skab_file("valve1/0", GOOD)
    assert df["voltage"].tolist() == [230.0, 231.0, 229.0, 228.0, 230.0]
    assert df.loc["2020-01-01 00:00:02", "volume_flow_rate_rms"] == 20.0


def test_load_anomaly_free_gets_zero_labels_and_same_schema() -> None:
    df = load_skab_file("anomaly-free/anomaly-free", GOOD)
    assert list(df.columns) == OUTPUT_COLUMNS
    assert df["anomaly"].tolist() == [0, 0, 0, 0]
    assert df["changepoint"].tolist() == [0, 0, 0, 0]
    assert df["anomaly"].dtype == "int64"


# --- load_skab_file: errors ---


def test_load_missing_column_names_it() -> None:
    with pytest.raises(ValueError, match="Pressure"):
        load_skab_file("valve1/0", BAD)


def test_load_short_header_rejected_outside_anomaly_free() -> None:
    with pytest.raises(ValueError, match="anomaly"):
        load_skab_file("valve1/1", BAD)


def test_load_rejects_label_outside_0_1() -> None:
    with pytest.raises(ValueError, match=r"must be 0 or 1, found \[2\]"):
        load_skab_file("valve1/2", BAD)


@pytest.mark.parametrize("file_id", ["valve1/99", "valve3/0", "../skab/valve1/0", "valve1"])
def test_load_unknown_id_rejected(file_id: str) -> None:
    with pytest.raises(ValueError, match="Unknown SKAB file id"):
        load_skab_file(file_id, GOOD)
