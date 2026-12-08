"""Tests for telltale.data.cmapss on synthetic fixtures (tests/fixtures/cmapss). Never real data.

Fixture layout: train units 1, 2, 3 run 4, 3 and 5 cycles; test units 1 and 2 stop after 3 and
4 cycles; RUL_FD001.txt holds 10 and 7.
"""

from pathlib import Path

import pytest

from telltale.data.cmapss import count_units, load_cmapss

FIXTURES = Path(__file__).parent / "fixtures" / "cmapss"

EXPECTED_COLUMNS = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
    + ["rul"]
)


def _row(unit: int, cycle: int, n_values: int = 24) -> str:
    """One invented raw line: unit, cycle and n_values numbers, with trailing spaces."""
    return " ".join([str(unit), str(cycle), *["1.0"] * n_values]) + "  \n"


def _write(folder: Path, name: str, lines: list[str]) -> None:
    (folder / name).write_text("".join(lines), encoding="ascii")


# --- schema ---


@pytest.mark.parametrize("split", ["train", "test"])
def test_columns_and_dtypes(split: str) -> None:
    df = load_cmapss("FD001", split, FIXTURES)
    assert list(df.columns) == EXPECTED_COLUMNS
    for column in ("unit", "cycle", "rul"):
        assert df[column].dtype == "int64", column
    for column in EXPECTED_COLUMNS[2:-1]:
        assert df[column].dtype == "float64", column


def test_values_land_in_the_right_columns() -> None:
    first = load_cmapss("FD001", "train", FIXTURES).iloc[0]
    assert (first["unit"], first["cycle"]) == (1, 1)
    assert first["setting_3"] == 100.0
    assert first["sensor_1"] == pytest.approx(101.01)
    assert first["sensor_21"] == pytest.approx(101.21)


# --- RUL arithmetic ---


def test_train_rul_counts_down_to_zero_per_unit() -> None:
    df = load_cmapss("FD001", "train", FIXTURES)
    assert df["unit"].tolist() == [1] * 4 + [2] * 3 + [3] * 5
    assert df["rul"].tolist() == [3, 2, 1, 0] + [2, 1, 0] + [4, 3, 2, 1, 0]


def test_test_rul_adds_true_rul_at_last_cycle() -> None:
    df = load_cmapss("FD001", "test", FIXTURES)
    assert df["unit"].tolist() == [1] * 3 + [2] * 4
    assert df["rul"].tolist() == [12, 11, 10] + [10, 9, 8, 7]


def test_rows_sorted_and_rul_lines_follow_ascending_unit_order(tmp_path: Path) -> None:
    # Unit 2 comes first in the file; the first RUL line must still belong to unit 1.
    _write(tmp_path, "test_FD001.txt", [_row(2, 2), _row(2, 1), _row(1, 1)])
    _write(tmp_path, "RUL_FD001.txt", ["50\n", "90\n"])
    df = load_cmapss("FD001", "test", tmp_path)
    assert df[["unit", "cycle", "rul"]].values.tolist() == [[1, 1, 50], [2, 1, 91], [2, 2, 90]]


def test_rul_is_not_capped(tmp_path: Path) -> None:
    _write(tmp_path, "train_FD001.txt", [_row(1, cycle) for cycle in range(1, 201)])
    assert load_cmapss("FD001", "train", tmp_path)["rul"].max() == 199


# --- errors ---


@pytest.mark.parametrize("lines", [["10\n"], ["10\n", "7\n", "3\n"]])
def test_rul_file_length_mismatch(tmp_path: Path, lines: list[str]) -> None:
    _write(tmp_path, "test_FD001.txt", [_row(1, 1), _row(2, 1)])
    _write(tmp_path, "RUL_FD001.txt", lines)
    with pytest.raises(ValueError, match="2 units"):
        load_cmapss("FD001", "test", tmp_path)


@pytest.mark.parametrize("n_values", [23, 25])
def test_wrong_column_count(tmp_path: Path, n_values: int) -> None:
    _write(tmp_path, "train_FD001.txt", [_row(1, 1, n_values)])
    with pytest.raises(ValueError, match=f"expected 26 columns, found {n_values + 2}"):
        load_cmapss("FD001", "train", tmp_path)


def test_short_row_rejected(tmp_path: Path) -> None:
    _write(tmp_path, "train_FD001.txt", [_row(1, 1), _row(1, 2, 20)])
    with pytest.raises(ValueError, match="missing values"):
        load_cmapss("FD001", "train", tmp_path)


def test_duplicate_cycle_rejected(tmp_path: Path) -> None:
    _write(tmp_path, "train_FD001.txt", [_row(1, 1), _row(1, 1)])
    with pytest.raises(ValueError, match="more than once"):
        load_cmapss("FD001", "train", tmp_path)


@pytest.mark.parametrize(("subset", "split"), [("FD005", "train"), ("FD001", "validation")])
def test_bad_subset_or_split(subset: str, split: str) -> None:
    with pytest.raises(ValueError, match="Unknown"):
        load_cmapss(subset, split, FIXTURES)


def test_missing_file_points_to_download_script(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_cmapss.py"):
        load_cmapss("FD001", "train", tmp_path)


# --- unit count ---


@pytest.mark.parametrize(("split", "expected"), [("train", 3), ("test", 2)])
def test_count_units(split: str, expected: int) -> None:
    assert count_units("FD001", split, FIXTURES) == expected


def test_count_units_needs_only_the_unit_column(tmp_path: Path) -> None:
    # No RUL file, and the other columns are not even numbers.
    _write(tmp_path, "test_FD001.txt", ["1 x y\n", "1 x y\n", "4 x y\n"])
    assert count_units("FD001", "test", tmp_path) == 2


def test_count_units_bad_split() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        count_units("FD001", "validation", FIXTURES)
