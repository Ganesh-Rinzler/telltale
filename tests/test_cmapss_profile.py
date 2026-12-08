"""Tests for the C-MAPSS exploration summaries. All frames are invented and built by hand."""

import math

import pandas as pd
import pytest

from telltale.data.cmapss_profile import (
    column_variability,
    correlated_groups,
    engine_lifetimes,
    median_engine_correlation,
    summarize_trends,
    trend_by_engine,
)


def make_engines() -> pd.DataFrame:
    """Two engines of 4 and 3 cycles.

    sensor_1 rises towards failure (curved), sensor_2 falls, sensor_3 never changes.
    """
    return pd.DataFrame(
        {
            "unit": [1, 1, 1, 1, 2, 2, 2],
            "cycle": [1, 2, 3, 4, 1, 2, 3],
            "sensor_1": [1.0, 2.0, 4.0, 8.0, 10.0, 11.0, 15.0],
            "sensor_2": [9.0, 7.0, 6.0, 1.0, 5.0, 4.0, 3.0],
            "sensor_3": [2.0] * 7,
            "rul": [3, 2, 1, 0, 2, 1, 0],
        }
    )


def test_engine_lifetimes() -> None:
    assert engine_lifetimes(make_engines()).to_dict() == {1: 4, 2: 3}


def test_column_variability() -> None:
    table = column_variability(make_engines())
    assert table.index.tolist() == ["sensor_1", "sensor_2", "sensor_3"]
    flat = table.loc["sensor_3"]
    assert flat["distinct"] == 1
    assert flat["std"] == 0
    assert flat["top_value_share"] == 1
    assert table.loc["sensor_1", "distinct"] == 7
    assert (table.loc["sensor_1", "min"], table.loc["sensor_1", "max"]) == (1, 15)


def test_trend_by_engine_signs_and_constant_column() -> None:
    table = trend_by_engine(make_engines())
    assert table.index.tolist() == [1, 2]
    assert table["sensor_1"].tolist() == pytest.approx([-1, -1])  # rank-based: curve is fine
    assert table["sensor_2"].tolist() == pytest.approx([1, 1])
    assert table["sensor_3"].isna().all()


def test_summarize_trends() -> None:
    per_engine = pd.DataFrame(
        {"steady": [-0.9, -0.7, -0.8], "mixed": [0.1, -0.3, 0.2], "flat": [math.nan] * 3}
    )
    table = summarize_trends(per_engine)
    assert table.index.tolist() == ["steady", "mixed", "flat"]
    assert table.loc["steady", "median_abs"] == pytest.approx(0.8)
    assert (table.loc["steady", "rises"], table.loc["steady", "falls"]) == (3, 0)
    assert table.loc["mixed", "median"] == pytest.approx(0.1)
    assert table.loc["mixed", "agreement"] == pytest.approx(2 / 3)
    assert table.loc["flat", "engines"] == 0
    assert math.isnan(table.loc["flat", "agreement"])


def test_median_engine_correlation_ignores_level_differences() -> None:
    # Inside each engine the two sensors move oppositely; pooled, the levels make them agree.
    frame = pd.DataFrame(
        {
            "unit": [1, 1, 1, 2, 2, 2],
            "sensor_1": [1.0, 2.0, 3.0, 101.0, 102.0, 103.0],
            "sensor_2": [3.0, 2.0, 1.0, 103.0, 102.0, 101.0],
        }
    )
    columns = ["sensor_1", "sensor_2"]
    assert frame[columns].corr().loc["sensor_1", "sensor_2"] > 0.99
    assert median_engine_correlation(frame, columns).loc["sensor_1", "sensor_2"] == pytest.approx(
        -1
    )


def test_correlated_groups() -> None:
    columns = ["a", "b", "c", "d", "e"]
    corr = pd.DataFrame(0.0, index=columns, columns=columns)
    for first, second, value in [("a", "b", 0.85), ("b", "c", -0.85), ("d", "e", 0.95)]:
        corr.loc[first, second] = corr.loc[second, first] = value
    assert correlated_groups(corr, 0.8) == [["a", "b", "c"], ["d", "e"]]
    assert correlated_groups(corr, 0.9) == [["d", "e"], ["a"], ["b"], ["c"]]


def test_correlated_groups_nan_links_nothing() -> None:
    columns = ["a", "b"]
    corr = pd.DataFrame(math.nan, index=columns, columns=columns)
    assert correlated_groups(corr, 0.5) == [["a"], ["b"]]
