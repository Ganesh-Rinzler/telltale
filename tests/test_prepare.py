"""Tests for file preparation under protocol C, on synthetic frames."""

import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.prepare import prepare_files, sensors_only

WINDOW = 5


def frame(values: list[float], labels: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"a": values, "anomaly": labels, "changepoint": [0] * len(values)})


def test_sensors_only_drops_labels():
    assert list(sensors_only(frame([1.0, 2.0], [0, 1]))) == ["a"]


def test_prepare_standardizes_with_the_first_window_and_keeps_all_labels():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    labels = [0, 0, 0, 0, 0, 1, 1]
    prepared = prepare_files({"f": frame(values, labels)}, WINDOW, pd.Series({"a": 0.1}))
    standardized, scored, all_labels = prepared["f"]
    # Window rows 1..5: mean 3, std sqrt(2.5). Row 5 (value 6): (6 - 3) / sqrt(2.5).
    assert standardized["a"].iloc[5] == pytest.approx(3 / np.sqrt(2.5))
    assert list(scored) == [False] * 5 + [True] * 2
    assert list(all_labels) == labels  # all rows, not masked: the caller masks
