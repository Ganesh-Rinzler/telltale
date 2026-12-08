"""Tests for the SKAB exploration summaries. All frames are invented and built by hand."""

import math

import pandas as pd
import pytest

from telltale.data.skab_profile import (
    anomaly_segments,
    anomaly_summary,
    anomaly_transitions,
    changepoint_alignment,
    level_spread,
    normal_levels,
    sensor_shift,
    shift_by_group,
    time_index_summary,
)


def make_frame(
    anomaly: list[int],
    current: list[float] | None = None,
    changepoint: list[int] | None = None,
    seconds: list[int] | None = None,
) -> pd.DataFrame:
    rows = len(anomaly)
    seconds = seconds if seconds is not None else list(range(rows))
    index = pd.Timestamp("2000-01-01") + pd.to_timedelta(seconds, unit="s")
    return pd.DataFrame(
        {
            "current": current if current is not None else [1.0] * rows,
            "anomaly": anomaly,
            "changepoint": changepoint if changepoint is not None else [0] * rows,
        },
        index=pd.DatetimeIndex(index, name="datetime"),
    )


def test_time_index_regular():
    summary = time_index_summary(make_frame([0, 0, 0, 0]))
    assert summary["rows"] == 4
    assert summary["duration_s"] == 3
    assert summary["median_interval_s"] == 1
    assert summary["irregular_intervals"] == 0
    assert summary["duplicated_timestamps"] == 0
    assert summary["backward_steps"] == 0
    assert summary["missing_sensor_values"] == 0


def test_time_index_irregular_duplicated_backward_and_missing():
    # intervals: 1, 1, 0 (duplicate), 5, -1 (backward), 1, 1
    frame = make_frame(
        [0] * 8,
        current=[1.0, float("nan"), 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        seconds=[0, 1, 2, 2, 7, 6, 7, 8],
    )
    summary = time_index_summary(frame)
    assert summary["duration_s"] == 8
    assert summary["median_interval_s"] == 1
    assert summary["min_interval_s"] == -1
    assert summary["max_interval_s"] == 5
    assert summary["irregular_intervals"] == 3
    assert summary["duplicated_timestamps"] == 2  # seconds 2 and 7 each appear twice
    assert summary["backward_steps"] == 1
    assert summary["missing_sensor_values"] == 1


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([0, 0, 0], []),
        ([1, 1, 1], [(0, 3)]),
        ([1, 0, 0], [(0, 1)]),
        ([0, 1, 1, 0], [(1, 3)]),
        ([0, 0, 1], [(2, 3)]),
        ([0, 1, 0, 1, 1], [(1, 2), (3, 5)]),
    ],
)
def test_anomaly_segments(flags, expected):
    assert anomaly_segments(pd.Series(flags)) == expected


def test_anomaly_segments_rejects_other_values():
    with pytest.raises(ValueError, match="0 and 1"):
        anomaly_segments(pd.Series([0, 2]))


def test_anomaly_summary():
    summary = anomaly_summary(make_frame([0, 0, 1, 1, 0], seconds=[0, 2, 5, 6, 7]))
    assert summary["anomalous_rows"] == 2
    assert summary["anomaly_share"] == pytest.approx(0.4)
    assert summary["segments"] == 1
    assert summary["segment_lengths"] == [2]
    assert summary["prefix_rows"] == 2
    assert summary["prefix_seconds"] == 5


def test_anomaly_summary_without_anomaly():
    summary = anomaly_summary(make_frame([0, 0]))
    assert summary["segments"] == 0
    assert summary["prefix_rows"] is None
    assert summary["prefix_seconds"] is None


def test_sensor_shift_by_hand():
    # normal 1, 3: mean 2, sample std sqrt(2). anomalous 6, 6: mean 6.
    table = sensor_shift(make_frame([0, 0, 1, 1], current=[1.0, 3.0, 6.0, 6.0]))
    row = table.loc["current"]
    assert row["normal_mean"] == 2
    assert row["anomaly_mean"] == 6
    assert row["shift"] == pytest.approx(4 / math.sqrt(2))


def test_sensor_shift_is_nan_when_undefined():
    flat = sensor_shift(make_frame([0, 0, 1], current=[5.0, 5.0, 9.0]))
    assert math.isnan(flat.loc["current", "shift"])
    no_anomaly = sensor_shift(make_frame([0, 0], current=[1.0, 2.0]))
    assert math.isnan(no_anomaly.loc["current", "shift"])


def test_shift_by_group_works_inside_each_file():
    # Same shape at very different levels: both files shift up by the same number of stds.
    files = {
        "valve1/0": make_frame([0, 0, 1], current=[1.0, 3.0, 4.0]),
        "valve1/1": make_frame([0, 0, 1], current=[101.0, 103.0, 104.0]),
        "other/1": make_frame([0, 0, 1], current=[1.0, 3.0, 0.0]),
    }
    table = shift_by_group(files)
    valve = table.loc[("valve1", "current")]
    assert valve["files"] == 2
    assert valve["median"] == pytest.approx(2 / math.sqrt(2))
    assert valve["min"] == pytest.approx(valve["max"])
    assert (valve["up"], valve["down"]) == (2, 0)
    other = table.loc[("other", "current")]
    assert (other["up"], other["down"]) == (0, 1)


def test_normal_levels_use_normal_rows_only():
    files = {
        "valve1/0": make_frame([0, 0, 1], current=[1.0, 3.0, 100.0]),
        "valve2/0": make_frame([0, 0, 1], current=[11.0, 13.0, -100.0]),
    }
    levels = normal_levels(files)
    assert levels["file_id"].tolist() == ["valve1/0", "valve2/0"]
    assert levels["group"].tolist() == ["valve1", "valve2"]
    assert levels["rows"].tolist() == [2, 2]
    assert levels["mean"].tolist() == [2, 12]

    spread = level_spread(levels).loc["current"]
    assert spread["lowest_file_mean"] == 2
    assert spread["highest_file_mean"] == 12
    assert spread["std_of_file_means"] == pytest.approx(10 / math.sqrt(2))
    assert spread["median_within_file_std"] == pytest.approx(math.sqrt(2))
    assert spread["ratio"] == pytest.approx(5)


def test_anomaly_transitions_skip_file_edges():
    assert anomaly_transitions(pd.Series([0, 1, 1, 0])) == [(1, "start"), (3, "end")]
    assert anomaly_transitions(pd.Series([1, 1, 0])) == [(2, "end")]
    assert anomaly_transitions(pd.Series([0, 1, 1])) == [(1, "start")]


def test_changepoint_alignment():
    #            position: 0  1  2  3  4  5  6  7  8  9
    frame = make_frame(
        [0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
        changepoint=[0, 0, 1, 0, 1, 0, 0, 1, 0, 0],
    )
    changepoints, transitions = changepoint_alignment(frame)
    assert changepoints["position"].tolist() == [2, 4, 7]
    assert changepoints["anomaly"].tolist() == [1, 1, 0]
    assert changepoints["kind"].tolist() == ["start", "start", "end"]
    assert changepoints["offset_rows"].tolist() == [0, 2, 1]
    assert transitions["position"].tolist() == [2, 6]
    assert transitions["offset_rows"].tolist() == [0, 1]


def test_changepoint_alignment_without_partner():
    changepoints, transitions = changepoint_alignment(make_frame([0, 0, 0], changepoint=[0, 1, 0]))
    assert len(changepoints) == 1
    assert pd.isna(changepoints.loc[0, "offset_rows"])
    assert transitions.empty

    changepoints, transitions = changepoint_alignment(make_frame([0, 1, 0]))
    assert changepoints.empty
    assert transitions["offset_rows"].isna().all()
