"""Descriptive summaries of SKAB files for exploration. No detectors, thresholds or scores.

Every function takes frames in the shape `load_skab_file` returns: a datetime index, sensor
columns and the int labels `anomaly` and `changepoint`. Positions are row numbers from 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from telltale.data.skab import LABEL_COLUMNS


def _sensors(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column not in LABEL_COLUMNS]


def _group(file_id: str) -> str:
    return file_id.split("/", 1)[0]


def time_index_summary(df: pd.DataFrame) -> dict[str, float]:
    """Row count, time span, sampling intervals, repeated or backward timestamps, missing sensors.

    Intervals are between consecutive rows in file order. "Irregular" means different from the
    file's own median interval.
    """
    index = df.index
    intervals = pd.Series(index[1:] - index[:-1]).dt.total_seconds()
    median = intervals.median()
    return {
        "rows": len(df),
        "duration_s": (index.max() - index.min()).total_seconds(),
        "median_interval_s": median,
        "min_interval_s": intervals.min(),
        "max_interval_s": intervals.max(),
        "irregular_intervals": int((intervals != median).sum()),
        "duplicated_timestamps": int(index.duplicated().sum()),
        "backward_steps": int((intervals < 0).sum()),
        "missing_sensor_values": int(df[_sensors(df)].isna().sum().sum()),
    }


def anomaly_segments(anomaly: pd.Series) -> list[tuple[int, int]]:
    """Contiguous runs of 1 as (first position, position after the last)."""
    flags = np.asarray(anomaly)
    if not np.isin(flags, (0, 1)).all():
        raise ValueError("anomaly must contain only 0 and 1.")
    steps = np.diff(np.concatenate(([0], flags.astype("int64"), [0])))
    starts = np.flatnonzero(steps == 1)
    ends = np.flatnonzero(steps == -1)
    return [(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]


def anomaly_summary(df: pd.DataFrame) -> dict[str, object]:
    """Anomaly share, segments and the normal stretch before the first anomaly.

    The prefix values are None for a file with no anomalous row.
    """
    segments = anomaly_segments(df["anomaly"])
    prefix_rows = segments[0][0] if segments else None
    prefix_seconds = (
        (df.index[prefix_rows] - df.index[0]).total_seconds() if prefix_rows is not None else None
    )
    return {
        "rows": len(df),
        "anomalous_rows": int(df["anomaly"].sum()),
        "anomaly_share": float(df["anomaly"].mean()),
        "segments": len(segments),
        "segment_lengths": [end - start for start, end in segments],
        "prefix_rows": prefix_rows,
        "prefix_seconds": prefix_seconds,
    }


def sensor_shift(df: pd.DataFrame) -> pd.DataFrame:
    """Per sensor, normal and anomalous mean and std, and the mean shift in normal stds.

    shift = (anomaly_mean - normal_mean) / normal_std. It is NaN if the normal std is 0 or
    undefined, or if the file has no row of one of the two classes.
    """
    sensors = _sensors(df)
    normal = df.loc[df["anomaly"] == 0, sensors]
    anomalous = df.loc[df["anomaly"] == 1, sensors]
    table = pd.DataFrame(
        {
            "normal_mean": normal.mean(),
            "normal_std": normal.std(),
            "anomaly_mean": anomalous.mean(),
            "anomaly_std": anomalous.std(),
        }
    )
    difference = table["anomaly_mean"] - table["normal_mean"]
    table["shift"] = difference / table["normal_std"].where(table["normal_std"] > 0)
    table.index.name = "sensor"
    return table


def shift_by_group(files: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarise the per-file `sensor_shift` for each group (folder) and sensor.

    Shifts are computed inside each file first, so differences in level between files do not
    count as anomaly shifts. Files with a NaN shift are left out of that row's numbers.
    """
    shifts = pd.concat(
        [
            sensor_shift(df)["shift"].reset_index().assign(group=_group(file_id))
            for file_id, df in files.items()
        ],
        ignore_index=True,
    )
    grouped = shifts.groupby(["group", "sensor"], sort=False)["shift"]
    return grouped.agg(
        files="count",
        median="median",
        min="min",
        max="max",
        up=lambda values: int((values > 0).sum()),
        down=lambda values: int((values < 0).sum()),
    )


def normal_levels(files: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean and std of each sensor over each file's normal rows, one row per file and sensor."""
    tables = []
    for file_id, df in files.items():
        normal = df.loc[df["anomaly"] == 0, _sensors(df)]
        table = pd.DataFrame({"mean": normal.mean(), "std": normal.std()})
        table.index.name = "sensor"
        tables.append(
            table.reset_index().assign(file_id=file_id, group=_group(file_id), rows=len(normal))
        )
    columns = ["file_id", "group", "sensor", "rows", "mean", "std"]
    return pd.concat(tables, ignore_index=True)[columns]


def level_spread(levels: pd.DataFrame) -> pd.DataFrame:
    """Per sensor, how much file means differ compared with the variation inside a file.

    ratio = (std of the file means) / (median within-file std). Takes `normal_levels` output.
    """
    grouped = levels.groupby("sensor", sort=False)
    table = pd.DataFrame(
        {
            "lowest_file_mean": grouped["mean"].min(),
            "highest_file_mean": grouped["mean"].max(),
            "std_of_file_means": grouped["mean"].std(),
            "median_within_file_std": grouped["std"].median(),
        }
    )
    within = table["median_within_file_std"]
    table["ratio"] = table["std_of_file_means"] / within.where(within > 0)
    return table


def anomaly_transitions(anomaly: pd.Series) -> list[tuple[int, str]]:
    """Positions where the label switches: "start" (first 1) and "end" (first 0 after a run).

    A run that begins on the first row or lasts to the last row has no switch on that side.
    """
    rows = len(anomaly)
    transitions = []
    for start, end in anomaly_segments(anomaly):
        if start > 0:
            transitions.append((start, "start"))
        if end < rows:
            transitions.append((end, "end"))
    return transitions


def changepoint_alignment(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare changepoint rows with the rows where the anomaly label switches.

    Returns two tables:
    - changepoints: position, the anomaly label there, the nearest transition and its kind, and
      offset_rows = position - nearest transition (negative means before it).
    - transitions: position, kind, and offset_rows to the nearest changepoint (changepoint -
      transition); 0 means the switch itself is marked.
    Missing partners are left empty.
    """
    changepoints = [
        int(position) for position in np.flatnonzero(np.asarray(df["changepoint"]) == 1)
    ]
    transitions = anomaly_transitions(df["anomaly"])
    labels = np.asarray(df["anomaly"])

    changepoint_rows = []
    for position in changepoints:
        nearest = min(transitions, key=lambda item: abs(position - item[0]), default=None)
        changepoint_rows.append(
            {
                "position": position,
                "anomaly": int(labels[position]),
                "nearest_transition": nearest[0] if nearest else None,
                "kind": nearest[1] if nearest else None,
                "offset_rows": position - nearest[0] if nearest else None,
            }
        )

    transition_rows = []
    for position, kind in transitions:
        nearest = min(changepoints, key=lambda other: abs(other - position), default=None)
        transition_rows.append(
            {
                "position": position,
                "kind": kind,
                "offset_rows": nearest - position if nearest is not None else None,
            }
        )

    return (
        pd.DataFrame(
            changepoint_rows,
            columns=["position", "anomaly", "nearest_transition", "kind", "offset_rows"],
        ),
        pd.DataFrame(transition_rows, columns=["position", "kind", "offset_rows"]),
    )
