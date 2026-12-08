"""Descriptive summaries of C-MAPSS training data for exploration. No models or scores.

Functions take frames in the shape `load_cmapss` returns: `unit`, `cycle`, settings, sensors
and `rul`. Use them on training data only.
"""

from __future__ import annotations

import pandas as pd

from telltale.data.cmapss import FEATURE_COLUMNS


def _features(df: pd.DataFrame) -> list[str]:
    return [column for column in FEATURE_COLUMNS if column in df.columns]


def engine_lifetimes(df: pd.DataFrame) -> pd.Series:
    """Cycles to failure of each engine: its last recorded cycle in run-to-failure data."""
    return df.groupby("unit")["cycle"].max().rename("lifetime")


def column_variability(df: pd.DataFrame) -> pd.DataFrame:
    """Per setting and sensor: distinct values, std, range and share of the most common value."""
    rows = {}
    for column in _features(df):
        values = df[column]
        rows[column] = {
            "distinct": int(values.nunique()),
            "std": values.std(),
            "min": values.min(),
            "max": values.max(),
            "top_value_share": values.value_counts(normalize=True).iloc[0],
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "column"
    return table


def trend_by_engine(df: pd.DataFrame) -> pd.DataFrame:
    """Rank correlation of every setting and sensor with `rul`, one row per engine.

    +1 means the value always falls as failure approaches (it falls with rul), -1 that it always
    rises. NaN where the column or rul is constant within the engine.
    """
    columns = _features(df)
    rows = {}
    for unit, engine in df.groupby("unit"):
        rul_ranks = engine["rul"].rank()
        rows[unit] = {
            column: (
                engine[column].rank().corr(rul_ranks)
                if engine[column].nunique() > 1 and engine["rul"].nunique() > 1
                else float("nan")
            )
            for column in columns
        }
    table = pd.DataFrame.from_dict(rows, orient="index")[columns]
    table.index.name = "unit"
    return table


def summarize_trends(per_engine: pd.DataFrame) -> pd.DataFrame:
    """Summarise `trend_by_engine` per column.

    `rises` and `falls` count engines where the value goes up or down towards failure;
    `agreement` is the larger of the two over the engines with a defined correlation.
    """
    table = pd.DataFrame(
        {
            "engines": per_engine.count(),
            "median_abs": per_engine.abs().median(),
            "median": per_engine.median(),
            "rises": (per_engine < 0).sum(),
            "falls": (per_engine > 0).sum(),
        }
    )
    larger = table[["rises", "falls"]].max(axis=1)
    table["agreement"] = larger / table["engines"].where(table["engines"] > 0)
    table.index.name = "column"
    return table.sort_values("median_abs", ascending=False)


def median_engine_correlation(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Element-wise median over engines of each engine's Pearson correlation matrix."""
    matrices = pd.concat([engine[columns].corr() for _, engine in df.groupby("unit")])
    return matrices.groupby(level=0).median().loc[columns, columns]


def correlated_groups(corr: pd.DataFrame, min_abs_r: float) -> list[list[str]]:
    """Group columns connected by |r| >= min_abs_r, largest group first.

    Groups are chains: two columns can share a group through a third without being that
    strongly correlated with each other. A column with no link forms a group of one.
    """
    unvisited = list(corr.columns)
    groups = []
    while unvisited:
        group = [unvisited.pop(0)]
        for member in group:  # the list grows while we walk it
            linked = [other for other in unvisited if abs(corr.loc[member, other]) >= min_abs_r]
            for other in linked:
                unvisited.remove(other)
            group.extend(linked)
        groups.append([column for column in corr.columns if column in group])
    return sorted(groups, key=len, reverse=True)
