"""Band edges for breaking results down by true RUL and by observed history.

A copy of the edges used in the Stage 2 report. The originals stay in rul/final_eval.py, the
frozen test code behind that report; tests/test_interval_metrics.py checks the two are equal.

A band is (low, high) with both ends included; high None means no upper end. The edges are whole
numbers, like true RUL and cycle counts.
"""

from __future__ import annotations

Band = tuple[int, int | None]

TRUE_BANDS: tuple[Band, ...] = ((0, 30), (31, 60), (61, 100), (101, None))
OBSERVED_BANDS: tuple[Band, ...] = ((1, 60), (61, 100), (101, 150), (151, None))


def band_label(band: Band) -> str:
    low, high = band
    return f"over {low - 1}" if high is None else f"{low} to {high}"


def in_band(value: float, band: Band) -> bool:
    low, high = band
    return value >= low and (high is None or value <= high)
