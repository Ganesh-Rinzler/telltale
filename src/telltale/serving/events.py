"""Alarm segments: maximal runs of consecutive alarmed rows, the events a person acts on.

Rows are the scored rows of one recording, in time order. 16 alarmed rows in a row are one event.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from telltale.eval.metrics import segments


@dataclass(frozen=True)
class AlarmSegment:
    start: int  # index of the first alarmed row, among the scored rows
    end: int  # index of the last alarmed row (inclusive)
    max_score: float

    @property
    def n_rows(self) -> int:
        return self.end - self.start + 1


def alarm_segments(alarms: ArrayLike, scores: ArrayLike) -> list[AlarmSegment]:
    """The alarm segments in time order; none if nothing alarmed (or no rows)."""
    flags = np.asarray(alarms, dtype=bool)
    values = np.asarray(scores, dtype=float)
    if flags.shape != values.shape or flags.ndim != 1:
        raise ValueError("alarms and scores must be one-dimensional and equally long.")
    if flags.size == 0:
        return []
    return [
        AlarmSegment(start, end - 1, float(values[start:end].max()))
        for start, end in segments(flags)
    ]
