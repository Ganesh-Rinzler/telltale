"""Tests for alarm segments."""

import numpy as np
import pytest

from telltale.serving.events import alarm_segments


def segs(flags, scores=None):
    flags = np.array(flags, dtype=bool)
    scores = np.arange(len(flags), dtype=float) if scores is None else scores
    return [(s.start, s.end, s.n_rows, s.max_score) for s in alarm_segments(flags, scores)]


def test_no_alarms_no_events():
    assert segs([0, 0, 0]) == []


def test_all_alarms_is_one_event():
    assert segs([1, 1, 1]) == [(0, 2, 3, 2.0)]


def test_a_single_row_is_an_event_of_one_row():
    assert segs([0, 1, 0]) == [(1, 1, 1, 1.0)]


def test_events_at_the_start_and_the_end():
    assert segs([1, 1, 0, 0, 1]) == [(0, 1, 2, 1.0), (4, 4, 1, 4.0)]


def test_a_gap_of_one_row_splits_events():
    assert segs([1, 1, 0, 1, 1]) == [(0, 1, 2, 1.0), (3, 4, 2, 4.0)]


def test_max_score_is_the_peak_inside_the_event():
    result = segs([0, 1, 1, 1, 0], scores=np.array([9.0, 1.0, 5.0, 2.0, 9.0]))
    assert result == [(1, 3, 3, 5.0)]


def test_alarmed_rows_equal_the_sum_of_event_rows():
    flags = np.random.default_rng(0).random(200) < 0.3
    events = alarm_segments(flags, np.zeros(200))
    assert sum(e.n_rows for e in events) == flags.sum()


def test_no_rows_no_events_and_mismatched_lengths_are_refused():
    assert alarm_segments([], []) == []
    with pytest.raises(ValueError):
        alarm_segments([1, 0], [1.0])
