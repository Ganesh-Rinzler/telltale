"""Tests for the rolling z-score detector, on synthetic series only."""

import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.zscore import ZSCORE_FLOOR, rolling_zscore_scores, unscored_prefix

PREFIX = 100


def mask(rows: int, prefix: int = PREFIX) -> np.ndarray:
    return np.arange(rows) >= prefix


def noisy(rows: int, sensors: int = 3, seed: int = 0, scale: float = 0.5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, scale, (rows, sensors)), columns=list("abcdefgh")[:sensors])


def test_hand_checked_value():
    # Window [1, 2, 3, 4, 5]: mean 3, std (ddof=1) sqrt(2.5). Next value 6 -> z = 3 / sqrt(2.5).
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    scores = rolling_zscore_scores(frame, mask(6, prefix=5), window=5, floor=0.1)
    assert scores == pytest.approx([3 / np.sqrt(2.5)])


def test_window_is_the_previous_rows_only():
    # Window 3 at t=5 is rows 2, 3, 4 = [10, 20, 30]: mean 20, std 10. x_5 = 50 -> z = 3.
    frame = pd.DataFrame({"a": [0.0, 0.0, 10.0, 20.0, 30.0, 50.0]})
    scores = rolling_zscore_scores(frame, mask(6, prefix=5), window=3, floor=0.1)
    assert scores == pytest.approx([3.0])


def test_step_change_spikes_then_decays():
    window, step = 30, 200
    frame = noisy(300)
    frame.loc[step:, "a"] += 20.0  # level shift in one sensor, stays shifted
    scores = rolling_zscore_scores(frame, mask(300), window)
    at = lambda t: scores[t - PREFIX]  # noqa: E731

    assert at(step) > 20  # the step itself, against a quiet window
    assert at(step) > 3 * max(scores[: step - PREFIX])  # far above anything before it
    # while the window is absorbing the new level, scores stay well below the step's score
    assert max(at(t) for t in range(step + 1, step + window)) < at(step) / 2
    assert max(at(t) for t in range(step + window, 300)) < 5  # fully absorbed: back to normal


def test_flat_sensor_is_held_by_the_floor():
    values = np.zeros(200)
    values[150] = 0.05
    scores = rolling_zscore_scores(pd.DataFrame({"a": values}), mask(200), 30, floor=0.1)
    assert np.isfinite(scores).all()
    assert scores[150 - PREFIX] == pytest.approx(0.05 / 0.1)
    assert scores.max() == pytest.approx(0.5)


def test_default_floor_matches_fixed_value():
    assert ZSCORE_FLOOR == 0.1
    values = np.zeros(120)
    values[110] = 1.0
    scores = rolling_zscore_scores(pd.DataFrame({"a": values}), mask(120), 10)
    assert scores[110 - PREFIX] == pytest.approx(10.0)


def test_score_is_max_over_sensors():
    values = np.zeros((120, 3))
    values[110, 1] = 1.0  # only the middle sensor moves
    scores = rolling_zscore_scores(pd.DataFrame(values, columns=list("abc")), mask(120), 10, 0.1)
    assert scores[110 - PREFIX] == pytest.approx(10.0)
    assert scores[0] == 0.0


def test_negative_deviations_count():
    values = np.zeros(120)
    values[110] = -1.0
    scores = rolling_zscore_scores(pd.DataFrame({"a": values}), mask(120), 10, 0.1)
    assert scores[110 - PREFIX] == pytest.approx(10.0)


@pytest.mark.parametrize("window", [2, 30, 100])
def test_no_look_ahead(window):
    frame = noisy(300, seed=1)
    before = rolling_zscore_scores(frame, mask(300), window)
    changed = frame.copy()
    changed.iloc[250, 0] += 100.0  # change one future value
    after = rolling_zscore_scores(changed, mask(300), window)
    assert np.array_equal(before[: 250 - PREFIX], after[: 250 - PREFIX])  # earlier rows identical
    assert before[250 - PREFIX] != after[250 - PREFIX]  # the changed row itself does move


def test_changing_an_unscored_value_only_affects_rows_that_see_it():
    frame = noisy(300, seed=2)
    before = rolling_zscore_scores(frame, mask(300), 10)
    changed = frame.copy()
    changed.iloc[5, 0] += 100.0  # row 5 is in no window of any scored row for w=10 (t>=100)
    assert np.array_equal(before, rolling_zscore_scores(changed, mask(300), 10))


def test_output_has_one_score_per_scored_row():
    scores = rolling_zscore_scores(noisy(250), mask(250), 60)
    assert scores.shape == (150,)
    assert np.isfinite(scores).all()


def test_full_window_of_prefix_rows_is_allowed():
    # w == prefix: the first scored row (100) uses rows 0-99
    rolling_zscore_scores(noisy(150), mask(150), PREFIX)


@pytest.mark.parametrize("window", [1, 0, -5, 2.5, True])
def test_bad_window_raises(window):
    with pytest.raises(ValueError, match="window"):
        rolling_zscore_scores(noisy(200), mask(200), window)


def test_window_longer_than_prefix_raises():
    with pytest.raises(ValueError, match="prefix"):
        rolling_zscore_scores(noisy(200), mask(200), PREFIX + 1)


@pytest.mark.parametrize("floor", [0.0, -1.0, np.nan, np.inf])
def test_bad_floor_raises(floor):
    with pytest.raises(ValueError, match="floor"):
        rolling_zscore_scores(noisy(200), mask(200), 10, floor)


def test_missing_values_raise():
    frame = noisy(200)
    frame.iloc[150, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        rolling_zscore_scores(frame, mask(200), 10)


def test_mask_length_mismatch_raises():
    with pytest.raises(ValueError, match="mask"):
        rolling_zscore_scores(noisy(200), mask(150), 10)


def test_unscored_prefix_reads_the_mask():
    assert unscored_prefix(mask(200)) == PREFIX


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(10, dtype=bool),  # nothing scored
        np.array([False, True, False, True]),  # not a prefix
        np.array([0, 1, 1]),  # not boolean
        np.ones((2, 2), dtype=bool),  # not 1-D
    ],
)
def test_bad_mask_raises(bad):
    with pytest.raises(ValueError):
        unscored_prefix(bad)
