"""Tests for the fixed z-score fit, scores and evaluation, on synthetic prepared files."""

import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.detector_eval import equals_flag_all
from telltale.anomaly.fixed_zscore import (
    evaluate_fixed_zscore,
    fit_fixed_zscore,
    fixed_zscore_scores,
)
from telltale.anomaly.zscore import ZSCORE_FLOOR
from telltale.anomaly.zscore_select import evaluate_window


def prepared(values, scored, labels, sensor="a"):
    frame = pd.DataFrame({sensor: np.asarray(values, dtype=float)})
    return frame, np.asarray(scored, dtype=bool), np.asarray(labels, dtype=int)


# File 1: two unscored rows with absurd values (100), then scored rows 0, 2 (normal) and 50
# (anomalous). Normal scored rows: [0, 2] -> mean 1, variance (ddof=1) 2.
FILE_1 = prepared([100, 100, 0, 2, 50], [0, 0, 1, 1, 1], [0, 0, 0, 0, 1])
# File 2: unscored -100 rows, then four normal rows of 4 -> mean 4, variance 0.
FILE_2 = prepared([-100, -100, 4, 4, 4, 4], [0, 0, 1, 1, 1, 1], [0] * 6)
# Equal weight: mean = (1 + 4) / 2 = 2.5. Variance = average within (2 + 0) / 2 = 1
# + variance of the file means [1, 4] with ddof=0 = 2.25 -> 3.25.
# Pooling the 6 rows would give mean 3, so the two rules differ.
EXPECTED_MEAN, EXPECTED_STD = 2.5, np.sqrt(3.25)


def test_fit_by_hand_equal_weight_per_file():
    model = fit_fixed_zscore({"f1": FILE_1, "f2": FILE_2})
    assert model.mean["a"] == pytest.approx(EXPECTED_MEAN)
    assert model.std["a"] == pytest.approx(EXPECTED_STD)
    assert (model.n_files, model.n_rows) == (2, 6)
    pooled_mean = np.mean([0, 2, 4, 4, 4, 4])
    assert pooled_mean != pytest.approx(
        model.mean["a"]
    )  # a long file does not outweigh a short one


def test_fit_ignores_anomalous_rows_and_the_unscored_prefix():
    model = fit_fixed_zscore({"f1": FILE_1, "f2": FILE_2})
    changed_prefix = prepared([-7, 999, 0, 2, 50], [0, 0, 1, 1, 1], [0, 0, 0, 0, 1])
    changed_anomaly = prepared([100, 100, 0, 2, -3000], [0, 0, 1, 1, 1], [0, 0, 0, 0, 1])
    for other in (changed_prefix, changed_anomaly):
        again = fit_fixed_zscore({"f1": other, "f2": FILE_2})
        assert again.mean["a"] == model.mean["a"]
        assert again.std["a"] == model.std["a"]


def test_fit_flat_sensor_gets_zero_std_and_the_floor_holds_the_score():
    flat = prepared([9, 9, 5, 5, 5], [0, 0, 1, 1, 1], [0] * 5)
    model = fit_fixed_zscore({"f": flat})
    assert model.std["a"] == 0.0
    scores = fixed_zscore_scores(model, pd.DataFrame({"a": [5.05, 5.0]}), np.array([True, True]))
    assert scores == pytest.approx([0.5, 0.0])  # 0.05 / floor 0.1
    assert model.floor == ZSCORE_FLOOR


def test_fit_errors():
    with pytest.raises(ValueError, match="No training files"):
        fit_fixed_zscore({})
    with pytest.raises(ValueError, match="fewer than 2"):
        fit_fixed_zscore({"f": prepared([0, 0, 1, 2], [0, 0, 1, 1], [0, 0, 1, 1])})
    with pytest.raises(ValueError, match="finite"):
        fit_fixed_zscore({"f": prepared([0, 0, np.nan, 2, 3], [0, 0, 1, 1, 1], [0] * 5)})
    with pytest.raises(ValueError, match="sensor columns"):
        fit_fixed_zscore({"f1": FILE_1, "f2": prepared([0, 0, 1, 2], [0, 0, 1, 1], [0] * 4, "b")})
    with pytest.raises(ValueError, match="length"):
        fit_fixed_zscore({"f": prepared([0, 0, 1, 2], [0, 0, 1, 1], [0, 0, 0])})
    for floor in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="floor"):
            fit_fixed_zscore({"f1": FILE_1}, floor=floor)


def test_score_by_hand_max_over_sensors_and_negative_deviations():
    model = fit_fixed_zscore({"f1": FILE_1, "f2": FILE_2})
    frame = pd.DataFrame({"a": [5.0, -1.0]})
    scores = fixed_zscore_scores(model, frame, np.array([True, True]))
    # (5 - 2.5) / sqrt(3.25) and |-1 - 2.5| / sqrt(3.25)
    assert scores == pytest.approx([2.5 / EXPECTED_STD, 3.5 / EXPECTED_STD])

    # Two sensors, each flat in the fit (std 0, so the floor is used): only b moves, by 3.
    flat = pd.DataFrame({"a": [0, 0, 2.5, 2.5, 2.5], "b": [0.0] * 5})
    both = {"f": (flat, np.array([0, 0, 1, 1, 1], dtype=bool), np.zeros(5, dtype=int))}
    scores2 = fixed_zscore_scores(
        fit_fixed_zscore(both),
        pd.DataFrame({"a": [2.5, 2.5], "b": [0.0, 3.0]}),
        np.array([True, True]),
    )
    assert scores2 == pytest.approx([0.0, 3.0 / ZSCORE_FLOOR])


def test_scores_cover_scored_rows_only_and_ignore_other_rows():
    model = fit_fixed_zscore({"f1": FILE_1, "f2": FILE_2})
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(2.5, 1.0, 12)})
    scored = np.arange(12) >= 4
    scores = fixed_zscore_scores(model, frame, scored)
    assert scores.shape == (8,)
    # Row independence: shuffling rows shuffles the scores; changing one row changes one score.
    order = rng.permutation(12)
    full = fixed_zscore_scores(model, frame, np.ones(12, dtype=bool))
    shuffled = fixed_zscore_scores(
        model, frame.iloc[order].reset_index(drop=True), np.ones(12, bool)
    )
    assert np.array_equal(shuffled, full[order])
    changed = frame.copy()
    changed.iloc[7, 0] += 10
    after = fixed_zscore_scores(model, changed, np.ones(12, dtype=bool))
    assert np.array_equal(np.delete(after, 7), np.delete(full, 7))
    assert after[7] != full[7]


def test_score_errors():
    model = fit_fixed_zscore({"f1": FILE_1, "f2": FILE_2})
    mask = np.array([True, True])
    with pytest.raises(ValueError, match="columns"):
        fixed_zscore_scores(model, pd.DataFrame({"b": [1.0, 2.0]}), mask)
    with pytest.raises(ValueError, match="mask"):
        fixed_zscore_scores(model, pd.DataFrame({"a": [1.0, 2.0]}), np.array([True]))
    with pytest.raises(ValueError, match="finite"):
        fixed_zscore_scores(model, pd.DataFrame({"a": [1.0, np.nan]}), mask)


def noisy_file(seed, start, stop, shift, rows=300, prefix=100):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(0, 0.5, (rows, 3)), columns=list("abc"))
    labels = np.zeros(rows, dtype=int)
    if shift:
        frame.loc[start : stop - 1, "a"] += shift  # a persistent level shift
        labels[start:stop] = 1
    return frame, np.arange(rows) >= prefix, labels


def test_persistent_shift_stays_visible_unlike_the_rolling_window():
    training = {f"t{i}": noisy_file(i, 0, 0, 0.0) for i in range(3)}
    validation = {"v1": noisy_file(10, 180, 250, 10.0), "v2": noisy_file(11, 150, 220, 10.0)}
    model = fit_fixed_zscore(training)
    fixed = evaluate_fixed_zscore(model, validation)
    rolling = evaluate_window(validation, window=30)
    # The shift never leaves the fixed reference, so every anomalous row outranks every normal row.
    assert fixed.ranking.pooled == pytest.approx(1.0)
    assert fixed.plain.pooled.f1 == pytest.approx(1.0)
    assert not equals_flag_all(fixed)
    # The rolling window absorbs it, so the same files rank worse.
    assert fixed.ranking.pooled > rolling.ranking.pooled


def test_unscored_labels_never_enter_the_evaluation():
    training = {"t": noisy_file(0, 0, 0, 0.0)}
    frame, scored, labels = noisy_file(10, 180, 250, 10.0)
    labels[:50] = 1  # flags in the unscored prefix
    result = evaluate_fixed_zscore(fit_fixed_zscore(training), {"v": (frame, scored, labels)})
    assert result.plain.counts.tp + result.plain.counts.fn == 70
    assert sum(result.plain.counts) == 200  # scored rows only
