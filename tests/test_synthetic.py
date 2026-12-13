"""Tests for the synthetic anomaly injector and the cell summary."""

import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.synthetic import (
    BURST_ROWS,
    CLEAN_LEAD_ROWS,
    DRIFT_ROWS,
    KINDS,
    MIN_TAIL_ROWS,
    cut_at_first_anomaly,
    draw_onset,
    inject,
    injection_rng,
    segment_length,
    sigma_from_fixed,
    summarize_cell,
)

PREFIX = 20
ROWS = 300


def flat_frame(rows: int = ROWS) -> pd.DataFrame:
    return pd.DataFrame({"a": np.zeros(rows), "b": np.zeros(rows)})


def do(kind, magnitude=2.0, onset=100, sigma=0.5, sensor="a", seed=1, frame=None):
    frame = flat_frame() if frame is None else frame
    return inject(frame, PREFIX, kind, magnitude, sensor, onset, sigma, np.random.default_rng(seed))


def test_spike_is_one_row_of_magnitude_times_sigma():
    out, mask = do("spike", magnitude=4.0, onset=100, sigma=0.5)
    assert mask.sum() == 1 and mask[100]
    assert out.loc[100, "a"] == pytest.approx(2.0)
    assert out["b"].eq(0).all()


def test_shift_runs_to_the_end_with_exact_size():
    out, mask = do("shift", magnitude=2.0, onset=120, sigma=0.5)
    assert mask.sum() == ROWS - 120 and mask[120:].all() and not mask[:120].any()
    assert (out.loc[120:, "a"] == 1.0).all()
    assert (out.loc[:119, "a"] == 0.0).all()


def test_drift_ramps_to_the_peak_on_its_last_row_then_returns_to_normal():
    out, mask = do("drift", magnitude=4.0, onset=100, sigma=0.5)
    ramp = out.loc[100 : 100 + DRIFT_ROWS - 1, "a"].to_numpy()
    assert mask.sum() == DRIFT_ROWS
    assert ramp[-1] == pytest.approx(2.0)  # 4 sigma at 0.5
    assert ramp[0] == pytest.approx(2.0 / DRIFT_ROWS)
    assert (np.diff(ramp) > 0).all()
    assert (out.loc[100 + DRIFT_ROWS :, "a"] == 0.0).all()


def test_burst_has_the_requested_std_over_many_draws():
    stds = []
    for seed in range(300):
        out, mask = do("burst", magnitude=2.0, onset=100, sigma=0.5, seed=seed)
        assert mask.sum() == BURST_ROWS
        stds.append(out.loc[mask, "a"].to_numpy())
    pooled = np.concatenate(stds)
    assert pooled.mean() == pytest.approx(0.0, abs=0.03)
    assert pooled.std() == pytest.approx(1.0, rel=0.05)  # 2 sigma at 0.5


@pytest.mark.parametrize("kind", KINDS)
def test_only_the_injected_rows_of_one_sensor_change(kind):
    frame = flat_frame() + np.random.default_rng(0).normal(size=(ROWS, 2))
    out, mask = do(kind, frame=frame)
    assert not out.equals(frame)
    pd.testing.assert_series_equal(out["b"], frame["b"])
    np.testing.assert_array_equal(out.loc[~mask, "a"], frame.loc[~mask, "a"])
    assert (out.loc[mask, "a"] != frame.loc[mask, "a"]).all()
    pd.testing.assert_frame_equal(frame, frame.copy())  # input untouched
    assert frame.iloc[:PREFIX].equals(out.iloc[:PREFIX])  # first rows never change


@pytest.mark.parametrize("kind", KINDS)
def test_same_seed_same_injection(kind):
    first, _ = do(kind, seed=5)
    again, _ = do(kind, seed=5)
    pd.testing.assert_frame_equal(first, again)


def test_invalid_injections_raise():
    with pytest.raises(ValueError, match="prefix"):
        do("spike", onset=PREFIX - 1)
    with pytest.raises(ValueError, match="fit inside"):
        do("drift", onset=ROWS - DRIFT_ROWS + 1)
    with pytest.raises(ValueError, match="Unknown kind"):
        do("bump")
    with pytest.raises(ValueError, match="Unknown sensor"):
        do("spike", sensor="zzz")
    with pytest.raises(ValueError, match="positive"):
        do("spike", magnitude=0.0)
    with pytest.raises(ValueError, match="positive"):
        do("spike", sigma=float("nan"))


def test_onset_keeps_clean_lead_and_tail_for_every_kind():
    rng = np.random.default_rng(0)
    for kind in KINDS:
        for _ in range(200):
            onset = draw_onset(ROWS, PREFIX, kind, rng)
            assert onset >= PREFIX + CLEAN_LEAD_ROWS
            assert ROWS - onset >= MIN_TAIL_ROWS
            assert onset + segment_length(kind, ROWS, onset) <= ROWS
    with pytest.raises(ValueError, match="too short"):
        draw_onset(PREFIX + 20, PREFIX, "drift", rng)


def test_injection_rng_depends_on_keys_not_on_order_of_calls():
    a = injection_rng(7, 1, 2, 3).integers(2**62)
    injection_rng(7, 9, 9, 9).integers(2**62)
    assert injection_rng(7, 1, 2, 3).integers(2**62) == a
    assert injection_rng(7, 1, 2, 4).integers(2**62) != a  # a different key, a different stream
    assert injection_rng(8, 1, 2, 3).integers(2**62) != a  # and a different seed


def test_sigma_is_the_std_with_the_fixed_floor():
    sigma = sigma_from_fixed(pd.Series({"a": 0.5, "b": 0.0}), 0.1)
    assert sigma["a"] == 0.5 and sigma["b"] == 0.1
    with pytest.raises(ValueError):
        sigma_from_fixed(pd.Series({"a": 1.0}), 0.0)


def make_prepared(rows: int, first_anomaly: int | None):
    labels = np.zeros(rows, dtype=int)
    if first_anomaly is not None:
        labels[first_anomaly:] = 1
    return flat_frame(rows), np.arange(rows) >= PREFIX, labels


def test_cut_removes_the_real_anomaly_and_everything_after():
    frame, scored, labels = cut_at_first_anomaly(make_prepared(400, 250), min_scored=100)
    assert len(frame) == len(scored) == len(labels) == 250
    assert (labels == 0).all()
    whole = cut_at_first_anomaly(make_prepared(400, None), min_scored=100)
    assert len(whole[0]) == 400


def test_cut_skips_files_with_too_few_scored_rows():
    assert cut_at_first_anomaly(make_prepared(400, 100), min_scored=100) is None
    assert cut_at_first_anomaly(make_prepared(400, 120), min_scored=100) is not None
    assert cut_at_first_anomaly(make_prepared(400, PREFIX + 99), min_scored=100) is None


def test_summary_by_hand():
    # Injection 1: rows 2-3 injected; injection 2: row 1 injected. Threshold 0.5.
    labels = [np.array([0, 0, 1, 1, 0]), np.array([0, 1, 0])]
    scores = [np.array([0.1, 0.6, 0.9, 0.2, 0.3]), np.array([0.1, 0.4, 0.2])]
    cell = summarize_cell(labels, scores, 0.5)
    assert cell.n_injections == 2
    assert cell.recall == pytest.approx(1 / 3)  # flagged injected: row 2 only, of 3
    assert cell.clean_alarm_rate == pytest.approx(1 / 5)  # clean: 5 rows, row 1 flagged
    assert cell.event_hit_rate == pytest.approx(0.5)  # injection 1 hit, 2 missed
    assert 0.0 < cell.ap <= 1.0


def test_summary_is_not_fooled_by_a_flag_everything_threshold():
    labels = [np.array([0, 0, 1, 0])]
    scores = [np.array([0.2, 0.3, 0.9, 0.1])]
    cell = summarize_cell(labels, scores, -1.0)
    assert cell.recall == 1.0 and cell.clean_alarm_rate == 1.0
    assert cell.ap == pytest.approx(1.0)  # ranking is perfect regardless of the threshold


def test_summary_bad_inputs_raise():
    with pytest.raises(ValueError):
        summarize_cell([], [], 0.5)
    with pytest.raises(ValueError, match="match"):
        summarize_cell([np.array([0, 1])], [np.array([0.1])], 0.5)
    with pytest.raises(ValueError, match="both"):
        summarize_cell([np.array([0, 0])], [np.array([0.1, 0.2])], 0.5)
