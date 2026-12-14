import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.features import GROUPS, feature_names, window_features

PREFIX = 12
K = 5


def make_frame(rows: int = 30, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(rows, 3)), columns=["a", "b", "c"])
    return frame, np.arange(rows) >= PREFIX


def test_shape_names_and_index():
    frame, scored = make_frame()
    out = window_features(frame, scored, K)
    assert out.shape == (scored.sum(), 3 + 4 * 3)
    assert list(out.columns) == feature_names(["a", "b", "c"], K)
    assert list(out.index) == list(range(PREFIX, 30))
    assert list(out.columns[:3]) == ["a", "b", "c"]
    for group in GROUPS:
        assert f"b_{group}_{K}" in out.columns


def test_raw_columns_are_the_current_values():
    frame, scored = make_frame()
    out = window_features(frame, scored, K)
    np.testing.assert_array_equal(out[["a", "b", "c"]].to_numpy(), frame.to_numpy()[PREFIX:])


def test_no_look_ahead_changing_a_later_value_changes_no_earlier_row():
    frame, scored = make_frame()
    base = window_features(frame, scored, K)
    changed = frame.copy()
    changed.loc[20, "b"] += 100.0
    after = window_features(changed, scored, K)
    # Rows before 20 are identical in every feature; row 20 only in its raw/dev (own value).
    pd.testing.assert_frame_equal(base.loc[:19], after.loc[:19])
    window_columns = [f"b_{g}_{K}" for g in ("mean", "std", "slope")]
    pd.testing.assert_frame_equal(base.loc[[20], window_columns], after.loc[[20], window_columns])
    assert after.loc[20, "b"] != base.loc[20, "b"]
    assert after.loc[20, f"b_dev_{K}"] != base.loc[20, f"b_dev_{K}"]
    # Row 21 onward sees row 20 in its window.
    assert after.loc[21, f"b_mean_{K}"] != base.loc[21, f"b_mean_{K}"]
    # Row 26's window is rows 21..25: row 20 has left it.
    assert after.loc[26, f"b_mean_{K}"] == base.loc[26, f"b_mean_{K}"]


def test_window_excludes_the_current_row():
    frame = pd.DataFrame({"a": np.arange(20, dtype=float)})
    scored = np.arange(20) >= 10
    out = window_features(frame, scored, 4)
    # Row 10's window is rows 6..9: mean 7.5.
    assert out.loc[10, "a_mean_4"] == pytest.approx(7.5)


def test_ramp_by_hand():
    # x_i = 2*i + 5. Row t=10, k=4: window rows 6..9 = 17, 19, 21, 23.
    frame = pd.DataFrame({"a": 2.0 * np.arange(20) + 5})
    out = window_features(frame, np.arange(20) >= 10, 4)
    row = out.loc[10]
    assert row["a"] == 25.0
    assert row["a_mean_4"] == pytest.approx(20.0)
    assert row["a_std_4"] == pytest.approx(np.std([17, 19, 21, 23], ddof=1))  # sqrt(20/3)
    assert row["a_slope_4"] == pytest.approx(2.0)
    assert row["a_dev_4"] == pytest.approx(5.0)  # 25 - 20


def test_flat_and_falling_sensors():
    frame = pd.DataFrame({"flat": np.full(20, 3.0), "down": -2.0 * np.arange(20)})
    out = window_features(frame, np.arange(20) >= 10, 4)
    assert (out["flat_slope_4"] == 0).all()
    assert (out["flat_std_4"] == 0).all()
    assert (out["flat_dev_4"] == 0).all()
    assert out["down_slope_4"].to_numpy() == pytest.approx(-2.0)


def test_matches_a_naive_loop():
    frame, scored = make_frame(rows=40, seed=3)
    out = window_features(frame, scored, K)
    for t in range(PREFIX, 40):
        for sensor in frame.columns:
            window = frame[sensor].to_numpy()[t - K : t]
            slope = np.polyfit(np.arange(K), window, 1)[0]
            assert out.loc[t, f"{sensor}_mean_{K}"] == pytest.approx(window.mean())
            assert out.loc[t, f"{sensor}_std_{K}"] == pytest.approx(window.std(ddof=1))
            assert out.loc[t, f"{sensor}_slope_{K}"] == pytest.approx(slope)
            assert out.loc[t, f"{sensor}_dev_{K}"] == pytest.approx(
                frame.loc[t, sensor] - window.mean()
            )


def test_k_equal_to_the_prefix_is_allowed():
    frame, scored = make_frame()
    assert len(window_features(frame, scored, PREFIX)) == scored.sum()


@pytest.mark.parametrize("k", [1, 0, -3, 2.5, True, PREFIX + 1])
def test_bad_k_raises(k):
    frame, scored = make_frame()
    with pytest.raises(ValueError):
        window_features(frame, scored, k)


def test_bad_inputs_raise():
    frame, scored = make_frame()
    with pytest.raises(ValueError, match="mask"):
        window_features(frame, scored[:-1], K)
    broken = frame.copy()
    broken.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        window_features(broken, scored, K)
    with pytest.raises(ValueError, match="False for a prefix"):
        window_features(frame, ~scored, K)
