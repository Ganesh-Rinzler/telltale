"""Protocol C preprocessing on synthetic frames, with a 4-row window checkable by hand."""

import math

import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.preprocess import (
    FLOOR_FRACTION,
    fit_std_floor,
    floor_report,
    protocol_window,
    standardize_file,
    window_stds,
)
from telltale.config import SPLITS_DIR
from telltale.data import splits

W = 4
# Std (ddof=1) of [0, 1, 2, 3]: mean 1.5, squared deviations 2.25 + 0.25 + 0.25 + 2.25 = 5,
# divided by 3 -> sqrt(5/3).
S0 = math.sqrt(5 / 3)


def _frame(**columns: list[float]) -> pd.DataFrame:
    return pd.DataFrame({name: np.asarray(values, dtype=float) for name, values in columns.items()})


def _manifest(window: object = 4, unscored: object = 4) -> dict:
    return {"protocol": {"standardization_window_rows": window, "unscored_prefix_rows": unscored}}


# --- protocol_window ---


def test_protocol_window_reads_manifest() -> None:
    assert protocol_window(_manifest(7, 7)) == 7


@pytest.mark.parametrize(
    ("window", "unscored", "message"),
    [(4, 5, "must be equal"), (1, 1, ">= 2"), (True, True, ">= 2"), (4.0, 4.0, ">= 2")],
)
def test_protocol_window_rejects(window, unscored, message) -> None:
    with pytest.raises(ValueError, match=message):
        protocol_window(_manifest(window, unscored))


def test_protocol_window_of_frozen_skab_manifest_is_100() -> None:
    # Read-only. Reads the protocol block only; no data file is opened.
    manifest = splits.load_manifest(SPLITS_DIR / "skab.json", expected_ids=None)
    assert protocol_window(manifest) == 100


# --- standardize_file ---


def test_window_becomes_mean_zero_std_one() -> None:
    sensors = _frame(a=[0, 1, 2, 3, 1.5 + 2 * S0])
    out, _ = standardize_file(sensors, W, pd.Series({"a": 0.01}))
    window = out["a"].iloc[:W]
    assert window.mean() == pytest.approx(0.0)
    assert window.std(ddof=1) == pytest.approx(1.0)
    # The row after the window lies two window stds above the window mean.
    assert out["a"].iloc[W] == pytest.approx(2.0)


def test_flat_sensor_uses_the_floor() -> None:
    # Window std 0; floor 0.1. Later value 5.3 -> (5.3 - 5) / 0.1 = 3.
    sensors = _frame(b=[5, 5, 5, 5, 5.3])
    out, _ = standardize_file(sensors, W, pd.Series({"b": 0.1}))
    assert np.isfinite(out.to_numpy()).all()
    assert out["b"].iloc[W] == pytest.approx(3.0)
    assert (out["b"].iloc[:W] == 0).all()


def test_floor_only_wins_when_larger() -> None:
    # c: window [0, .002, 0, .002], mean .001, std ~0.00115 < floor 0.1 -> floor used.
    # a: window std sqrt(5/3) ~1.29 > floor 0.1 -> own std used.
    sensors = _frame(c=[0, 0.002, 0, 0.002, 0.501], a=[0, 1, 2, 3, 1.5 + S0])
    out, _ = standardize_file(sensors, W, pd.Series({"a": 0.1, "c": 0.1}))
    assert out["c"].iloc[W] == pytest.approx((0.501 - 0.001) / 0.1)
    assert out["a"].iloc[W] == pytest.approx(1.0)


def test_scored_mask_hides_the_window() -> None:
    sensors = _frame(a=list(range(7)))
    out, scored = standardize_file(sensors, W, pd.Series({"a": 0.1}))
    assert scored.tolist() == [False] * W + [True] * 3
    assert len(scored) == len(out) == len(sensors)


def test_keeps_index_and_columns() -> None:
    index = pd.date_range("2020-01-01", periods=5, freq="s", name="datetime")
    sensors = _frame(a=[0, 1, 2, 3, 4], b=[1, 1, 1, 1, 1]).set_index(index)
    out, _ = standardize_file(sensors, W, pd.Series({"a": 0.1, "b": 0.1}))
    assert out.index.equals(index)
    assert list(out.columns) == ["a", "b"]


def test_later_rows_do_not_change_the_statistics() -> None:
    first = _frame(a=[0, 1, 2, 3, 10])
    second = _frame(a=[0, 1, 2, 3, 1000])
    floor = pd.Series({"a": 0.1})
    out_first, _ = standardize_file(first, W, floor)
    out_second, _ = standardize_file(second, W, floor)
    pd.testing.assert_frame_equal(out_first.iloc[:W], out_second.iloc[:W])


@pytest.mark.parametrize(
    ("sensors", "floor", "message"),
    [
        (_frame(a=[0, 1, 2, 3]), {"a": 0.1}, "more than"),
        (_frame(a=[0, 1, np.nan, 3, 4]), {"a": 0.1}, "missing values"),
        (_frame(a=[0, 1, 2, 3, 4], b=[0, 1, 2, 3, 4]), {"a": 0.1}, "No std floor"),
        (_frame(a=[0, 1, 2, 3, 4], anomaly=[0, 0, 0, 0, 1]), {"a": 0.1}, "label columns"),
        (_frame(a=[0, 1, 2, 3, 4]), {"a": 0.0}, "positive and finite"),
    ],
)
def test_standardize_rejects(sensors, floor, message) -> None:
    with pytest.raises(ValueError, match=message):
        standardize_file(sensors, W, pd.Series(floor))


# --- fit_std_floor ---


def _scaled(k_a: float, k_b: float) -> pd.DataFrame:
    """Window stds k_a * S0 and k_b * S0; later rows are arbitrary."""
    base = np.array([0, 1, 2, 3, 99], dtype=float)
    return pd.DataFrame({"a": k_a * base, "b": k_b * base})


def test_window_stds() -> None:
    assert window_stds(_scaled(1, 2), W).tolist() == pytest.approx([S0, 2 * S0])


def test_floor_is_fraction_of_median() -> None:
    # Window stds of a: S0, 2 S0, 4 S0 -> median 2 S0 -> floor 0.1 * 2 S0.
    frames = [_scaled(1, 1), _scaled(2, 1), _scaled(4, 3)]
    floor = fit_std_floor(frames, W)
    assert FLOOR_FRACTION == 0.1
    assert floor["a"] == pytest.approx(0.2 * S0)
    assert floor["b"] == pytest.approx(0.1 * S0)
    assert fit_std_floor(frames, W, fraction=0.5)["a"] == pytest.approx(S0)


def test_floor_ignores_rows_after_the_window() -> None:
    changed = _scaled(1, 1)
    changed.iloc[W:] = 1e6
    assert fit_std_floor([changed], W).equals(fit_std_floor([_scaled(1, 1)], W))


def test_floor_refuses_a_sensor_flat_in_most_files() -> None:
    # b is flat in two of three files -> median window std 0.
    frames = [_scaled(1, 0), _scaled(1, 0), _scaled(1, 1)]
    with pytest.raises(ValueError, match=r"\['b'\]"):
        fit_std_floor(frames, W)


@pytest.mark.parametrize(
    ("frames", "fraction", "message"), [([], 0.1, "No training"), ([None], 0.0, "positive")]
)
def test_floor_rejects(frames, fraction, message) -> None:
    with pytest.raises(ValueError, match=message):
        fit_std_floor(frames, W, fraction=fraction)


# --- floor_report ---


def test_floor_report_lists_only_guarded_pairs() -> None:
    files = {
        "flat": _frame(a=[0, 1, 2, 3, 4], b=[5, 5, 5, 5, 5.3]),
        "quiet": _frame(a=[0, 1, 2, 3, 4], b=[0, 0.002, 0, 0.002, 0.501]),
    }
    report = floor_report(files, W, pd.Series({"a": 0.1, "b": 0.1}))
    assert report[["file", "sensor"]].values.tolist() == [["flat", "b"], ["quiet", "b"]]
    flat, quiet = report.iloc[0], report.iloc[1]
    assert flat["max_abs_z_unguarded"] == np.inf
    assert flat["max_abs_z_guarded"] == pytest.approx(3.0)
    # quiet: window std sqrt(4e-6/3); deviation 0.5 -> unguarded ~433, guarded 5.
    assert quiet["max_abs_z_unguarded"] == pytest.approx(0.5 / math.sqrt(4e-6 / 3))
    assert quiet["max_abs_z_guarded"] == pytest.approx(5.0)


def test_floor_report_empty_when_nothing_is_guarded() -> None:
    report = floor_report({"ok": _frame(a=[0, 1, 2, 3, 4])}, W, pd.Series({"a": 0.1}))
    assert report.empty
    assert "max_abs_z_guarded" in report.columns
