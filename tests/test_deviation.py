"""The sensor-deviation view: ranges from training rows only, signed distance outside them."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.prepare import prepare_files
from telltale.explain.deviation import (
    deviation,
    fit_ranges,
    fit_ranges_from_training,
    inside,
    ranked_outside,
)

SENSORS = ["a", "b", "c"]


def _ranges():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.uniform(0.0, 10.0, size=(2000, 3)), columns=SENSORS)
    return fit_ranges(rows), rows


def test_ranges_are_the_requested_percentiles():
    ranges, rows = _ranges()
    assert ranges.lo.to_dict() == pytest.approx(rows.quantile(0.005).to_dict())
    assert ranges.hi.to_dict() == pytest.approx(rows.quantile(0.995).to_dict())
    assert ranges.n_rows == 2000


def test_zero_inside_and_signed_outside_in_range_widths():
    ranges, _ = _ranges()
    width = ranges.hi - ranges.lo
    mid = (ranges.lo + ranges.hi) / 2
    values = pd.DataFrame(
        [
            mid.to_dict(),
            (ranges.hi + 2 * width).to_dict(),
            (ranges.lo - 0.5 * width).to_dict(),
            ranges.hi.to_dict(),  # exactly on the edge is inside
        ]
    )
    dev = deviation(values, ranges)
    assert (dev.iloc[0] == 0).all()
    assert dev.iloc[1].to_numpy() == pytest.approx([2.0, 2.0, 2.0])
    assert dev.iloc[2].to_numpy() == pytest.approx([-0.5, -0.5, -0.5])
    assert (dev.iloc[3] == 0).all()


def test_monotone_in_the_distance_and_symmetric_example():
    ranges, _ = _ranges()
    step = (ranges.hi - ranges.lo) / 4
    above = deviation(pd.DataFrame([(ranges.hi + n * step).to_dict() for n in (1, 2, 3)]), ranges)
    assert (above["a"].diff().dropna() > 0).all()
    below = deviation(pd.DataFrame([(ranges.lo - n * step).to_dict() for n in (1, 2, 3)]), ranges)
    assert np.allclose(above.to_numpy(), -below.to_numpy())


def test_ranked_outside_orders_by_absolute_deviation_and_lists_inside():
    row = pd.Series({"a": 0.0, "b": -2.0, "c": 0.5, "d": 0.0})
    assert ranked_outside(row) == [("b", -2.0), ("c", 0.5)]
    assert ranked_outside(row, 1) == [("b", -2.0)]
    assert inside(row) == ["a", "d"]
    assert ranked_outside(pd.Series({"a": 0.0, "b": 0.0})) == []  # all inside: no ranking


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        fit_ranges(pd.DataFrame({"a": []}))
    with pytest.raises(ValueError, match="zero width"):
        fit_ranges(pd.DataFrame({"a": [1.0] * 10}))
    with pytest.raises(ValueError):
        fit_ranges(pd.DataFrame({"a": [1.0, 2.0]}), lower=60, upper=40)
    with pytest.raises(ValueError):
        fit_ranges(pd.DataFrame({"a": [1.0, np.nan]}))
    ranges, _ = _ranges()
    with pytest.raises(ValueError, match="lack"):
        deviation(pd.DataFrame({"a": [1.0]}), ranges)


def _training_files():
    from conftest import make_recording

    frames = {
        f"x/{i}": make_recording(300, seed=i).assign(anomaly=0, changepoint=0) for i in range(3)
    }
    floor = pd.Series(
        1.0, index=[c for c in frames["x/0"].columns if c not in ("anomaly", "changepoint")]
    )
    return prepare_files(frames, 20, floor)


def test_ranges_come_from_the_normal_rows_of_the_given_training_files_only():
    files = _training_files()
    sensors = list(files["x/0"][0].columns)
    ranges = fit_ranges_from_training(files, 10, sensors)
    # one row per file contributes m normal scored rows each; 3 files
    assert ranges.n_rows == 3 * (300 - 20)
    # changing a file that is not passed changes nothing; changing one that is passed does
    again = fit_ranges_from_training(_training_files(), 10, sensors)
    assert ranges.lo.equals(again.lo) and ranges.hi.equals(again.hi)
    altered = dict(files)
    std, scored, labels = altered["x/0"]
    altered["x/0"] = (std + 5.0, scored, labels)
    assert not fit_ranges_from_training(altered, 10, sensors).hi.equals(ranges.hi)
