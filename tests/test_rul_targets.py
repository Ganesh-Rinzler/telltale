"""Tests for the capped RUL training target."""

import numpy as np
import pytest

from telltale.rul.targets import cap_rul


def test_values_below_at_and_above_the_cap():
    assert cap_rul([0, 124, 125, 126, 300], 125).tolist() == [0, 124, 125, 125, 125]


def test_input_is_not_modified():
    rul = np.array([10, 200])
    cap_rul(rul, 125)
    assert rul.tolist() == [10, 200]


@pytest.mark.parametrize("cap", [0, -5, 1.5, True, "125"])
def test_bad_cap(cap):
    with pytest.raises(ValueError, match="cap"):
        cap_rul([1, 2], cap)


@pytest.mark.parametrize("rul", [[], [[1, 2]], [1, -1], [1, float("nan")]])
def test_bad_rul(rul):
    with pytest.raises(ValueError, match="rul"):
        cap_rul(rul, 125)


def test_no_cap_returns_a_checked_copy():
    rul = np.array([10, 200, 400])
    out = cap_rul(rul, None)
    assert out.tolist() == [10, 200, 400]
    out[0] = 0
    assert rul[0] == 10
    with pytest.raises(ValueError, match="rul"):
        cap_rul([1, -1], None)
