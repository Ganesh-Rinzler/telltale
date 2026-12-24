"""Hand-checkable tests for the interval metrics and the copied band edges."""

import pytest

from telltale.eval import bands
from telltale.eval.interval_metrics import interval_metrics, interval_table, metrics_by_band
from telltale.rul import final_eval

# Three points with the interval 40..60: truth inside, 10 below, 5 above.
LOWER, UPPER, TRUE = [40, 40, 40], [60, 60, 60], [50, 30, 65]


def test_band_edges_equal_the_stage_2_values() -> None:
    assert bands.TRUE_BANDS == final_eval.TRUE_BANDS
    assert bands.OBSERVED_BANDS == final_eval.OBSERVED_BANDS
    for band in (*bands.TRUE_BANDS, *bands.OBSERVED_BANDS):
        assert bands.band_label(band) == final_eval.band_label(band)
        for edge in (band[0] - 1, band[0], band[1] or 1000, (band[1] or 1000) + 1):
            assert bands.in_band(edge, band) == final_eval.in_band(edge, band)


def test_metrics_by_hand() -> None:
    m = interval_metrics(LOWER, UPPER, TRUE)
    assert m.n == 3 and m.n_misses == 2
    assert m.coverage == pytest.approx(1 / 3)
    assert m.mean_width == 20
    # 20, then 20 + 20*10 = 220, then 20 + 20*5 = 120.
    assert m.interval_score == pytest.approx((20 + 220 + 120) / 3)
    assert (m.late_share, m.early_share) == (0.5, 0.5)


def test_truth_on_a_bound_is_covered() -> None:
    m = interval_metrics([40, 40], [60, 60], [40, 60])
    assert (m.coverage, m.n_misses, m.interval_score) == (1.0, 0, 20.0)
    assert m.late_share is None and m.early_share is None


def test_late_and_early_cost_the_same_but_are_told_apart() -> None:
    late = interval_metrics([40], [60], [33])
    early = interval_metrics([40], [60], [67])
    assert late.interval_score == early.interval_score == pytest.approx(160)
    assert (late.late_share, late.early_share) == (1.0, 0.0)
    assert (early.late_share, early.early_share) == (0.0, 1.0)


def test_alpha_changes_only_the_penalty() -> None:
    a, b = interval_metrics(LOWER, UPPER, TRUE), interval_metrics(LOWER, UPPER, TRUE, alpha=0.2)
    assert (a.coverage, a.mean_width) == (b.coverage, b.mean_width)
    assert b.interval_score == pytest.approx((20 + 120 + 70) / 3)


def test_by_band_splits_at_the_edges_and_leaves_empty_bands() -> None:
    true = [30, 31, 60, 61]
    got = metrics_by_band(true, bands.TRUE_BANDS, [0] * 4, [45] * 4, true)
    assert [label for label, _ in got] == ["0 to 30", "31 to 60", "61 to 100", "over 100"]
    assert [m.n if m else 0 for _, m in got] == [1, 2, 1, 0]
    assert got[1][1].coverage == 0.5 and got[3][1] is None


def test_a_point_outside_every_band_raises() -> None:
    with pytest.raises(ValueError, match="exactly one band"):
        metrics_by_band([30.5], bands.TRUE_BANDS, [0], [40], [30.5])
    with pytest.raises(ValueError, match="differ in length"):
        metrics_by_band([1, 2], bands.TRUE_BANDS, [0], [40], [30])


def test_table_has_the_pooled_row_first_then_both_breakdowns() -> None:
    lines = interval_table(LOWER, UPPER, TRUE, observed=[50, 70, 200]).splitlines()
    assert lines[2] == "| all | 3 | 33.3% | 20.00 | 120.00 | 2 | 50.0% | 50.0% |"
    assert lines[3].startswith("| true RUL 0 to 30 | 1 | 0.0% |")
    assert lines[5] == "| true RUL 61 to 100 | 1 | 0.0% | 20.00 | 120.00 | 1 | 0.0% | 100.0% |"
    assert lines[6] == "| true RUL over 100 | 0 | - | - | - | - | - | - |"
    assert lines[7].startswith("| cycles observed 1 to 60 | 1 | 100.0% |")


@pytest.mark.parametrize(
    ("lower", "upper", "true", "message"),
    [
        ([], [], [], "non-empty"),
        ([[1]], [[2]], [[1]], "one-dimensional"),
        ([1, 2], [3], [2], "differ in length"),
        ([1], [float("inf")], [2], "finite"),
        ([1], [3], [float("nan")], "finite"),
        ([5], [4], [4], "above upper"),
    ],
)
def test_bad_inputs(lower, upper, true, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        interval_metrics(lower, upper, true)


@pytest.mark.parametrize("alpha", [0, 1, -0.1])
def test_bad_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        interval_metrics(LOWER, UPPER, TRUE, alpha=alpha)
