"""Which validation points are narrated: disjoint sets, validation ids only, a fixed rule."""

import numpy as np
import pytest

from telltale.narrative import points as pt
from telltale.narrative.points import Point

UNITS = [3, 7, 12, 15, 21, 30, 31, 44, 50, 56, 60, 61, 70, 77, 80, 82, 88, 91, 95, 99]
CUTS = {u: [10 * u + 5 * j for j in range(1, 6)] for u in UNITS}
SELECTION = {
    "other/1.csv": np.array([], dtype=int),
    "other/2.csv": np.array([4, 9, 40, 41, 50, 60, 70, 80, 90, 100, 110, 120, 130]),
    "valve1/0.csv": np.array([7, 8, 9]),
    "valve1/1.csv": np.array([30, 3, 20, 10, 5, 8, 6, 12, 11, 13, 14, 15]),  # unsorted on purpose
    "valve2/0.csv": np.array([2]),
}


def test_the_development_engines_are_the_four_smallest_ids():
    dev, evaluation = pt.split_engines(reversed(UNITS))
    assert dev == [3, 7, 12, 15]
    assert evaluation == UNITS[4:]
    assert not set(dev) & set(evaluation)
    assert sorted(dev + evaluation) == UNITS


def test_too_few_engines_are_refused():
    with pytest.raises(ValueError, match="more than"):
        pt.split_engines([1, 2, 3, 4])


def test_rul_points_are_in_engine_then_cycle_order():
    points = pt.rul_points(CUTS, [7, 3])
    assert [p.group for p in points[:5]] == ["3"] * 5
    assert points[0] == Point("rul", "3", 35)
    assert [p.position for p in points[:5]] == sorted(p.position for p in points[:5])
    assert len(points) == 10


def test_rul_points_for_an_engine_without_cuts_are_refused():
    with pytest.raises(ValueError, match="No cuts"):
        pt.rul_points(CUTS, [3, 999])


def test_the_development_file_is_the_first_one_with_alarms():
    dev, evaluation = pt.split_alarms(SELECTION)
    assert {p.group for p in dev} == {"other/2.csv"}
    assert [p.position for p in dev] == sorted(SELECTION["other/2.csv"].tolist())
    assert len(dev) == 13  # every selected alarm of that file
    assert "other/2.csv" not in {p.group for p in evaluation}
    assert "other/1.csv" not in {p.group for p in evaluation}  # no alarms: nothing to take


def test_the_evaluation_takes_the_first_ten_alarms_by_position_of_each_other_file():
    _, evaluation = pt.split_alarms(SELECTION)
    by_file = {}
    for p in evaluation:
        by_file.setdefault(p.group, []).append(p.position)
    assert by_file["valve1/1.csv"] == sorted(SELECTION["valve1/1.csv"])[:10]
    assert by_file["valve1/0.csv"] == [7, 8, 9]
    assert by_file["valve2/0.csv"] == [2]
    assert all(len(v) <= pt.EVAL_ALARMS_PER_FILE for v in by_file.values())


def test_the_alarm_sets_share_no_file():
    dev, evaluation = pt.split_alarms(SELECTION)
    assert not {p.group for p in dev} & {p.group for p in evaluation}


def test_a_selection_with_fewer_than_two_files_is_refused():
    with pytest.raises(ValueError, match="two files"):
        pt.split_alarms({"a/1": np.array([1, 2]), "a/2": np.array([], dtype=int)})


def test_the_two_sets_share_no_engine_and_no_file():
    dev, evaluation = pt.development_and_evaluation(UNITS, CUTS, SELECTION)
    for kind in ("rul", "anomaly"):
        a = {p.group for p in dev if p.kind == kind}
        b = {p.group for p in evaluation if p.kind == kind}
        assert a and b and not a & b
    assert not set(dev) & set(evaluation)


def test_the_sizes_match_the_plan():
    dev, evaluation = pt.development_and_evaluation(UNITS, CUTS, SELECTION)
    assert sum(p.kind == "rul" for p in dev) == 4 * 5
    assert sum(p.kind == "rul" for p in evaluation) == (len(UNITS) - 4) * 5


def test_only_the_given_validation_ids_can_appear():
    dev, evaluation = pt.development_and_evaluation(UNITS, CUTS, SELECTION)
    engines = {p.group for p in [*dev, *evaluation] if p.kind == "rul"}
    files = {p.group for p in [*dev, *evaluation] if p.kind == "anomaly"}
    assert engines <= {str(u) for u in UNITS}
    assert files <= set(SELECTION)
    # engines that are not validation engines are not in the result even if cuts exist for them
    cuts = {**CUTS, 1000: [50, 60]}
    dev, evaluation = pt.development_and_evaluation(UNITS, cuts, SELECTION)
    assert "1000" not in {p.group for p in [*dev, *evaluation]}


def test_point_ids_are_unique_and_readable():
    dev, evaluation = pt.development_and_evaluation(UNITS, CUTS, SELECTION)
    ids = [p.point_id for p in [*dev, *evaluation]]
    assert len(ids) == len(set(ids))
    assert Point("rul", "3", 35).point_id == "rul/3/35"


def test_the_selection_is_deterministic():
    first = pt.development_and_evaluation(UNITS, CUTS, SELECTION)
    second = pt.development_and_evaluation(list(reversed(UNITS)), CUTS, SELECTION)
    assert first == second


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, []),
        (1, [10]),
        (2, [5, 15]),
        (4, [2, 7, 12, 17]),
        (20, list(range(20))),
        (99, list(range(20))),
    ],
)
def test_spread_picks_evenly(n, expected):
    items = [Point("rul", "1", i) for i in range(20)]
    assert [p.position for p in pt.spread(items, n)] == expected


def test_spread_refuses_a_negative_count():
    with pytest.raises(ValueError):
        pt.spread([], -1)
