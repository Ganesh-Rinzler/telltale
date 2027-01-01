"""The wiring from selected points to evidence, on the synthetic world (no real data)."""

import pytest

from telltale.data.cmapss import FEATURE_COLUMNS
from telltale.narrative.evidence import check_evidence
from telltale.narrative.inputs import ValidationSource
from telltale.narrative.points import Point
from telltale.serving.anomaly import SENSORS


@pytest.fixture(scope="module")
def source(world, narrative_world):
    """A ValidationSource without its loaders: the same services, engines and a recording."""
    s = object.__new__(ValidationSource)
    s.rul = narrative_world.rul_explain.rul
    s._rul_explain = narrative_world.rul_explain
    s._anomaly_explain = narrative_world.anomaly_explain
    s.anomaly = narrative_world.anomaly_explain.anomaly
    s._engines = {
        int(u): g[["cycle", *FEATURE_COLUMNS]].reset_index(drop=True)
        for u, g in world.frame.groupby("unit")
    }
    s._recordings = {"x/rec.csv": world.recording[SENSORS]}
    s.rows_not_scored = s.anomaly.window_rows
    return s


def test_a_rul_point_gets_the_evidence_of_the_history_up_to_its_cut(source, narrative_world):
    point = Point("rul", "1", 50)
    (evidence,) = source.evidence([point]).values()
    assert evidence == narrative_world.rul_evidence  # engine 1, cycles 1..50, as in the fixture
    check_evidence(evidence)


def test_a_cut_past_the_end_of_an_engine_is_refused(source):
    with pytest.raises(ValueError, match="no cycle"):
        source.evidence([Point("rul", "1", 10_000)])


def test_the_window_rows_equal_the_rows_the_service_does_not_score(source, world):
    assert source.rows_not_scored == source.anomaly.prepare(world.recording).rows_not_scored


def test_anomaly_points_are_scored_row_positions_and_must_be_alarms(source, world):
    scored = source.anomaly.score(world.recording)
    alarms = [int(i) for i in (scored.alarms.nonzero()[0])]
    assert alarms, "the synthetic burst should raise alarms"
    points = [Point("anomaly", "x/rec.csv", p) for p in alarms[:2]]
    evidence = source.evidence(points)
    assert list(evidence) == points
    for e in evidence.values():
        assert e["kind"] == "anomaly" and e["alarm"] is True
        check_evidence(e)
    quiet = int((~scored.alarms).nonzero()[0][0])
    with pytest.raises(ValueError, match="not one"):
        source.evidence([Point("anomaly", "x/rec.csv", quiet)])


def test_the_result_keeps_the_order_of_the_points(source, world):
    scored = source.anomaly.score(world.recording)
    alarms = [int(i) for i in scored.alarms.nonzero()[0]][:2]
    points = [
        Point("anomaly", "x/rec.csv", alarms[1]),
        Point("rul", "2", 60),
        Point("anomaly", "x/rec.csv", alarms[0]),
    ]
    assert list(source.evidence(points)) == points


def test_an_unknown_kind_is_refused(source):
    with pytest.raises(ValueError, match="Unknown kind"):
        source.evidence([Point("other", "1", 1)])


def test_the_module_reads_no_test_data():
    from pathlib import Path

    import telltale.narrative.inputs as inputs

    text = Path(inputs.__file__).read_text(encoding="utf-8")
    assert '"test"' not in text and "final_test" not in text
