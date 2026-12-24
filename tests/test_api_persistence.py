"""Tests that results are written, can be read back, and that a failed write returns nothing."""

import uuid
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from telltale_api.main import StartupError, create_app
from telltale_api.tables import AnomalyEvent, AnomalyRun, ModelVersion, RulPrediction
from test_api import cycles_payload, rows_payload

from telltale.serving.events import alarm_segments


@pytest.fixture
def app(world):
    return create_app(world.settings)  # a fresh in-memory database for every test


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c


def count(app, table) -> int:
    with app.state.session_factory() as session:
        return session.scalar(select(func.count()).select_from(table))


# --- startup ---


def test_the_service_refuses_to_start_without_a_database_url(world):
    with pytest.raises(StartupError, match="TELLTALE_DATABASE_URL"):
        with TestClient(create_app(replace(world.settings, database_url=None))):
            pass


def test_the_model_versions_are_recorded_once_per_start(app):
    with TestClient(app):
        assert count(app, ModelVersion) == 2


def test_two_starts_on_one_database_insert_each_version_once(world, tmp_path):
    url = f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}"
    settings = replace(world.settings, database_url=url)
    for _ in range(2):
        with TestClient(create_app(settings)):
            pass
    app = create_app(settings)
    with TestClient(app):
        assert count(app, ModelVersion) == 2


def test_the_stored_version_matches_the_manifest(client, app):
    version = client.get("/health").json()["models"]["rul"]["version"]
    with app.state.session_factory() as session:
        row = session.scalars(select(ModelVersion).where(ModelVersion.kind == "rul")).one()
    assert row.version == version and "rul_point.joblib" in row.artifact_sha256
    assert row.config_sha256["configs"] and row.config_sha256["splits"]


# --- RUL ---


def test_a_prediction_round_trips_through_post_and_get(client, world):
    posted = client.post("/rul/predict", json=cycles_payload(world, upto=40)).json()
    stored = client.get(f"/predictions/{posted['id']}").json()
    assert stored["id"] == posted["id"]
    assert stored["point"] == posted["point"]
    assert stored["interval"] == posted["interval"]
    assert stored["cycles_observed"] == 40 and stored["last_cycle"] == 40
    assert stored["method"] == "cqr" and stored["notes"] == posted["notes"]
    assert stored["model_version"]["version"] == posted["model_version"]
    assert stored["created_at"].endswith(("Z", "+00:00"))  # timezone-aware UTC


def test_the_same_request_twice_makes_two_rows_with_one_hash(client, app, world):
    payload = cycles_payload(world, upto=40)
    first = client.post("/rul/predict", json=payload).json()
    second = client.post("/rul/predict", json=payload).json()
    assert first["id"] != second["id"]
    assert count(app, RulPrediction) == 2
    a, b = (client.get(f"/predictions/{r['id']}").json() for r in (first, second))
    assert a["input_sha256"] == b["input_sha256"]


def test_another_history_has_another_hash(client, world):
    ids = [
        client.post("/rul/predict", json=cycles_payload(world, upto=n)).json()["id"]
        for n in (30, 31)
    ]
    hashes = {client.get(f"/predictions/{i}").json()["input_sha256"] for i in ids}
    assert len(hashes) == 2


def test_the_raw_history_is_not_stored(app, client, world):
    client.post("/rul/predict", json=cycles_payload(world, upto=10))
    columns = {c.name for c in RulPrediction.__table__.columns}
    assert not any(c.startswith("sensor") for c in columns)


# --- anomaly ---


def test_a_run_round_trips_with_its_events(client, world):
    posted = client.post("/anomaly/score", json=rows_payload(world)).json()
    run = client.get(f"/anomaly/runs/{posted['id']}").json()
    window = world.iforest.window_rows
    flags = [row["alarm"] for row in posted["scores"]]
    expected = alarm_segments(flags, [row["score"] for row in posted["scores"]])
    assert run["n_rows"] == posted["n_rows"] and run["rows_not_scored"] == window
    assert run["n_scored"] == len(posted["scores"])
    assert run["n_alarm_rows"] == posted["n_alarms"] == sum(flags)
    assert run["n_events"] == len(run["events"]) == len(expected)
    assert sum(e["n_rows"] for e in run["events"]) == run["n_alarm_rows"]
    for event, seg in zip(run["events"], expected, strict=True):
        assert event["start_row"] == window + seg.start and event["end_row"] == window + seg.end
        assert event["start_time"][:19] == posted["scores"][seg.start]["datetime"][:19]
        assert event["end_time"][:19] == posted["scores"][seg.end]["datetime"][:19]
        assert event["max_score"] == seg.max_score
    assert [e["position"] for e in run["events"]] == list(range(len(expected)))


def test_the_synthetic_burst_gives_at_least_one_event(client, world):
    run = client.get(
        f"/anomaly/runs/{client.post('/anomaly/score', json=rows_payload(world)).json()['id']}"
    )
    assert run.json()["n_events"] >= 1


def test_no_alarms_gives_a_run_with_no_events(world):
    app = create_app(world.settings)
    with TestClient(app) as c:
        app.state.anomaly.threshold = 1e9  # above every score, on the live service only
        posted = c.post("/anomaly/score", json=rows_payload(world)).json()
        run = c.get(f"/anomaly/runs/{posted['id']}").json()
        events_stored = count(app, AnomalyEvent)
    assert posted["n_alarms"] == 0 and run["n_alarm_rows"] == 0
    assert run["n_events"] == 0 and run["events"] == [] and events_stored == 0


def test_a_run_stores_no_per_row_scores(app):
    columns = {c.name for c in AnomalyRun.__table__.columns} | {
        c.name for c in AnomalyEvent.__table__.columns
    }
    assert not {"scores", "score"} & columns


# --- lookups ---


def test_an_unknown_id_is_404_and_a_malformed_one_is_422(client):
    for path in ("/predictions", "/anomaly/runs"):
        assert client.get(f"{path}/{uuid.uuid4()}").status_code == 404
        assert client.get(f"{path}/not-a-uuid").status_code == 422


def test_a_prediction_id_is_not_a_run_id(client, world):
    posted = client.post("/rul/predict", json=cycles_payload(world, upto=20)).json()
    assert client.get(f"/anomaly/runs/{posted['id']}").status_code == 404


# --- a failed write ---


class FailingCommit(Session):
    def commit(self):
        raise OperationalError("COMMIT", {}, Exception("database is down"))


def break_commits(app):
    good = app.state.session_factory
    app.state.good_factory = good
    app.state.session_factory = lambda: FailingCommit(bind=good.kw["bind"], expire_on_commit=False)


def test_a_failed_write_is_a_503_with_no_result_and_nothing_stored(app, world):
    with TestClient(app, raise_server_exceptions=False) as c:
        before = (count(app, RulPrediction), count(app, AnomalyRun), count(app, AnomalyEvent))
        break_commits(app)
        rul = c.post("/rul/predict", json=cycles_payload(world, upto=30))
        anomaly = c.post("/anomaly/score", json=rows_payload(world))
        app.state.session_factory = app.state.good_factory
        after = (count(app, RulPrediction), count(app, AnomalyRun), count(app, AnomalyEvent))
    for response in (rul, anomaly):
        assert response.status_code == 503
        assert "point" not in response.text and "scores" not in response.text
    assert before == after


def test_a_failed_write_is_a_503_not_an_internal_error(app, world):
    """The catch-all 500 handler is installed, and a failed write still does not reach it."""
    assert Exception in app.exception_handlers
    with TestClient(app, raise_server_exceptions=False) as c:
        break_commits(app)
        responses = [
            c.post("/rul/predict", json=cycles_payload(world, upto=30)),
            c.post("/anomaly/score", json=rows_payload(world)),
        ]
        app.state.session_factory = app.state.good_factory
    for response in responses:
        assert response.status_code == 503
        assert response.json() != {"detail": "internal error"}
        assert "could not be recorded" in response.json()["detail"]


def test_an_internal_failure_stores_nothing(app, world, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    with TestClient(app, raise_server_exceptions=False) as c:
        monkeypatch.setattr(app.state.rul, "predict", broken)
        monkeypatch.setattr(app.state.anomaly, "score", broken)
        before = (count(app, RulPrediction), count(app, AnomalyRun), count(app, AnomalyEvent))
        assert c.post("/rul/predict", json=cycles_payload(world, upto=30)).status_code == 500
        assert c.post("/anomaly/score", json=rows_payload(world)).status_code == 500
        after = (count(app, RulPrediction), count(app, AnomalyRun), count(app, AnomalyEvent))
    assert before == after
