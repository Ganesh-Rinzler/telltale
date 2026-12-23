"""The same round trips against a real PostgreSQL. Runs only when TELLTALE_TEST_DATABASE_URL is set.

It works inside a schema of its own (search_path), created for the run and dropped afterwards, so
it never touches the tables of a development database. It skips in CI, where the variable is not
set. Start a local PostgreSQL as described in docs/plans/23-12-2026_plan_api-persistence.md.
"""

import os
import uuid
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from telltale_api.main import create_app
from telltale_api.tables import ModelVersion
from test_api import cycles_payload, rows_payload

URL = os.environ.get("TELLTALE_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TELLTALE_TEST_DATABASE_URL is not set")


@pytest.fixture
def schema_url():
    schema = f"tt_test_{uuid.uuid4().hex[:12]}"
    admin = create_engine(URL, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    scoped = make_url(URL).update_query_dict({"options": f"-csearch_path={schema}"})
    yield scoped.render_as_string(hide_password=False)
    with admin.connect() as connection:
        connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
    admin.dispose()


def test_both_endpoints_round_trip_on_postgresql(world, schema_url):
    app = create_app(replace(world.settings, database_url=schema_url))
    with TestClient(app) as client:
        rul = client.post("/rul/predict", json=cycles_payload(world, upto=40)).json()
        stored = client.get(f"/predictions/{rul['id']}").json()
        assert stored["point"] == rul["point"] and stored["interval"] == rul["interval"]
        assert stored["created_at"].endswith(("Z", "+00:00"))

        anomaly = client.post("/anomaly/score", json=rows_payload(world)).json()
        run = client.get(f"/anomaly/runs/{anomaly['id']}").json()
        assert run["n_alarm_rows"] == anomaly["n_alarms"]
        assert sum(e["n_rows"] for e in run["events"]) == run["n_alarm_rows"]

        with app.state.session_factory() as session:
            assert session.query(ModelVersion).count() == 2


def test_the_model_version_is_unique_per_kind_on_postgresql(world, schema_url):
    app = create_app(replace(world.settings, database_url=schema_url))
    with TestClient(app):
        with app.state.session_factory() as session:
            existing = session.scalars(select(ModelVersion)).first()
            session.add(
                ModelVersion(
                    kind=existing.kind,
                    version=existing.version,
                    artifact_sha256={},
                    config_sha256={},
                    sklearn_version="x",
                    git_commit="x",
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()


def test_restarting_does_not_duplicate_versions_on_postgresql(world, schema_url):
    settings = replace(world.settings, database_url=schema_url)
    for _ in range(2):
        with TestClient(create_app(settings)):
            pass
    app = create_app(settings)
    with TestClient(app):
        with Session(app.state.session_factory.kw["bind"]) as session:
            assert session.query(ModelVersion).count() == 2
