"""The same round trips against a real PostgreSQL. Runs when TELLTALE_TEST_DATABASE_URL is set.

It works inside a schema of its own (search_path), created for the run and dropped afterwards, so
it never touches the tables of a development database. Locally the tests skip when the variable
is not set (start a throwaway postgres:17 container and point it at that); in CI the workflow
provides a PostgreSQL service and the guard test below fails if the variable is missing there, so
a broken service cannot quietly turn these tests back into skips. The migration tests against
PostgreSQL are in test_migrations.py and use the same variable.
"""

import os
import uuid
from collections.abc import Mapping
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

ENV_VAR = "TELLTALE_TEST_DATABASE_URL"
URL = os.environ.get(ENV_VAR)
needs_postgres = pytest.mark.skipif(not URL, reason=f"{ENV_VAR} is not set")


def ci_database_problem(env: Mapping[str, str]) -> str | None:
    """A problem message when running in CI without the PostgreSQL URL, else None."""
    if env.get("CI") and not env.get(ENV_VAR):
        return (
            f"CI is set but {ENV_VAR} is not: the PostgreSQL tests would be skipped. "
            "Check the postgres service container and the Test step of the workflow."
        )
    return None


def test_ci_does_not_skip_the_postgresql_tests():
    problem = ci_database_problem(os.environ)
    if problem:
        pytest.fail(problem)


@pytest.mark.parametrize(
    ("env", "fails"),
    [
        ({}, False),  # a developer machine: skipping is allowed
        ({"CI": "true"}, True),
        ({"CI": "true", ENV_VAR: ""}, True),
        ({"CI": "true", ENV_VAR: "postgresql+psycopg://x"}, False),
        ({ENV_VAR: "postgresql+psycopg://x"}, False),
    ],
)
def test_the_ci_guard_fails_only_in_ci_without_the_url(env, fails):
    assert (ci_database_problem(env) is not None) is fails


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


@needs_postgres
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


@needs_postgres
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


@needs_postgres
def test_restarting_does_not_duplicate_versions_on_postgresql(world, schema_url):
    settings = replace(world.settings, database_url=schema_url)
    for _ in range(2):
        with TestClient(create_app(settings)):
            pass
    app = create_app(settings)
    with TestClient(app):
        with Session(app.state.session_factory.kw["bind"]) as session:
            assert session.query(ModelVersion).count() == 2


@needs_postgres
def test_both_explain_endpoints_round_trip_on_postgresql(world, schema_url):
    app = create_app(replace(world.settings, database_url=schema_url))
    with TestClient(app) as client:
        body = cycles_payload(world, upto=40)
        rul = client.post("/rul/predict", json=body).json()
        explained = client.post(f"/predictions/{rul['id']}/explain", json={**body, "top_n": 5})
        assert explained.status_code == 200
        out = explained.json()
        total = out["base_value"] + sum(f["contribution"] for f in out["features"])
        assert total + out["other_contribution"] == pytest.approx(rul["point"], abs=1e-6)
        changed = {**body, "cycles": body["cycles"][:-1]}
        assert client.post(f"/predictions/{rul['id']}/explain", json=changed).status_code == 409

        recording = rows_payload(world)
        run = client.post("/anomaly/score", json=recording).json()
        rows = [world.iforest.window_rows, 125]
        response = client.post(
            f"/anomaly/runs/{run['id']}/explain", json={**recording, "row_indexes": rows}
        )
        assert response.status_code == 200
        assert [r["row_index"] for r in response.json()["rows"]] == rows
        listed = run["scores"][125 - world.iforest.window_rows]["score"]
        assert response.json()["rows"][1]["score"] == listed
