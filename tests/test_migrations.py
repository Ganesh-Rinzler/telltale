"""The Alembic migrations: the baseline equals what create_all made, legacy databases are refused.

SQLite always; PostgreSQL too when TELLTALE_TEST_DATABASE_URL is set (each test works in a schema
of its own, created and dropped by the fixture). The signature comparison is what "exactly" means:
tables, columns with their compiled types and nullability, primary keys, foreign keys, unique
constraints and indexes.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import replace

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from telltale_api import migrate
from telltale_api.main import StartupError, create_app
from telltale_api.tables import Base, ModelVersion

APP_TABLES = {"model_versions", "rul_predictions", "anomaly_runs", "anomaly_events"}
PG_URL = os.environ.get("TELLTALE_TEST_DATABASE_URL")


def schema_signature(engine: Engine) -> dict:
    """Everything the baseline must reproduce, as plain data (alembic_version left out)."""
    inspector = inspect(engine)
    signature = {}
    for table in sorted(set(inspector.get_table_names()) - {"alembic_version"}):
        signature[table] = {
            "columns": [
                (c["name"], c["type"].compile(dialect=engine.dialect), c["nullable"])
                for c in inspector.get_columns(table)
            ],
            "primary_key": inspector.get_pk_constraint(table)["constrained_columns"],
            "foreign_keys": sorted(
                (
                    fk["name"],
                    tuple(fk["constrained_columns"]),
                    fk["referred_table"],
                    tuple(fk["referred_columns"]),
                )
                for fk in inspector.get_foreign_keys(table)
            ),
            "unique": sorted(
                (u["name"], tuple(u["column_names"]))
                for u in inspector.get_unique_constraints(table)
            ),
            "indexes": sorted(
                (i["name"], tuple(i["column_names"]), bool(i["unique"]))
                for i in inspector.get_indexes(table)
            ),
        }
    return signature


def migrated(engine: Engine) -> str:
    return migrate.upgrade_to_head(engine)


def stamp(engine: Engine, revision: str) -> None:
    config = migrate.alembic_config()
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.stamp(config, revision)


def downgrade_to_base(engine: Engine) -> None:
    config = migrate.alembic_config()
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "base")


def current_revision(engine: Engine) -> str | None:
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()


@pytest.fixture
def sqlite_engine(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}")
    yield engine
    engine.dispose()


@pytest.fixture
def pg_engines():
    """Make engines, each in a schema of its own on the test PostgreSQL; drop them afterwards.

    The factory skips the test when TELLTALE_TEST_DATABASE_URL is not set.
    """
    if not PG_URL:

        def unavailable() -> Engine:
            pytest.skip("TELLTALE_TEST_DATABASE_URL is not set")

        yield unavailable
        return
    admin = create_engine(PG_URL, isolation_level="AUTOCOMMIT")
    schemas, engines = [], []

    def make() -> Engine:
        schema = f"tt_mig_{uuid.uuid4().hex[:12]}"
        with admin.connect() as connection:
            connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        schemas.append(schema)
        url = make_url(PG_URL).update_query_dict({"options": f"-csearch_path={schema}"})
        engine = create_engine(url.render_as_string(hide_password=False))
        engines.append(engine)
        return engine

    yield make
    for engine in engines:
        engine.dispose()
    with admin.connect() as connection:
        for schema in schemas:
            connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
    admin.dispose()


@pytest.fixture(params=["sqlite", "postgresql"])
def engine(request, sqlite_engine, pg_engines):
    return sqlite_engine if request.param == "sqlite" else pg_engines()


# --- what the migration creates ---


def test_the_migrations_have_one_head():
    assert migrate.head_revision() == "0001"


def test_upgrade_on_an_empty_database_creates_the_four_tables(engine):
    assert migrated(engine) == "0001"
    assert set(inspect(engine).get_table_names()) == APP_TABLES | {"alembic_version"}
    assert current_revision(engine) == "0001"


def test_upgrading_twice_changes_nothing(engine):
    migrated(engine)
    before = schema_signature(engine)
    migrated(engine)
    assert schema_signature(engine) == before and current_revision(engine) == "0001"


def test_downgrade_removes_the_four_tables(engine):
    migrated(engine)
    downgrade_to_base(engine)
    assert set(inspect(engine).get_table_names()) <= {"alembic_version"}
    assert current_revision(engine) is None


def test_the_baseline_has_exactly_the_schema_create_all_makes(sqlite_engine, pg_engines):
    pairs = [(sqlite_engine, create_engine(f"sqlite:///{sqlite_engine.url.database}.ref"))]
    if PG_URL:
        pairs.append((pg_engines(), pg_engines()))
    for via_alembic, via_create_all in pairs:
        Base.metadata.create_all(via_create_all)
        migrated(via_alembic)
        assert schema_signature(via_alembic) == schema_signature(via_create_all)
        assert set(schema_signature(via_alembic)) == APP_TABLES
        via_create_all.dispose()


def test_the_models_and_the_migrations_do_not_differ(engine):
    """A change to tables.py without a new revision fails here."""
    migrated(engine)
    with engine.connect() as connection:
        context = MigrationContext.configure(connection, opts={"compare_type": True})
        assert compare_metadata(context, Base.metadata) == []


# --- databases the app must refuse ---


def _legacy(engine: Engine) -> None:
    Base.metadata.create_all(engine)


def test_a_database_made_by_create_all_is_refused_and_left_alone(engine):
    _legacy(engine)
    before = schema_signature(engine)
    with pytest.raises(migrate.MigrationRefused, match="stamp 0001"):
        migrated(engine)
    assert schema_signature(engine) == before and "alembic_version" not in (
        inspect(engine).get_table_names()
    )


def test_after_stamping_a_legacy_database_starts_and_keeps_its_rows(world, tmp_path):
    url = f"sqlite:///{(tmp_path / 'legacy.sqlite').as_posix()}"
    engine = create_engine(url)
    _legacy(engine)
    with Session(engine) as session:
        session.add(
            ModelVersion(
                kind="rul",
                version="old",
                artifact_sha256={},
                config_sha256={},
                sklearn_version="x",
                git_commit="x",
            )
        )
        session.commit()
    settings = replace(world.settings, database_url=url)
    with pytest.raises(StartupError, match="stamp 0001"):
        with TestClient(create_app(settings)):
            pass
    stamp(engine, "0001")
    with TestClient(create_app(settings)):
        pass
    with Session(engine) as session:
        versions = {v.version for v in session.scalars(select(ModelVersion))}
    assert "old" in versions and len(versions) == 3  # the old row plus the two served versions
    engine.dispose()


def test_a_revision_these_migrations_do_not_know_is_refused(engine):
    migrated(engine)
    with engine.begin() as connection:
        connection.execute(text("UPDATE alembic_version SET version_num = 'zzzz'"))
    with pytest.raises(migrate.MigrationRefused, match="zzzz"):
        migrated(engine)


def test_the_app_does_not_call_create_all_at_startup(world, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("create_all was called")

    monkeypatch.setattr(Base.metadata, "create_all", refuse)
    with TestClient(create_app(world.settings)) as client:
        assert client.get("/health").status_code == 200
