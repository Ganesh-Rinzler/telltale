"""Alembic environment for the Telltale API.

Two ways in: the API passes a connection it already holds (config.attributes["connection"]), which
is how it migrates at startup and how tests migrate an in-memory SQLite database; the command line
builds an engine from TELLTALE_DATABASE_URL. The models' metadata is the target, so
`alembic check` and the tests can compare the migrations with tables.py.
"""

from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool
from telltale_api.settings import ENV_VAR
from telltale_api.tables import Base

config = context.config
if config.config_file_name is not None and "connection" not in config.attributes:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _database_url() -> str:
    url = os.environ.get(ENV_VAR)
    if not url:
        raise RuntimeError(f"{ENV_VAR} is not set; alembic needs a database URL.")
    return url


def _configure(**kwargs) -> None:
    # render_as_batch: later ALTERs also work on SQLite; harmless on PostgreSQL.
    context.configure(
        target_metadata=target_metadata, compare_type=True, render_as_batch=True, **kwargs
    )


def run_migrations_offline() -> None:
    """Emit the SQL instead of running it (alembic upgrade head --sql)."""
    _configure(url=_database_url(), literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connection = config.attributes.get("connection")
    if connection is not None:
        _configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()
        return
    engine = create_engine(_database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        _configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
