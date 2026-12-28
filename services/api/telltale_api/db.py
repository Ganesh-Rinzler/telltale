"""Engine and sessions. The URL comes from the environment and is never written in code.

TELLTALE_DATABASE_URL (see settings.py) is postgresql+psycopg://user:password@host:5432/dbname,
or a SQLite URL for development without PostgreSQL. The schema is created and changed only by the
Alembic migrations (services/api/migrations), which init_db runs at startup; there is no
create_all.
"""

from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from telltale_api.migrate import upgrade_to_head


def make_engine(url: str) -> Engine:
    """An engine for the URL. An in-memory SQLite database is shared by every thread, so the
    endpoints (which FastAPI runs in a thread pool) and the tests see one database."""
    if url.startswith("sqlite") and url in ("sqlite://", "sqlite:///:memory:"):
        return create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
    return create_engine(url, pool_pre_ping=True)


def init_db(engine: Engine) -> sessionmaker[Session]:
    """Migrate the database to the newest revision and return the session factory.

    Raises migrate.MigrationRefused for a database made before migrations existed or by newer code.
    """
    upgrade_to_head(engine)
    return sessionmaker(engine, expire_on_commit=False)
