"""Engine and sessions. The URL comes from the environment and is never written in code.

TELLTALE_DATABASE_URL (see settings.py) is postgresql+psycopg://user:password@host:5432/dbname,
or a SQLite URL for development without PostgreSQL. create_all runs at startup: it creates
missing tables and never alters existing ones.
"""

from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from telltale_api.tables import Base


def make_engine(url: str) -> Engine:
    """An engine for the URL. An in-memory SQLite database is shared by every thread, so the
    endpoints (which FastAPI runs in a thread pool) and the tests see one database."""
    if url.startswith("sqlite") and url in ("sqlite://", "sqlite:///:memory:"):
        return create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
    return create_engine(url, pool_pre_ping=True)


def init_db(engine: Engine) -> sessionmaker[Session]:
    """Create missing tables and return the session factory."""
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)
