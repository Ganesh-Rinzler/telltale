"""Engine and sessions. The URL comes from the environment and is never written in code.

TELLTALE_DATABASE_URL (see settings.py) is postgresql+psycopg://user:password@host:5432/dbname,
or a SQLite URL for development without PostgreSQL. The schema is created and changed only by the
Alembic migrations (services/api/migrations), which init_db runs at startup; there is no
create_all.
"""

from __future__ import annotations

import re

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from telltale_api.migrate import upgrade_to_head

HOST = re.compile(r"[A-Za-z0-9._-]+|[0-9A-Fa-f:.]+")  # a host name, an IPv4 or an IPv6 address


class DatabaseUrlError(ValueError):
    """The database URL cannot be right. The message never contains the URL or the password."""


def check_database_url(url: str) -> None:
    """Refuse a URL whose host part is not a host name, before any connection is tried.

    The usual cause is a password with an @ in it: the URL then splits at the first @ and the
    rest of the password becomes part of the host name. Nothing from the URL is quoted.
    """
    try:
        parsed = make_url(url)
    except ArgumentError:
        raise DatabaseUrlError("the database URL cannot be parsed") from None
    if parsed.get_backend_name() == "sqlite":
        return
    if not parsed.host or not HOST.fullmatch(parsed.host):
        raise DatabaseUrlError(
            "the host part of the database URL is not a valid host name. If the password "
            "contains characters such as @ : / ? # or %, percent-encode it in the URL; with "
            "Docker Compose use a password of letters and digits only. The URL and the "
            "password are not shown."
        )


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
