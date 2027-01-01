"""Run the Alembic migrations from inside the API process, and refuse databases it cannot trust.

`upgrade_to_head` is what the API calls at startup in place of `create_all`. It runs in one
transaction on one connection (so an in-memory SQLite database used by the tests is migrated in
place). It refuses, and changes nothing, when:
  - the database has Telltale tables but no `alembic_version` table: it was made by the Stage 3
    code with create_all. It is never stamped automatically; the message says how to do it;
  - the database is at a revision this code does not know (for example a newer version's).
Several API replicas starting together would each run this; with more than one replica the
upgrade needs its own step first.
"""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, inspect

from telltale_api.tables import Base

MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "migrations"
ALEMBIC_INI = Path(__file__).resolve().parents[1] / "alembic.ini"
STAMP_COMMAND = "uv run alembic -c services/api/alembic.ini stamp 0001"


class MigrationRefused(RuntimeError):
    """The database cannot be migrated safely; nothing was changed."""


def alembic_config() -> Config:
    """A Config built in code: no ini file, so no logging setup is touched at startup."""
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    return config


def head_revision() -> str:
    heads = ScriptDirectory.from_config(alembic_config()).get_heads()
    if len(heads) != 1:
        raise MigrationRefused(f"The migrations have {len(heads)} heads; expected exactly one.")
    return heads[0]


def upgrade_to_head(engine: Engine) -> str:
    """Bring the database to the newest revision; return that revision."""
    config = alembic_config()
    known = {r.revision for r in ScriptDirectory.from_config(config).walk_revisions()}
    with engine.begin() as connection:
        current = MigrationContext.configure(connection).get_current_revision()
        existing = set(inspect(connection).get_table_names())
        if current is None and existing & set(Base.metadata.tables):
            raise MigrationRefused(
                "The database has Telltale tables but no alembic_version table, so it was made "
                "before migrations existed. If its tables are the Stage 3 ones, mark it once "
                f"with `{STAMP_COMMAND}` (TELLTALE_DATABASE_URL set), or drop the development "
                "tables and start again."
            )
        if current is not None and current not in known:
            raise MigrationRefused(
                f"The database is at revision {current!r}, which these migrations do not know "
                "(a newer version of the code made it)."
            )
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
    return head_revision()
