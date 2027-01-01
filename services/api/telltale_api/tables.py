"""The database schema (SQLAlchemy 2). Tables change only through an Alembic migration
(services/api/migrations): edit a table here and add a revision in the same commit;
tests/test_migrations.py fails when the two disagree.

What is stored: which model version answered, a summary of each RUL request (count, last cycle and
a hash, not the history), its outputs, and for each SKAB recording a run summary and its alarm
segments (not the per-row scores). Times of the service itself (created_at) are UTC and
timezone-aware. Times that come from a recording are the recording's own clock and are stored
without a zone (a recording sent with a zone is converted to UTC first).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, TypeDecorator, UniqueConstraint
from sqlalchemy import Uuid as UuidType
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class UtcDateTime(TypeDecorator):
    """Timezone-aware UTC in and out, also on SQLite, which drops the zone."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("created_at must be timezone-aware")
        return value.astimezone(UTC)

    def process_result_value(self, value, dialect):
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value


def now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class ModelVersion(Base):
    """One row per model version ever served, inserted at startup if absent."""

    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("kind", "version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(16))  # "rul" or "anomaly"
    version: Mapped[str] = mapped_column(String(32))
    artifact_sha256: Mapped[dict] = mapped_column(JSON)
    config_sha256: Mapped[dict] = mapped_column(JSON)  # config files and frozen split files
    sklearn_version: Mapped[str] = mapped_column(String(32))
    git_commit: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=now)


class RulPrediction(Base):
    __tablename__ = "rul_predictions"

    id: Mapped[uuid.UUID] = mapped_column(UuidType, primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=now)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    cycles_observed: Mapped[int] = mapped_column(Integer)
    last_cycle: Mapped[int] = mapped_column(Integer)
    input_sha256: Mapped[str] = mapped_column(String(64))
    point: Mapped[float]
    interval_lower: Mapped[float]
    interval_upper: Mapped[float]
    level: Mapped[float]
    method: Mapped[str] = mapped_column(String(16))
    notes: Mapped[list] = mapped_column(JSON)

    model_version: Mapped[ModelVersion] = relationship()


class AnomalyRun(Base):
    __tablename__ = "anomaly_runs"

    id: Mapped[uuid.UUID] = mapped_column(UuidType, primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=now)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    input_sha256: Mapped[str] = mapped_column(String(64))
    n_rows: Mapped[int] = mapped_column(Integer)
    rows_not_scored: Mapped[int] = mapped_column(Integer)
    n_scored: Mapped[int] = mapped_column(Integer)
    n_alarm_rows: Mapped[int] = mapped_column(Integer)
    n_events: Mapped[int] = mapped_column(Integer)
    threshold: Mapped[float]
    first_time: Mapped[datetime] = mapped_column(DateTime)  # of the first scored row
    last_time: Mapped[datetime] = mapped_column(DateTime)

    model_version: Mapped[ModelVersion] = relationship()
    events: Mapped[list[AnomalyEvent]] = relationship(
        back_populates="run", order_by="AnomalyEvent.position", cascade="all, delete-orphan"
    )


class AnomalyEvent(Base):
    """One alarm segment of a run."""

    __tablename__ = "anomaly_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("anomaly_runs.id"), index=True)
    position: Mapped[int] = mapped_column(Integer)  # 0-based order within the run
    start_time: Mapped[datetime] = mapped_column(DateTime)
    end_time: Mapped[datetime] = mapped_column(DateTime)
    start_row: Mapped[int] = mapped_column(Integer)  # 0-based row index in the request
    end_row: Mapped[int] = mapped_column(Integer)  # inclusive
    n_rows: Mapped[int] = mapped_column(Integer)
    max_score: Mapped[float]

    run: Mapped[AnomalyRun] = relationship(back_populates="events")
