"""Baseline: the four Stage 3 tables, exactly as create_all made them.

Revision ID: 0001
Revises:
Create Date: 2026-12-27

Written by hand from telltale_api/tables.py with plain SQLAlchemy types (not the app's own
UtcDateTime), because a migration must not change when application code does. No server defaults:
every default (ids, created_at) is set by the application. tests/test_migrations.py compares the
schema this creates with the one `Base.metadata.create_all` creates.

A database made by the Stage 3 code (create_all, no alembic_version table) already has these
tables: run `alembic stamp 0001` once instead of upgrading.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "model_versions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("version", sa.String(32), nullable=False),
        sa.Column("artifact_sha256", sa.JSON(), nullable=False),
        sa.Column("config_sha256", sa.JSON(), nullable=False),
        sa.Column("sklearn_version", sa.String(32), nullable=False),
        sa.Column("git_commit", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("kind", "version"),
    )
    op.create_table(
        "rul_predictions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "model_version_id", sa.Integer(), sa.ForeignKey("model_versions.id"), nullable=False
        ),
        sa.Column("cycles_observed", sa.Integer(), nullable=False),
        sa.Column("last_cycle", sa.Integer(), nullable=False),
        sa.Column("input_sha256", sa.String(64), nullable=False),
        sa.Column("point", sa.Double(), nullable=False),
        sa.Column("interval_lower", sa.Double(), nullable=False),
        sa.Column("interval_upper", sa.Double(), nullable=False),
        sa.Column("level", sa.Double(), nullable=False),
        sa.Column("method", sa.String(16), nullable=False),
        sa.Column("notes", sa.JSON(), nullable=False),
    )
    op.create_table(
        "anomaly_runs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "model_version_id", sa.Integer(), sa.ForeignKey("model_versions.id"), nullable=False
        ),
        sa.Column("input_sha256", sa.String(64), nullable=False),
        sa.Column("n_rows", sa.Integer(), nullable=False),
        sa.Column("rows_not_scored", sa.Integer(), nullable=False),
        sa.Column("n_scored", sa.Integer(), nullable=False),
        sa.Column("n_alarm_rows", sa.Integer(), nullable=False),
        sa.Column("n_events", sa.Integer(), nullable=False),
        sa.Column("threshold", sa.Double(), nullable=False),
        sa.Column("first_time", sa.DateTime(), nullable=False),
        sa.Column("last_time", sa.DateTime(), nullable=False),
    )
    op.create_table(
        "anomaly_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("anomaly_runs.id"), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("start_time", sa.DateTime(), nullable=False),
        sa.Column("end_time", sa.DateTime(), nullable=False),
        sa.Column("start_row", sa.Integer(), nullable=False),
        sa.Column("end_row", sa.Integer(), nullable=False),
        sa.Column("n_rows", sa.Integer(), nullable=False),
        sa.Column("max_score", sa.Double(), nullable=False),
    )
    op.create_index("ix_anomaly_events_run_id", "anomaly_events", ["run_id"])


def downgrade() -> None:
    op.drop_index("ix_anomaly_events_run_id", table_name="anomaly_events")
    op.drop_table("anomaly_events")
    op.drop_table("anomaly_runs")
    op.drop_table("rul_predictions")
    op.drop_table("model_versions")
