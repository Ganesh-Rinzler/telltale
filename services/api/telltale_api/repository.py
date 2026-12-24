"""Reads and writes of the four tables. The endpoints call these and write no SQL themselves.

The write functions add rows and flush; the caller commits, so one request is one transaction.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from telltale.serving.anomaly import AnomalyResult
from telltale.serving.events import AlarmSegment
from telltale.serving.rul import RulResult
from telltale_api.tables import AnomalyEvent, AnomalyRun, ModelVersion, RulPrediction


def recording_time(stamp: pd.Timestamp) -> datetime:
    """A time of a recording as stored: naive; a zone-aware one is converted to UTC first."""
    value = stamp.to_pydatetime()
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value


def ensure_model_version(
    session: Session, kind: str, family: Mapping[str, Any], sklearn_version: str, git_commit: str
) -> ModelVersion:
    """The row of this version, inserted if it is not there yet. family is a manifest entry."""
    query = select(ModelVersion).where(
        ModelVersion.kind == kind, ModelVersion.version == family["version"]
    )
    found = session.scalars(query).first()
    if found:
        return found
    row = ModelVersion(
        kind=kind,
        version=family["version"],
        artifact_sha256=dict(family["artifacts"]),
        config_sha256={"configs": dict(family["configs"]), "splits": dict(family["splits"])},
        sklearn_version=sklearn_version,
        git_commit=git_commit,
    )
    try:
        with session.begin_nested():  # another process may insert the same version first
            session.add(row)
    except IntegrityError:
        return session.scalars(query).one()
    return row


def save_rul_prediction(
    session: Session, model_version_id: int, input_sha256: str, last_cycle: int, result: RulResult
) -> RulPrediction:
    row = RulPrediction(
        model_version_id=model_version_id,
        cycles_observed=result.cycles_observed,
        last_cycle=last_cycle,
        input_sha256=input_sha256,
        point=result.point,
        interval_lower=result.lower,
        interval_upper=result.upper,
        level=result.level,
        method=result.method,
        notes=list(result.notes),
    )
    session.add(row)
    session.flush()
    return row


def save_anomaly_run(
    session: Session,
    model_version_id: int,
    input_sha256: str,
    n_rows: int,
    result: AnomalyResult,
    segments: list[AlarmSegment],
) -> AnomalyRun:
    """Run summary and one event per alarm segment. Row indices count from the first request row."""
    offset = result.rows_not_scored
    run = AnomalyRun(
        model_version_id=model_version_id,
        input_sha256=input_sha256,
        n_rows=n_rows,
        rows_not_scored=result.rows_not_scored,
        n_scored=len(result.scores),
        n_alarm_rows=int(result.alarms.sum()),
        n_events=len(segments),
        threshold=result.threshold,
        first_time=recording_time(result.times[0]),
        last_time=recording_time(result.times[-1]),
        events=[
            AnomalyEvent(
                position=position,
                start_time=recording_time(result.times[s.start]),
                end_time=recording_time(result.times[s.end]),
                start_row=offset + s.start,
                end_row=offset + s.end,
                n_rows=s.n_rows,
                max_score=s.max_score,
            )
            for position, s in enumerate(segments)
        ],
    )
    session.add(run)
    session.flush()
    return run


def get_prediction(session: Session, prediction_id: uuid.UUID) -> RulPrediction | None:
    return session.get(RulPrediction, prediction_id)


def get_run(session: Session, run_id: uuid.UUID) -> AnomalyRun | None:
    return session.get(AnomalyRun, run_id)
