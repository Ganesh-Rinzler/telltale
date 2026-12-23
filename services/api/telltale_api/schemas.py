"""Request and response schemas. Validation here is the whole of input checking for the models.

Numbers must be real JSON numbers (no strings, no booleans) and finite. Unknown fields are
rejected, so a misspelt column cannot be silently ignored.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, create_model, model_validator

from telltale.data.cmapss import FEATURE_COLUMNS
from telltale.serving.anomaly import SENSORS

Finite = Annotated[float, Field(strict=True, allow_inf_nan=False)]
_STRICT = ConfigDict(extra="forbid")

RulCycle = create_model(
    "RulCycle",
    __config__=_STRICT,
    __doc__="One operating cycle: cycle number, 3 settings and 21 sensors.",
    cycle=(Annotated[StrictInt, Field(ge=1)], ...),
    **{column: (Finite, ...) for column in FEATURE_COLUMNS},
)

AnomalyRow = create_model(
    "AnomalyRow",
    __config__=_STRICT,
    __doc__="One SKAB row: a timestamp and the 8 sensors.",
    datetime=(datetime, ...),
    **{sensor: (Finite, ...) for sensor in SENSORS},
)


class RulRequest(BaseModel):
    """One engine's history, cycles 1..n in order."""

    model_config = _STRICT
    cycles: Annotated[list[RulCycle], Field(min_length=1)]  # type: ignore[valid-type]

    @model_validator(mode="after")
    def _consecutive_from_one(self) -> RulRequest:
        for position, row in enumerate(self.cycles, start=1):
            if row.cycle != position:  # type: ignore[attr-defined]
                raise ValueError(
                    "cycles must be consecutive and start at 1 (cycle numbers 1, 2, 3, ...); "
                    f"row {position} has cycle {row.cycle}"  # type: ignore[attr-defined]
                )
        return self


class AnomalyRequest(BaseModel):
    """One SKAB recording, rows in time order."""

    model_config = _STRICT
    rows: Annotated[list[AnomalyRow], Field(min_length=1)]  # type: ignore[valid-type]

    @model_validator(mode="after")
    def _increasing_times(self) -> AnomalyRequest:
        times = [row.datetime for row in self.rows]  # type: ignore[attr-defined]
        if len({t.tzinfo is not None for t in times}) > 1:
            raise ValueError("datetimes must all have a time zone or all have none")
        for position in range(1, len(times)):
            if not times[position] > times[position - 1]:
                raise ValueError(
                    f"datetimes must be strictly increasing; row {position + 1} is not"
                )
        return self


class Interval(BaseModel):
    lower: float
    upper: float
    level: float


class RulResponse(BaseModel):
    id: uuid.UUID = Field(description="Id of the stored prediction: GET /predictions/{id}.")
    point: float = Field(description="Point prediction of remaining cycles; not clipped at 0.")
    interval: Interval
    lower_bound: float = Field(
        description="The same number as interval.lower, named for the quantity a lower-bound "
        "rule would act on. That rule has not been adopted."
    )
    method: str
    cycles_observed: int
    model_version: str
    notes: list[str]


class ScoredRow(BaseModel):
    datetime: datetime
    score: float
    alarm: bool


class AnomalyResponse(BaseModel):
    id: uuid.UUID = Field(description="Id of the stored run: GET /anomaly/runs/{id}.")
    n_rows: int
    rows_not_scored: int
    threshold: float
    n_alarms: int
    scores: list[ScoredRow]
    model_version: str


class Health(BaseModel):
    status: str
    sklearn_version: str
    git_commit: str
    models: dict[str, Any]


class ModelVersionRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    kind: str
    version: str
    artifact_sha256: dict[str, str]
    config_sha256: dict[str, dict[str, str]]
    sklearn_version: str
    git_commit: str


class PredictionRecord(BaseModel):
    id: uuid.UUID
    created_at: datetime
    model_version: ModelVersionRecord
    cycles_observed: int
    last_cycle: int
    input_sha256: str
    point: float
    interval: Interval
    method: str
    notes: list[str]


class EventRecord(BaseModel):
    position: int
    start_time: datetime
    end_time: datetime
    start_row: int
    end_row: int
    n_rows: int
    max_score: float


class AnomalyRunRecord(BaseModel):
    id: uuid.UUID
    created_at: datetime
    model_version: ModelVersionRecord
    input_sha256: str
    n_rows: int
    rows_not_scored: int
    n_scored: int
    n_alarm_rows: int
    n_events: int
    threshold: float
    first_time: datetime
    last_time: datetime
    events: list[EventRecord]
