"""The FastAPI app. At startup it verifies the model folder against its manifest and refuses to
start if anything differs; only then are the pickles loaded. It also refuses to start without a
database URL, so a prediction can never be served without being recorded.

Endpoints are plain `def`, so FastAPI runs them in its thread pool: scoring is CPU-bound and
the database driver is blocking. Each request is one transaction; if the write fails the
endpoint returns 503 and no result.
"""

from __future__ import annotations

import hashlib
import logging
import math
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from telltale.anomaly.iforest_config import read_iforest_config
from telltale.explain.deviation import read_ranges
from telltale.narrative.evidence import TOP_N
from telltale.rul.gbm_config import read_gbm_config
from telltale.rul.interval_config import read_intervals_config
from telltale.serving import anomaly as anomaly_serving
from telltale.serving import manifest as manifest_module
from telltale.serving import narrate
from telltale.serving import rul as rul_serving
from telltale.serving.errors import InputError
from telltale.serving.events import alarm_segments
from telltale.serving.explain import (
    ANOMALY_METHOD,
    ANOMALY_UNITS,
    DEVIATION_CONVENTION,
    RUL_METHOD,
    RUL_UNITS,
    AnomalyExplainService,
    RulExplainService,
    check_row_indexes,
)
from telltale_api import repository
from telltale_api.db import DatabaseUrlError, check_database_url, init_db, make_engine
from telltale_api.migrate import MigrationRefused
from telltale_api.schemas import (
    AnomalyExplainRequest,
    AnomalyExplainResponse,
    AnomalyFeatureContribution,
    AnomalyNarrativeRequest,
    AnomalyNarrativeResponse,
    AnomalyRequest,
    AnomalyResponse,
    AnomalyRowExplanationOut,
    AnomalyRowNarrative,
    AnomalyRunRecord,
    AnomalySensorContribution,
    DeviationView,
    Health,
    Interval,
    OutsideSensor,
    PredictionRecord,
    RulExplainRequest,
    RulExplainResponse,
    RulFeatureContribution,
    RulNarrativeRequest,
    RulNarrativeResponse,
    RulRequest,
    RulResponse,
    ScoredRow,
    SensorContribution,
)
from telltale_api.settings import ENV_VAR, Settings

log = logging.getLogger("telltale_api")
RECOMPUTE_TOLERANCE = 1e-9  # a recomputed value must equal the stored one this closely
HASH_PREFIX = 12  # hex characters of a hash shown in an error


class ExplainMismatch(RuntimeError):
    """An explanation recomputed from a matching version and history disagrees with the record."""


class StartupError(RuntimeError):
    """The model folder is not the one that was built and checked; the service will not start."""


def load_services(
    settings: Settings,
) -> tuple[dict, rul_serving.RulService, anomaly_serving.AnomalyService]:
    """Verify every hash, then load. Raises StartupError listing every problem."""
    problems = manifest_module.verify_manifest(
        settings.models_dir, settings.configs_dir, settings.splits_dir
    )
    if problems:
        listed = "\n".join(f"  - {p}" for p in problems)
        raise StartupError(
            f"Refusing to start: the model folder does not match its manifest.\n{listed}"
        )
    manifest = manifest_module.read_manifest(settings.models_dir)
    rul = rul_serving.RulService(
        rul_serving.load_bundle(settings.models_dir),
        read_gbm_config(settings.configs_dir / "rul_gbm.json"),
        read_intervals_config(settings.configs_dir / "rul_intervals.json"),
    )
    anomaly = anomaly_serving.AnomalyService(
        anomaly_serving.load_forest(settings.models_dir),
        read_iforest_config(settings.configs_dir / "iforest.json"),
    )
    return manifest, rul, anomaly


def input_sha256(body) -> str:
    """Hash of the validated request, so a request is identifiable without keeping its data."""
    return hashlib.sha256(body.model_dump_json().encode("utf-8")).hexdigest()


def check_record_matches(record_version: str, served: str, stored_sha: str, sent_sha: str) -> None:
    """409 if the record was made by another model version, or the history sent is not the
    recorded one. Version first: if it differs, no history can make the explanation right."""
    if record_version != served:
        raise HTTPException(
            409,
            f"this record was made by model version {record_version}; this service serves "
            f"{served}, so it cannot be explained here",
        )
    if sent_sha != stored_sha:
        raise HTTPException(
            409,
            "the input sent is not the one recorded (recorded hash "
            f"{stored_sha[:HASH_PREFIX]}..., sent hash {sent_sha[:HASH_PREFIX]}...)",
        )


def get_session(request: Request) -> Iterator[Session]:
    with request.app.state.session_factory() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]


def record_or_503(session: Session, write):
    """Run the write and commit; on a database error roll back and answer 503, no result."""
    try:
        row = write()
        session.commit()
    except SQLAlchemyError as error:
        session.rollback()
        raise HTTPException(
            503, "the result could not be recorded, so it is not returned; try again"
        ) from error
    return row


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manifest, rul, anomaly = load_services(settings)
        if not settings.database_url:
            raise StartupError(
                f"Refusing to start: {ENV_VAR} is not set. Every prediction is recorded, so the "
                "service needs a database (a SQLite URL works for development)."
            )
        try:
            check_database_url(settings.database_url)
        except DatabaseUrlError as error:
            raise StartupError(f"Refusing to start: {ENV_VAR}: {error}") from None
        engine = make_engine(settings.database_url)
        try:
            factory = init_db(engine)
        except MigrationRefused as error:
            engine.dispose()
            raise StartupError(f"Refusing to start: {error}") from error
        with factory() as session:
            ids = {
                kind: repository.ensure_model_version(
                    session,
                    kind,
                    manifest["families"][kind],
                    manifest["sklearn_version"],
                    manifest["git_commit"],
                ).id
                for kind in (manifest_module.RUL, manifest_module.ANOMALY)
            }
            session.commit()
        app.state.manifest, app.state.rul, app.state.anomaly = manifest, rul, anomaly
        app.state.rul_explain = RulExplainService(rul)
        app.state.anomaly_explain = AnomalyExplainService(
            anomaly, read_ranges(settings.models_dir / anomaly_serving.RANGES_FILE)
        )
        app.state.session_factory, app.state.version_ids = factory, ids
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(title="Telltale", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        """422 with where and why, but not the rejected value: FastAPI's default echoes it, and
        a NaN or infinity cannot be written back as JSON (the answer would be a 500)."""
        detail = [
            {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.exception_handler(Exception)
    def internal_error(request: Request, error: Exception) -> JSONResponse:
        """Anything that is not an input problem: log it here, tell the caller nothing about it."""
        log.error("unhandled error on %s %s", request.method, request.url.path, exc_info=error)
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        manifest = request.app.state.manifest
        return Health(
            status="ok",
            sklearn_version=manifest["sklearn_version"],
            git_commit=manifest["git_commit"],
            models=manifest["families"],
        )

    @app.post("/rul/predict", response_model=RulResponse)
    def rul_predict(body: RulRequest, request: Request, session: SessionDep) -> RulResponse:
        if len(body.cycles) > settings.max_cycles:
            raise HTTPException(422, f"at most {settings.max_cycles} cycles per request")
        history = pd.DataFrame([row.model_dump() for row in body.cycles])
        try:
            result = request.app.state.rul.predict(history)
        except InputError as error:
            raise HTTPException(422, str(error)) from error
        state = request.app.state
        row = record_or_503(
            session,
            lambda: repository.save_rul_prediction(
                session,
                state.version_ids[manifest_module.RUL],
                input_sha256(body),
                int(history["cycle"].iloc[-1]),
                result,
            ),
        )
        return RulResponse(
            id=row.id,
            point=result.point,
            interval=Interval(lower=result.lower, upper=result.upper, level=result.level),
            lower_bound=result.lower,
            method=result.method,
            cycles_observed=result.cycles_observed,
            model_version=state.manifest["families"][manifest_module.RUL]["version"],
            notes=list(result.notes),
        )

    @app.post("/anomaly/score", response_model=AnomalyResponse)
    def anomaly_score(
        body: AnomalyRequest, request: Request, session: SessionDep
    ) -> AnomalyResponse:
        state = request.app.state
        needed = state.anomaly.window_rows + 1
        if len(body.rows) < needed:
            raise HTTPException(
                422,
                f"a recording needs at least {needed} rows: the first {state.anomaly.window_rows} "
                f"rows standardize it and are never scored, so {state.anomaly.window_rows} rows "
                "would leave nothing to score",
            )
        if len(body.rows) > settings.max_rows:
            raise HTTPException(422, f"at most {settings.max_rows} rows per request")
        recording = pd.DataFrame([row.model_dump() for row in body.rows]).set_index("datetime")
        try:
            result = state.anomaly.score(recording)
        except InputError as error:
            raise HTTPException(422, str(error)) from error
        segments = alarm_segments(result.alarms, result.scores)
        run = record_or_503(
            session,
            lambda: repository.save_anomaly_run(
                session,
                state.version_ids[manifest_module.ANOMALY],
                input_sha256(body),
                len(body.rows),
                result,
                segments,
            ),
        )
        return AnomalyResponse(
            id=run.id,
            n_rows=len(body.rows),
            rows_not_scored=result.rows_not_scored,
            threshold=result.threshold,
            n_alarms=int(result.alarms.sum()),
            scores=[
                ScoredRow(datetime=t.to_pydatetime(), score=float(s), alarm=bool(a))
                for t, s, a in zip(result.times, result.scores, result.alarms, strict=True)
            ],
            model_version=state.manifest["families"][manifest_module.ANOMALY]["version"],
        )

    @app.get("/predictions/{prediction_id}", response_model=PredictionRecord)
    def get_prediction(prediction_id: uuid.UUID, session: SessionDep):
        row = repository.get_prediction(session, prediction_id)
        if row is None:
            raise HTTPException(404, "no such prediction")
        return PredictionRecord(
            id=row.id,
            created_at=row.created_at,
            model_version=row.model_version,
            cycles_observed=row.cycles_observed,
            last_cycle=row.last_cycle,
            input_sha256=row.input_sha256,
            point=row.point,
            interval=Interval(lower=row.interval_lower, upper=row.interval_upper, level=row.level),
            method=row.method,
            notes=row.notes,
        )

    @app.get("/anomaly/runs/{run_id}", response_model=AnomalyRunRecord)
    def get_anomaly_run(run_id: uuid.UUID, session: SessionDep):
        run = repository.get_run(session, run_id)
        if run is None:
            raise HTTPException(404, "no such run")
        return AnomalyRunRecord.model_validate(run, from_attributes=True)

    def checked_rul(
        prediction_id: uuid.UUID,
        cycles: list,
        top_n: int,
        request: Request,
        session: Session,
    ):
        """The checks and the recomputation shared by the explain and narrative endpoints, in
        one order: 422 (size, history), 404, 409 (version, hash, recomputed point)."""
        if len(cycles) > settings.max_cycles:
            raise HTTPException(422, f"at most {settings.max_cycles} cycles per request")
        row = repository.get_prediction(session, prediction_id)
        if row is None:
            raise HTTPException(404, "no such prediction")
        state = request.app.state
        version = state.manifest["families"][manifest_module.RUL]["version"]
        check_record_matches(
            row.model_version.version,
            version,
            row.input_sha256,
            input_sha256(RulRequest(cycles=cycles)),
        )
        history = pd.DataFrame([c.model_dump() for c in cycles])
        try:
            result = state.rul_explain.explain(history, top_n)
        except InputError as error:
            raise HTTPException(422, str(error)) from error
        if not math.isclose(result.point, row.point, rel_tol=RECOMPUTE_TOLERANCE, abs_tol=1e-9):
            raise ExplainMismatch(
                f"prediction {prediction_id}: recomputed point {result.point!r}, "
                f"stored {row.point!r}"
            )
        return row, version, history, result

    @app.post("/predictions/{prediction_id}/explain", response_model=RulExplainResponse)
    def explain_prediction(
        prediction_id: uuid.UUID, body: RulExplainRequest, request: Request, session: SessionDep
    ) -> RulExplainResponse:
        """Explain a stored prediction. The history is sent again (none is stored) and must
        hash to the recorded value; nothing is written."""
        row, version, _, result = checked_rul(
            prediction_id, body.cycles, body.top_n, request, session
        )
        return RulExplainResponse(
            prediction_id=row.id,
            model_version=version,
            method=RUL_METHOD,
            units=RUL_UNITS,
            point=result.point,
            base_value=result.base_value,
            features=[RulFeatureContribution(**vars(f)) for f in result.features],
            other_contribution=result.other_contribution,
            n_other=result.n_other,
            sensors=[SensorContribution(sensor=n, contribution=v) for n, v in result.sensors],
            interval=Interval(lower=row.interval_lower, upper=row.interval_upper, level=row.level),
            notes=list(result.notes),
        )

    def checked_run(
        run_id: uuid.UUID,
        rows: list,
        row_indexes: list[int],
        top_n: int,
        request: Request,
        session: Session,
    ):
        """The checks and the recomputation shared by the explain and narrative endpoints, in
        one order: 422 (size, indexes), 404, 409 (version, hash, recomputed alarms)."""
        state = request.app.state
        window = state.anomaly.window_rows
        if len(rows) <= window:
            raise HTTPException(422, f"a recording needs at least {window + 1} rows")
        if len(rows) > settings.max_rows:
            raise HTTPException(422, f"at most {settings.max_rows} rows per request")
        try:
            check_row_indexes(row_indexes, len(rows), window)
        except InputError as error:
            raise HTTPException(422, str(error)) from error
        run = repository.get_run(session, run_id)
        if run is None:
            raise HTTPException(404, "no such run")
        version = state.manifest["families"][manifest_module.ANOMALY]["version"]
        check_record_matches(
            run.model_version.version,
            version,
            run.input_sha256,
            input_sha256(AnomalyRequest(rows=rows)),
        )
        recording = pd.DataFrame([r.model_dump() for r in rows]).set_index("datetime")
        try:
            result = state.anomaly_explain.explain(recording, row_indexes, top_n)
        except InputError as error:
            raise HTTPException(422, str(error)) from error
        if result.n_alarm_rows != run.n_alarm_rows or not math.isclose(
            result.threshold, run.threshold, rel_tol=RECOMPUTE_TOLERANCE
        ):
            raise ExplainMismatch(
                f"run {run_id}: recomputed {result.n_alarm_rows} alarm rows at threshold "
                f"{result.threshold!r}, stored {run.n_alarm_rows} at {run.threshold!r}"
            )
        return run, version, result

    @app.post("/anomaly/runs/{run_id}/explain", response_model=AnomalyExplainResponse)
    def explain_anomaly_run(
        run_id: uuid.UUID, body: AnomalyExplainRequest, request: Request, session: SessionDep
    ) -> AnomalyExplainResponse:
        """Explain chosen scored rows of a stored run. The recording is sent again (none is
        stored) and must hash to the recorded value; nothing is written."""
        run, version, result = checked_run(
            run_id, body.rows, body.row_indexes, body.top_n, request, session
        )
        return AnomalyExplainResponse(
            run_id=run.id,
            model_version=version,
            threshold=result.threshold,
            base_score=result.base_score,
            method=ANOMALY_METHOD,
            units=ANOMALY_UNITS,
            rows=[
                AnomalyRowExplanationOut(
                    row_index=r.row_index,
                    datetime=r.time.to_pydatetime(),
                    score=r.score,
                    alarm=r.alarm,
                    rescale_flag=r.rescale_flag,
                    features=[AnomalyFeatureContribution(**vars(f)) for f in r.features],
                    other_contribution=r.other_contribution,
                    n_other=r.n_other,
                    sensors=[AnomalySensorContribution(**vars(x)) for x in r.sensors],
                    deviation=DeviationView(
                        outside=[OutsideSensor(sensor=n, deviation=v) for n, v in r.outside],
                        n_inside=r.n_inside,
                    ),
                )
                for r in result.rows
            ],
            deviation_convention=DEVIATION_CONVENTION,
            notes=list(result.notes),
        )

    @app.post("/predictions/{prediction_id}/narrative", response_model=RulNarrativeResponse)
    def narrate_prediction(
        prediction_id: uuid.UUID, body: RulNarrativeRequest, request: Request, session: SessionDep
    ) -> RulNarrativeResponse:
        """A template narrative of a stored prediction, from the same evidence as its explanation.
        Same checks and error order as explain; nothing is written and no model is called."""
        row, version, history, explanation = checked_rul(
            prediction_id, body.cycles, TOP_N, request, session
        )
        try:
            narrative = narrate.rul_narrative(request.app.state.rul.predict(history), explanation)
        except ValueError as error:
            raise HTTPException(422, f"no narrative can be built: {error}") from error
        return RulNarrativeResponse(
            prediction_id=row.id,
            model_version=version,
            narrative=narrative.text,
            evidence=narrative.evidence,
            source=narrate.SOURCE,
            evaluation_reports=list(narrate.EVALUATION_REPORTS),
            note=narrate.EVALUATION_NOTE,
        )

    @app.post("/anomaly/runs/{run_id}/narrative", response_model=AnomalyNarrativeResponse)
    def narrate_anomaly_run(
        run_id: uuid.UUID, body: AnomalyNarrativeRequest, request: Request, session: SessionDep
    ) -> AnomalyNarrativeResponse:
        """Template narratives of chosen scored rows of a stored run. Same checks and error
        order as explain; nothing is written and no model is called."""
        run, version, explanation = checked_run(
            run_id, body.rows, body.row_indexes, TOP_N, request, session
        )
        try:
            narratives = narrate.anomaly_narratives(explanation)
        except ValueError as error:
            raise HTTPException(422, f"no narrative can be built: {error}") from error
        return AnomalyNarrativeResponse(
            run_id=run.id,
            model_version=version,
            rows=[
                AnomalyRowNarrative(row_index=i, narrative=n.text, evidence=n.evidence)
                for i, n in narratives
            ],
            source=narrate.SOURCE,
            evaluation_reports=list(narrate.EVALUATION_REPORTS),
            note=narrate.EVALUATION_NOTE,
        )

    return app


app = create_app()
