"""The FastAPI app. At startup it verifies the model folder against its manifest and refuses to
start if anything differs; only then are the pickles loaded.

Endpoints are plain `def`, so FastAPI runs them in its thread pool: scoring is CPU-bound.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from telltale.anomaly.iforest_config import read_iforest_config
from telltale.rul.gbm_config import read_gbm_config
from telltale.rul.interval_config import read_intervals_config
from telltale.serving import anomaly as anomaly_serving
from telltale.serving import manifest as manifest_module
from telltale.serving import rul as rul_serving
from telltale_api.schemas import (
    AnomalyRequest,
    AnomalyResponse,
    Health,
    Interval,
    RulRequest,
    RulResponse,
    ScoredRow,
)
from telltale_api.settings import Settings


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


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manifest, rul, anomaly = load_services(settings)
        app.state.manifest, app.state.rul, app.state.anomaly = manifest, rul, anomaly
        yield

    app = FastAPI(title="Telltale", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        """422 with where and why, but not the rejected value: FastAPI's default echoes it, and
        a NaN or infinity cannot be written back as JSON (the answer would be a 500)."""
        detail = [
            {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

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
    def rul_predict(body: RulRequest, request: Request) -> RulResponse:
        if len(body.cycles) > settings.max_cycles:
            raise HTTPException(422, f"at most {settings.max_cycles} cycles per request")
        history = pd.DataFrame([row.model_dump() for row in body.cycles])
        try:
            result = request.app.state.rul.predict(history)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        version = request.app.state.manifest["families"][manifest_module.RUL]["version"]
        return RulResponse(
            point=result.point,
            interval=Interval(lower=result.lower, upper=result.upper, level=result.level),
            lower_bound=result.lower,
            method=result.method,
            cycles_observed=result.cycles_observed,
            model_version=version,
            notes=list(result.notes),
        )

    @app.post("/anomaly/score", response_model=AnomalyResponse)
    def anomaly_score(body: AnomalyRequest, request: Request) -> AnomalyResponse:
        service = request.app.state.anomaly
        needed = service.window_rows + 1
        if len(body.rows) < needed:
            raise HTTPException(
                422,
                f"a recording needs at least {needed} rows: the first {service.window_rows} rows "
                f"standardize it and are never scored, so {service.window_rows} rows would leave "
                "nothing to score",
            )
        if len(body.rows) > settings.max_rows:
            raise HTTPException(422, f"at most {settings.max_rows} rows per request")
        recording = pd.DataFrame([row.model_dump() for row in body.rows])
        recording = recording.set_index("datetime")
        try:
            result = service.score(recording)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        version = request.app.state.manifest["families"][manifest_module.ANOMALY]["version"]
        return AnomalyResponse(
            n_rows=len(body.rows),
            rows_not_scored=result.rows_not_scored,
            threshold=result.threshold,
            n_alarms=int(result.alarms.sum()),
            scores=[
                ScoredRow(datetime=t.to_pydatetime(), score=float(s), alarm=bool(a))
                for t, s, a in zip(result.times, result.scores, result.alarms, strict=True)
            ],
            model_version=version,
        )

    return app


app = create_app()
