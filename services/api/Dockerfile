# Build from the repository root:  docker build -f services/api/Dockerfile .
# (docker compose does this.) The image holds code, configs and the frozen splits, but no data
# and no models: models/ is mounted read-only at /app/models, built on the host by
# scripts/build_models.py. The service checks everything against the manifest at startup.

FROM ghcr.io/astral-sh/uv:0.13.12 AS uv

# --- stage 1: install the locked, non-dev dependencies and the project ---
FROM python:3.12-slim-bookworm AS build
COPY --from=uv /uv /bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=0
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev

# --- stage 2: what runs ---
FROM python:3.12-slim-bookworm
# Same path as in stage 1: the virtualenv and the editable install point at /app.
WORKDIR /app
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin telltale
COPY --from=build /app/.venv ./.venv
COPY --from=build /app/src ./src
COPY services/api ./services/api
# The startup check hashes these against the manifest.
COPY configs ./configs
COPY data/splits ./data/splits
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/services/api \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba \
    TELLTALE_MODELS_DIR=/app/models
USER telltale
EXPOSE 8000
# One worker: each worker would load every model and explainer.
CMD ["uvicorn", "telltale_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
