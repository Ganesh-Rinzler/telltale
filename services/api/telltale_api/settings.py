"""Where the service finds its files, and the limits on request size. One place for both."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from telltale.config import CONFIGS_DIR, MODELS_DIR, SPLITS_DIR

ENV_VAR = "TELLTALE_DATABASE_URL"
MAX_CYCLES = 1000  # longest accepted RUL history; the longest FD001 training engine is shorter
MAX_EXPLAIN_ROWS = 20  # most rows one anomaly explain request may ask about
MAX_ROWS = 50_000  # longest accepted SKAB recording; the real files have about a thousand rows


@dataclass(frozen=True)
class Settings:
    models_dir: Path = MODELS_DIR
    configs_dir: Path = CONFIGS_DIR
    splits_dir: Path = SPLITS_DIR
    max_cycles: int = MAX_CYCLES
    max_rows: int = MAX_ROWS
    # Read from the environment when the Settings is made; None means "not set" and the app
    # refuses to start.
    database_url: str | None = field(default_factory=lambda: os.environ.get(ENV_VAR) or None)
