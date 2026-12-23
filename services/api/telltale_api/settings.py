"""Where the service finds its files, and the limits on request size. One place for both."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from telltale.config import CONFIGS_DIR, MODELS_DIR, SPLITS_DIR

MAX_CYCLES = 1000  # longest accepted RUL history; the longest FD001 training engine is shorter
MAX_ROWS = 50_000  # longest accepted SKAB recording; the real files have about a thousand rows


@dataclass(frozen=True)
class Settings:
    models_dir: Path = MODELS_DIR
    configs_dir: Path = CONFIGS_DIR
    splits_dir: Path = SPLITS_DIR
    max_cycles: int = MAX_CYCLES
    max_rows: int = MAX_ROWS
