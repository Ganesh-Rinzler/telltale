"""Project paths, resolved from this file's location, not the working directory."""

from pathlib import Path

# src/telltale/config.py -> parents[0] = src/telltale, parents[1] = src, parents[2] = repo root.
# Valid for the editable install that `uv sync` creates, where this file lives in the repo.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
SPLITS_DIR: Path = DATA_DIR / "splits"

SKAB_RAW_DIR: Path = RAW_DATA_DIR / "skab"
CMAPSS_RAW_DIR: Path = RAW_DATA_DIR / "cmapss"
