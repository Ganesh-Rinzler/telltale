"""Project paths, resolved from this file's location, not the working directory.

The raw-data folder can be moved with the TELLTALE_RAW_DATA_DIR environment variable, e.g. to
an empty folder to run the tests as CI does, without downloaded data. Frozen splits never move.
"""

import os
from pathlib import Path

# src/telltale/config.py -> parents[0] = src/telltale, parents[1] = src, parents[2] = repo root.
# Valid for the editable install that `uv sync` creates, where this file lives in the repo.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = Path(os.environ.get("TELLTALE_RAW_DATA_DIR") or DATA_DIR / "raw")
SPLITS_DIR: Path = DATA_DIR / "splits"
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"

# Local MLflow store: SQLite database and artifacts, gitignored.
MLRUNS_DIR: Path = PROJECT_ROOT / "mlruns"

SKAB_RAW_DIR: Path = RAW_DATA_DIR / "skab"
CMAPSS_RAW_DIR: Path = RAW_DATA_DIR / "cmapss"
