"""Project paths, resolved from this file's location, not the working directory.

The raw-data folder can be moved with the TELLTALE_RAW_DATA_DIR environment variable, e.g. to
an empty folder to run the tests as CI does, without downloaded data. The model folder can be moved
with TELLTALE_MODELS_DIR. Frozen splits never move.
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

# Fitted model files for the API (gitignored), built by scripts/build_models.py.
MODELS_DIR: Path = Path(os.environ.get("TELLTALE_MODELS_DIR") or PROJECT_ROOT / "models")

# Local MLflow store: SQLite database and artifacts, gitignored.
MLRUNS_DIR: Path = PROJECT_ROOT / "mlruns"

# LLM response caches: eval/ is committed (the evaluation replays from it); runtime/ is gitignored.
LLM_CACHE_EVAL_DIR: Path = PROJECT_ROOT / "llm_cache" / "eval"
LLM_CACHE_RUNTIME_DIR: Path = PROJECT_ROOT / "llm_cache" / "runtime"
# Round 2 (TAT-89) writes its own cache; round 1's cache stays committed as a record and is
# reproduced from the tag stage4-narratives-r1.
NARRATIVE_CACHE_FILE = "narratives_round2.jsonl"
NARRATIVE_CACHE_FILE_ROUND1 = "narratives.jsonl"
NARRATIVE_CONFIG_FILE = "narrative_round2.json"

SKAB_RAW_DIR: Path = RAW_DATA_DIR / "skab"
CMAPSS_RAW_DIR: Path = RAW_DATA_DIR / "cmapss"
