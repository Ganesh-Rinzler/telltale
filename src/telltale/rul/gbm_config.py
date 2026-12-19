"""The chosen gradient-boosting settings, as a small committed JSON file.

Everything needed to refit deterministically (settings, every model argument, scikit-learn
version, the feature and fit rules) and the hashes of the frozen files it was chosen against.
No metrics. A later final-scoring run refits from this file and compares with a relative
tolerance of 1e-9. write never overwrites unless force=True.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RulGbmConfig:
    cap: int | None  # None means no cap
    k: int
    learning_rate: float
    max_leaf_nodes: int
    model_params: dict[str, Any]  # every other HistGradientBoostingRegressor argument
    sklearn_version: str  # a refit only reproduces the chosen model on this version
    feature_set: str
    kept_columns: list[str]
    drop_modal_share: float
    fit_rule: str
    grids_searched: dict[str, list[Any]]  # step 1 and step 2 grids, after any widening
    objective: str
    selected_on: str
    tie_break: str
    manifest_sha256: str  # of cmapss_fd001.json
    cuts_sha256: str  # of cmapss_fd001_cuts.json
    baselines_config_sha256: str  # of configs/rul_baselines.json the comparison used
    cut_protocol: dict[str, Any]


def write_gbm_config(config: RulGbmConfig, path: Path, force: bool = False) -> None:
    """Write the config as JSON with LF endings; raise FileExistsError if it exists."""
    text = json.dumps(asdict(config), indent=2) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w" if force else "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def read_gbm_config(path: Path) -> RulGbmConfig:
    """Read the config; raise ValueError if keys are missing or extra."""
    data: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {field.name for field in fields(RulGbmConfig)}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(f"Config keys must be {sorted(expected)}.")
    return RulGbmConfig(**data)


def gbm_config_differences(chosen: RulGbmConfig, saved: RulGbmConfig) -> list[str]:
    """Names of the fields whose values differ; empty when the settings are identical."""
    return [f.name for f in fields(chosen) if getattr(chosen, f.name) != getattr(saved, f.name)]
