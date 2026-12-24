"""The chosen interval method and everything needed to rebuild both, as a committed JSON file.

No metrics. The two conformal quantiles are fitted values that a later run must reproduce (to a
relative 1e-9), like the settings and hashes. write never overwrites unless force=True.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RulIntervalsConfig:
    chosen_method: str
    alpha: float
    split_q: float  # half-width of split conformal, in cycles
    cqr_q: float  # CQR correction, in cycles; may be negative
    quantiles: list[float]
    quantile_model_params: dict[str, Any]  # arguments shared by the two quantile models
    cap: int | None
    k: int
    learning_rate: float
    max_leaf_nodes: int
    sklearn_version: str
    kept_columns: list[str]
    clip_rule: str
    crossing_rule: str
    coverage_threshold: float
    late_share_flag: float
    choice_rule: str
    selected_on: str
    manifest_sha256: str  # of cmapss_fd001.json
    cuts_sha256: str  # of cmapss_fd001_cuts.json
    calibration_cuts_sha256: str  # of cmapss_fd001_calibration_cuts.json
    baselines_config_sha256: str  # of configs/rul_baselines.json
    gbm_config_sha256: str  # of configs/rul_gbm.json


def write_intervals_config(config: RulIntervalsConfig, path: Path, force: bool = False) -> None:
    """Write the config as JSON with LF endings; raise FileExistsError if it exists."""
    text = json.dumps(asdict(config), indent=2) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w" if force else "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def read_intervals_config(path: Path) -> RulIntervalsConfig:
    """Read the config; raise ValueError if keys are missing or extra."""
    data: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {field.name for field in fields(RulIntervalsConfig)}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(f"Config keys must be {sorted(expected)}.")
    return RulIntervalsConfig(**data)


def intervals_config_differences(
    chosen: RulIntervalsConfig, saved: RulIntervalsConfig
) -> list[str]:
    """Names of differing fields; decimal numbers are compared to a relative 1e-9."""
    differing = []
    for field in fields(chosen):
        a, b = getattr(chosen, field.name), getattr(saved, field.name)
        if isinstance(a, float) and isinstance(b, int | float):
            same = math.isclose(a, b, rel_tol=1e-9)
        else:
            same = a == b
        if not same:
            differing.append(field.name)
    return differing
