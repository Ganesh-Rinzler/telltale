"""The chosen Isolation Forest settings, as a small committed JSON file.

TAT-37 reads it, refits the forest from the training files with these settings and runs it once
on test, choosing nothing again. It holds settings and the fit rule only, no metrics.
write_iforest_config never overwrites unless force=True.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class IForestConfig:
    k: int  # window length of the features
    n_estimators: int
    max_samples: int
    random_state: int  # of the forest
    sampling_seed: int  # of the equal-weight row sampling
    rows_per_file: int  # m: normal scored rows drawn from every training file
    contamination: str
    max_features: float
    bootstrap: bool
    threshold: float  # chosen on validation for this exact fit
    sklearn_version: str  # the threshold only holds for a refit that reproduces the scores
    std_floor: dict[str, float]  # raw-unit floors from the training files (protocol C)
    floor_fraction: float
    window_rows: int  # protocol window from the manifest
    feature_set: str
    fit_rule: str
    objective: str
    selected_on: str
    manifest_sha256: str  # of skab.json when the choice was made


def write_iforest_config(config: IForestConfig, path: Path, force: bool = False) -> None:
    """Write the config as JSON with LF endings; raise FileExistsError if it exists."""
    text = json.dumps(asdict(config), indent=2) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w" if force else "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def read_iforest_config(path: Path) -> IForestConfig:
    """Read the config; raise ValueError if keys are missing or extra."""
    data: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {field.name for field in fields(IForestConfig)}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(f"Config keys must be {sorted(expected)}.")
    return IForestConfig(**data)


def iforest_config_differences(chosen: IForestConfig, saved: IForestConfig) -> list[str]:
    """Names of the fields whose values differ; empty when the settings are identical."""
    return [f.name for f in fields(chosen) if getattr(chosen, f.name) != getattr(saved, f.name)]
