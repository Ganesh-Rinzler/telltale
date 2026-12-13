"""The chosen z-score settings (rolling and fixed variants), as small committed JSON files.

TAT-37 reads these files and runs each detector once on test, without choosing anything again.
They hold settings only, no metrics. write_zscore_config never overwrites unless force=True.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ZscoreConfig:
    window: int
    threshold: float
    zscore_floor: float  # in standardized units
    floor_fraction: float  # raw-unit std floor = fraction x median first-window std (training)
    window_rows: int  # protocol window from the manifest
    objective: str
    selected_on: str
    manifest_sha256: str  # of skab.json when the choice was made


@dataclass(frozen=True)
class FixedZscoreConfig:
    """Fitted statistics and chosen threshold of the fixed z-score (decided 2026-12-13)."""

    mean: dict[str, float]  # fitted per-sensor mean, standardized units
    std: dict[str, float]  # fitted per-sensor std before the floor
    zscore_floor: float  # in standardized units
    std_floor: dict[str, float]  # raw-unit floors from the training files (protocol C)
    floor_fraction: float  # raw-unit std floor = fraction x median first-window std (training)
    threshold: float
    window_rows: int  # protocol window from the manifest
    objective: str
    selected_on: str
    manifest_sha256: str  # of skab.json when the choice was made


def write_zscore_config(config: ZscoreConfig | FixedZscoreConfig, path: Path, force: bool = False):
    """Write a config as JSON with LF endings; raise FileExistsError if it exists."""
    text = json.dumps(asdict(config), indent=2) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w" if force else "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def read_config[C: (ZscoreConfig, FixedZscoreConfig)](path: Path, cls: type[C]) -> C:
    """Read a config of the given class; raise ValueError if keys are missing or extra."""
    data: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {field.name for field in fields(cls)}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(f"Config keys must be {sorted(expected)}.")
    return cls(**data)


def read_zscore_config(path: Path) -> ZscoreConfig:
    """Read the rolling z-score config."""
    return read_config(path, ZscoreConfig)


def config_differences[C: (ZscoreConfig, FixedZscoreConfig)](chosen: C, saved: C) -> list[str]:
    """Names of the fields whose values differ; empty when the settings are identical."""
    return [f.name for f in fields(chosen) if getattr(chosen, f.name) != getattr(saved, f.name)]
