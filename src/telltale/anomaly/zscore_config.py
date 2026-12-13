"""The chosen rolling z-score settings, as a small committed JSON file.

TAT-37 reads this file and runs the detector once on test, without choosing anything again.
It holds settings only, no metrics. write_zscore_config never overwrites unless force=True.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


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


def write_zscore_config(config: ZscoreConfig, path: Path, force: bool = False) -> None:
    """Write the config as JSON with LF endings; raise FileExistsError if it exists."""
    text = json.dumps(asdict(config), indent=2) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w" if force else "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def read_zscore_config(path: Path) -> ZscoreConfig:
    """Read a config; raise ValueError if keys are missing or extra."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = set(ZscoreConfig.__dataclass_fields__)
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(f"Config keys must be {sorted(expected)}.")
    return ZscoreConfig(**data)


def config_differences(chosen: ZscoreConfig, saved: ZscoreConfig) -> list[str]:
    """Names of the fields whose values differ; empty when the settings are identical."""
    return [
        name
        for name in ZscoreConfig.__dataclass_fields__
        if getattr(chosen, name) != getattr(saved, name)
    ]
