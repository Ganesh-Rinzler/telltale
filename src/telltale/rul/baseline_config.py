"""The chosen RUL caps of the two baselines, as a small committed JSON file.

Settings and fitted parameters only (the constant's value is a fitted parameter, like the fixed
z-score's mean and std), no metrics. Later stages read it to refit the baselines and to put the
constant, at its own chosen cap, first in every comparison table. write never overwrites unless
force=True.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RulBaselinesConfig:
    cap_grid: list[int | None]  # None is "no cap"
    chosen_cap: dict[str, int | None]  # keys: constant, linear_regression
    constant_value: float  # fitted: mean capped target over fit rows, at the constant's cap
    kept_columns: list[str]  # decided on the fit engines
    drop_modal_share: float
    objective: str
    selected_on: str
    tie_break: str
    manifest_sha256: str  # of cmapss_fd001.json when the choice was made
    cuts_sha256: str  # of cmapss_fd001_cuts.json
    cut_protocol: dict[str, Any]  # rule, min_history, cuts_per_engine, seed


_BASELINES = frozenset({"constant", "linear_regression"})


def write_baselines_config(config: RulBaselinesConfig, path: Path, force: bool = False) -> None:
    """Write the config as JSON with LF endings; raise FileExistsError if it exists."""
    text = json.dumps(asdict(config), indent=2) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w" if force else "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def read_baselines_config(path: Path) -> RulBaselinesConfig:
    """Read the config; raise ValueError if keys are missing or extra."""
    data: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {field.name for field in fields(RulBaselinesConfig)}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(f"Config keys must be {sorted(expected)}.")
    if not isinstance(data["chosen_cap"], dict) or set(data["chosen_cap"]) != _BASELINES:
        raise ValueError(f"chosen_cap must name exactly {sorted(_BASELINES)}.")
    return RulBaselinesConfig(**data)


def baselines_config_differences(
    chosen: RulBaselinesConfig, saved: RulBaselinesConfig
) -> list[str]:
    """Names of the fields whose values differ; empty when the settings are identical."""
    return [f.name for f in fields(chosen) if getattr(chosen, f.name) != getattr(saved, f.name)]
