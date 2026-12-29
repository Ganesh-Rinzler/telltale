"""The chosen narrative settings, as a small committed JSON file (settings only, no metrics).

Written in TAT-87 after the model is chosen on the development set; read by the evaluation and
by the API. The pinned digest is what makes a cache entry or a live answer count as "this model".
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NarrativeConfig:
    provider: str
    model: str  # the Ollama tag
    digest: str  # of the weights the cache was made with
    options: dict[str, Any]  # temperature, seed, top_k, num_predict, num_ctx
    think: bool | None  # None: not sent
    prompt_version: str
    prompt_sha256: str  # of the system text, so a changed prompt cannot go unnoticed
    selected_on: str  # "development set"


def write_narrative_config(config: NarrativeConfig, path: Path, force: bool = False) -> None:
    """Write the config as JSON with LF endings; raise FileExistsError if it exists."""
    text = json.dumps(asdict(config), indent=2) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w" if force else "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def read_narrative_config(path: Path) -> NarrativeConfig:
    """Read the config; raise ValueError if keys are missing or extra."""
    data: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {field.name for field in fields(NarrativeConfig)}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(f"Config keys must be {sorted(expected)}.")
    return NarrativeConfig(**data)
