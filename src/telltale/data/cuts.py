"""Build, validate and read the frozen cut points for FD001 selection and calibration.

A test engine's recording stops before failure. To mimic that on a run-to-failure engine, a cut
point c is a cycle number: the model sees cycles 1..c and must predict the true RUL, lifetime - c.
Cuts are drawn once, before any model exists, from unit numbers, training lifetimes and a seed;
never from sensor values or test data. The file is hashed in manifest_hashes.json.

Draw rule "stratified_uniform" (decided 2026-12-15): the integers min_history..lifetime are cut
into cuts_per_engine consecutive strata of near-equal size and one cycle is drawn uniformly
inside each, so an engine's cuts are strictly increasing and spread over its life. Each draw is
SHA-256 of "<seed>:<unit>:<j>" mapped to the stratum, like seeded_order in splits.py, so it does
not depend on numpy or Python versions. Validation engines get five cuts each. Calibration
engines get one each (one stratum, so uniform on min_history..lifetime), because conformal
prediction needs independent calibration points. The two live in separate files. (The reduction
modulo the stratum size has a bias below 1e-17 for strata of at most a few hundred cycles;
it is accepted.)
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

CUTS_DATASET = "cmapss_fd001_cuts"
CUTS_VERSION = 1
CUTS_FILENAME = "cmapss_fd001_cuts.json"
DRAW_RULE = "stratified_uniform"
MIN_HISTORY = 30
VALIDATION_CUTS_PER_ENGINE = 5
CALIBRATION_CUTS_FILENAME = "cmapss_fd001_calibration_cuts.json"
CALIBRATION_CUTS_PER_ENGINE = 1
CUT_SPLITS: tuple[str, ...] = ("validation", "calibration")

CutsFile = dict[str, Any]

_KEYS = frozenset({"dataset", "version", "seed", "created", "manifest_sha256", "protocol", "cuts"})
_PROTOCOL_KEYS = frozenset({"rule", "min_history", "cuts_per_engine"})
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def strata(lifetime: int, min_history: int, n: int) -> list[tuple[int, int]]:
    """Cut the integers min_history..lifetime into n consecutive (low, high) ranges, inclusive."""
    count = lifetime - min_history + 1
    if n < 1 or count < n:
        raise ValueError(f"Cannot cut {count} cycles into {n} non-empty strata.")
    return [
        (min_history + j * count // n, min_history + (j + 1) * count // n - 1) for j in range(n)
    ]


def draw_cycle(seed: int, unit: int, j: int, low: int, high: int) -> int:
    """A cycle in low..high from SHA-256 of "<seed>:<unit>:<j>"."""
    digest = hashlib.sha256(f"{seed}:{unit}:{j}".encode()).digest()
    return low + int.from_bytes(digest[:8], "big") % (high - low + 1)


def engine_cuts(seed: int, unit: int, lifetime: int, min_history: int, n: int) -> list[int]:
    """The n cut cycles of one engine: one per stratum, increasing."""
    return [
        draw_cycle(seed, unit, j, low, high)
        for j, (low, high) in enumerate(strata(lifetime, min_history, n))
    ]


def build_cuts(
    units: list[int],
    lifetimes: Mapping[int, int],
    seed: int,
    created: date,
    manifest_sha256: str,
    split: str = "validation",
    cuts_per_engine: int = VALIDATION_CUTS_PER_ENGINE,
    min_history: int = MIN_HISTORY,
) -> CutsFile:
    """Cut points for the given engines of one split. lifetimes are training lifetimes."""
    if split not in CUT_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {CUT_SPLITS}.")
    missing = [unit for unit in units if unit not in lifetimes]
    if missing:
        raise ValueError(f"No lifetime for units {missing}.")
    return {
        "dataset": CUTS_DATASET,
        "version": CUTS_VERSION,
        "seed": seed,
        "created": created.isoformat(),
        "manifest_sha256": manifest_sha256,
        "protocol": {
            "rule": DRAW_RULE,
            "min_history": min_history,
            "cuts_per_engine": cuts_per_engine,
        },
        "cuts": {
            split: {
                str(unit): engine_cuts(
                    seed, unit, int(lifetimes[unit]), min_history, cuts_per_engine
                )
                for unit in sorted(units)
            }
        },
    }


def _check_header(doc: CutsFile) -> tuple[int, int]:
    """Check keys, scalars and protocol; return (min_history, cuts_per_engine)."""
    if not isinstance(doc, dict) or set(doc) != _KEYS:
        found = sorted(doc) if isinstance(doc, dict) else type(doc).__name__
        raise ValueError(f"Cuts file keys must be {sorted(_KEYS)}, found {found}.")
    if doc["dataset"] != CUTS_DATASET:
        raise ValueError(f"Cuts dataset must be {CUTS_DATASET!r}, found {doc['dataset']!r}.")
    if not _is_int(doc["version"]) or doc["version"] != CUTS_VERSION:
        raise ValueError(f"Cuts version must be {CUTS_VERSION}.")
    if not _is_int(doc["seed"]):
        raise ValueError("Cuts seed must be a whole number.")
    try:
        date.fromisoformat(doc["created"])
    except (TypeError, ValueError) as error:
        raise ValueError("Cuts created must be a YYYY-MM-DD date.") from error
    digest = doc["manifest_sha256"]
    if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
        raise ValueError("Cuts manifest_sha256 must be a lowercase SHA-256.")

    protocol = doc["protocol"]
    if not isinstance(protocol, dict) or set(protocol) != _PROTOCOL_KEYS:
        raise ValueError(f"Cuts protocol keys must be {sorted(_PROTOCOL_KEYS)}.")
    if protocol["rule"] != DRAW_RULE:
        raise ValueError(f"Cuts protocol rule must be {DRAW_RULE!r}.")
    for key in ("min_history", "cuts_per_engine"):
        if not _is_int(protocol[key]) or protocol[key] < 1:
            raise ValueError(f"Cuts protocol {key} must be a positive whole number.")
    return protocol["min_history"], protocol["cuts_per_engine"]


def validate_cuts(
    doc: CutsFile,
    manifest: Mapping[str, Any],
    lifetimes: Mapping[int, int] | None = None,
    manifest_sha256: str | None = None,
) -> str:
    """Raise ValueError unless the cuts file is well formed; return its split name.

    manifest is the validated FD001 split manifest: the engines in the cuts must be exactly the
    engines of that split, so no fit or calibration engine can appear (and none can be missing).
    With lifetimes, every cut must lie in its engine's allowed range and in its own stratum.
    With manifest_sha256, the file must name that manifest.
    """
    min_history, per_engine = _check_header(doc)
    if manifest_sha256 is not None and doc["manifest_sha256"] != manifest_sha256:
        raise ValueError("Cuts manifest_sha256 does not match the manifest.")

    cuts = doc["cuts"]
    if not isinstance(cuts, dict) or len(cuts) != 1 or next(iter(cuts)) not in CUT_SPLITS:
        raise ValueError(f"Cuts must hold exactly one split, one of {CUT_SPLITS}.")
    split, per_unit = next(iter(cuts.items()))
    if not isinstance(per_unit, dict):
        raise ValueError(f"Cuts for {split!r} must be an object keyed by unit.")

    expected = {str(unit) for unit in manifest["splits"][split]}
    if set(per_unit) != expected:
        extra = sorted(set(per_unit) - expected)
        absent = sorted(expected - set(per_unit))
        raise ValueError(
            f"Cuts engines must be exactly the manifest's {split} engines. "
            f"Not in that split: {extra or 'none'}. Missing: {absent or 'none'}."
        )

    for key, values in per_unit.items():
        if not isinstance(values, list) or len(values) != per_engine:
            raise ValueError(f"Unit {key}: expected {per_engine} cuts.")
        if not all(_is_int(value) for value in values):
            raise ValueError(f"Unit {key}: cuts must be whole numbers.")
        if any(a >= b for a, b in zip(values, values[1:], strict=False)):
            raise ValueError(f"Unit {key}: cuts must be strictly increasing.")
        if lifetimes is not None:
            if int(key) not in lifetimes:
                raise ValueError(f"No lifetime for unit {key}.")
            bounds = strata(int(lifetimes[int(key)]), min_history, per_engine)
            for value, (low, high) in zip(values, bounds, strict=True):
                if not low <= value <= high:
                    raise ValueError(
                        f"Unit {key}: cut {value} is outside its stratum {low}..{high}."
                    )
    return split


def cut_points(doc: CutsFile) -> dict[int, list[int]]:
    """The cuts as {unit: [cycle, ...]} for the file's single split."""
    (per_unit,) = doc["cuts"].values()
    return {int(unit): list(values) for unit, values in per_unit.items()}


def load_cuts(
    path: Path,
    manifest: Mapping[str, Any],
    lifetimes: Mapping[int, int] | None = None,
    manifest_sha256: str | None = None,
) -> CutsFile:
    """Read and validate a cuts file."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_cuts(doc, manifest, lifetimes, manifest_sha256)
    return doc


def write_cuts(doc: CutsFile, path: Path, manifest: Mapping[str, Any]) -> None:
    """Validate, then write a new file with LF line endings. Never overwrites."""
    validate_cuts(doc, manifest)
    text = json.dumps(doc, indent=2) + "\n"
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
