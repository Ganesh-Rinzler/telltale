"""The fresh evaluation points of round 2 (TAT-90): draw rules, file format, checks.

Pure functions on positions, cycles and lifetimes; no data is read here. The rules are fixed in
docs/plans/29-12-2026_plan_narratives-round-2.md (section 1) before any narrative of round 2 exists.

  anomaly  An alarm run is a maximal stretch of consecutive scored positions at or above the
           threshold. For each file that had round-1 evaluation alarms (never the development
           file other/10), take its runs that hold no round-1 evaluation alarm, draw up to 10 of
           them without replacement, and in each chosen run draw one alarm. So no two fresh alarms
           are neighbours of each other or of a round-1 alarm.
  RUL      For each evaluation engine, cut the cycles min_history..lifetime into 5 strata exactly
           as cuts.py does, and in each stratum draw one cycle at least MIN_DISTANCE (7) cycles
           away from every round-1 cut of that engine.

Every draw is SHA-256 of a text key mapped to a range (the cuts.py method), so the result does
not depend on numpy or Python versions or on the order of the inputs. The fresh RUL cuts are on
the same engines as round 1's: they are correlated with round 1, and the report says so.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from telltale.data.cuts import MIN_HISTORY, strata
from telltale.narrative.points import Point

DATASET = "narrative_round2_points"
VERSION = 1
FILENAME = "narrative_round2_points.json"
SEED = 2026
ALARMS_PER_FILE = 10
CUTS_PER_ENGINE = 5
MIN_DISTANCE = 7  # 10 leaves engine 57's stratum 1 empty; 7 is the largest that does not
EXCLUDED_FILES: tuple[str, ...] = ("other/10",)  # the development file

PROTOCOL: dict[str, Any] = {
    "alarm_rule": "one alarm in each of up to 10 runs without a round-1 evaluation alarm",
    "rul_rule": "one cycle per stratum, at least min_distance from every round-1 cut",
    "alarms_per_file": ALARMS_PER_FILE,
    "cuts_per_engine": CUTS_PER_ENGINE,
    "min_distance": MIN_DISTANCE,
    "min_history": MIN_HISTORY,
    "excluded_files": list(EXCLUDED_FILES),
}
_KEYS = frozenset(
    {
        "dataset",
        "version",
        "seed",
        "created",
        "protocol",
        "inputs_sha256",
        "round1_alarms_avoided",
        "rul",
        "anomaly",
    }
)
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def draw(seed: int, key: str, n: int) -> int:
    """An integer in 0..n-1 from SHA-256 of "<seed>:<key>"."""
    if n < 1:
        raise ValueError("Cannot draw from an empty range.")
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % n


# --- anomaly alarms -----------------------------------------------------------------------------


def alarm_runs(positions: Sequence[int]) -> list[tuple[int, int]]:
    """Maximal runs (first, last) of consecutive positions, in order; duplicates are ignored."""
    runs: list[tuple[int, int]] = []
    for position in sorted({int(p) for p in positions}):
        if runs and position == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], position)
        else:
            runs.append((position, position))
    return runs


def free_runs(runs: Sequence[tuple[int, int]], avoid: Sequence[int]) -> list[tuple[int, int]]:
    """The runs that contain none of the avoided positions."""
    taken = sorted({int(p) for p in avoid})
    return [(a, b) for a, b in runs if not any(a <= p <= b for p in taken)]


def draw_file_alarms(
    file_id: str,
    positions: Sequence[int],
    avoid: Sequence[int],
    seed: int = SEED,
    per_file: int = ALARMS_PER_FILE,
) -> tuple[list[int], dict[str, int]]:
    """(chosen alarm positions in order, counts) for one file.

    Fewer free runs than per_file gives fewer alarms; the counts say how many were available.
    """
    runs = alarm_runs(positions)
    free = free_runs(runs, avoid)
    remaining = list(free)
    chosen_runs = []
    for j in range(min(per_file, len(free))):
        chosen_runs.append(remaining.pop(draw(seed, f"r2:{file_id}:run:{j}", len(remaining))))
    chosen = sorted(a + draw(seed, f"r2:{file_id}:alarm:{a}", b - a + 1) for a, b in chosen_runs)
    counts = {
        "alarms": len({int(p) for p in positions}),
        "runs": len(runs),
        "free_runs": len(free),
        "free_alarms": sum(b - a + 1 for a, b in free),
        "chosen": len(chosen),
    }
    return chosen, counts


def is_excluded(file_id: str) -> bool:
    return file_id.removesuffix(".csv") in EXCLUDED_FILES


def draw_alarms(
    alarms: Mapping[str, Sequence[int]],
    round1_alarms: Mapping[str, Sequence[int]],
    seed: int = SEED,
    per_file: int = ALARMS_PER_FILE,
) -> tuple[dict[str, list[int]], dict[str, dict[str, int]]]:
    """Fresh alarms per file, for each file with round-1 evaluation alarms, never other/10.

    alarms: every alarm position of each validation file; round1_alarms: the round-1 evaluation
    alarm positions. Files in sorted order.
    """
    out: dict[str, list[int]] = {}
    counts: dict[str, dict[str, int]] = {}
    for file_id in sorted(round1_alarms):
        if is_excluded(file_id):
            raise ValueError(f"{file_id} is the development file and cannot be drawn from.")
        if file_id not in alarms:
            raise ValueError(f"No alarms given for {file_id}.")
        out[file_id], counts[file_id] = draw_file_alarms(
            file_id, alarms[file_id], round1_alarms[file_id], seed, per_file
        )
    return out, counts


# --- RUL cuts -----------------------------------------------------------------------------------


def allowed_cycles(low: int, high: int, old_cuts: Sequence[int], distance: int) -> list[int]:
    """The cycles low..high at least `distance` away from every old cut."""
    return [c for c in range(low, high + 1) if all(abs(c - int(o)) >= distance for o in old_cuts)]


def draw_rul_cuts(
    lifetimes: Mapping[int, int],
    old_cuts: Mapping[int, Sequence[int]],
    seed: int = SEED,
    n: int = CUTS_PER_ENGINE,
    distance: int = MIN_DISTANCE,
    min_history: int = MIN_HISTORY,
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """(fresh cuts per engine, allowed-cycle counts per stratum), for the engines in old_cuts.

    Raises ValueError, naming the engine and stratum, if a stratum has no allowed cycle.
    """
    cuts: dict[int, list[int]] = {}
    sizes: dict[int, list[int]] = {}
    for unit in sorted(old_cuts):
        if unit not in lifetimes:
            raise ValueError(f"No lifetime for engine {unit}.")
        cuts[unit], sizes[unit] = [], []
        for j, (low, high) in enumerate(strata(int(lifetimes[unit]), min_history, n)):
            allowed = allowed_cycles(low, high, old_cuts[unit], distance)
            if not allowed:
                raise ValueError(
                    f"Engine {unit}: stratum {j} ({low}..{high}) has no cycle at least "
                    f"{distance} from a round-1 cut."
                )
            cuts[unit].append(allowed[draw(seed, f"r2:{unit}:cut:{j}", len(allowed))])
            sizes[unit].append(len(allowed))
    return cuts, sizes


# --- the file -----------------------------------------------------------------------------------


def build_document(
    rul: Mapping[int, Sequence[int]],
    anomaly: Mapping[str, Sequence[int]],
    round1_alarms: Mapping[str, Sequence[int]],
    inputs_sha256: Mapping[str, str],
    created: date,
    seed: int = SEED,
) -> dict[str, Any]:
    """The points file as a dict, validated before it is returned."""
    doc = {
        "dataset": DATASET,
        "version": VERSION,
        "seed": seed,
        "created": created.isoformat(),
        "protocol": dict(PROTOCOL),
        "inputs_sha256": dict(sorted(inputs_sha256.items())),
        "round1_alarms_avoided": {
            f: sorted(int(p) for p in round1_alarms[f]) for f in sorted(round1_alarms)
        },
        "rul": {str(u): [int(c) for c in rul[u]] for u in sorted(rul)},
        "anomaly": {f: [int(p) for p in anomaly[f]] for f in sorted(anomaly)},
    }
    validate_document(doc)
    return doc


def validate_document(doc: Mapping[str, Any]) -> None:
    """Raise ValueError unless the document has the documented shape."""
    if not isinstance(doc, dict) or set(doc) != _KEYS:
        found = sorted(doc) if isinstance(doc, dict) else type(doc).__name__
        raise ValueError(f"Round-2 points keys must be {sorted(_KEYS)}, found {found}.")
    if doc["dataset"] != DATASET or doc["version"] != VERSION:
        raise ValueError(f"Round-2 points must be dataset {DATASET!r} version {VERSION}.")
    if not _is_int(doc["seed"]):
        raise ValueError("Round-2 points seed must be a whole number.")
    try:
        date.fromisoformat(doc["created"])
    except (TypeError, ValueError) as error:
        raise ValueError("Round-2 points created must be a YYYY-MM-DD date.") from error
    if doc["protocol"] != PROTOCOL:
        raise ValueError("Round-2 points protocol differs from the one fixed in the plan.")
    hashes = doc["inputs_sha256"]
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Round-2 points inputs_sha256 must name the files the draw used.")
    for name, digest in hashes.items():
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ValueError(f"inputs_sha256[{name!r}] must be a lowercase SHA-256.")

    rul, anomaly, avoided = doc["rul"], doc["anomaly"], doc["round1_alarms_avoided"]
    for name, part in (("rul", rul), ("anomaly", anomaly), ("round1_alarms_avoided", avoided)):
        if not isinstance(part, dict) or not part:
            raise ValueError(f"Round-2 points {name} must be a non-empty object.")
    for unit, cycles in rul.items():
        if not unit.isdigit() or not isinstance(cycles, list) or len(cycles) != CUTS_PER_ENGINE:
            raise ValueError(f"RUL engine {unit}: expected {CUTS_PER_ENGINE} cycles.")
        if not all(_is_int(c) and c >= MIN_HISTORY for c in cycles):
            raise ValueError(f"RUL engine {unit}: cycles must be whole numbers from {MIN_HISTORY}.")
        if any(a >= b for a, b in zip(cycles, cycles[1:], strict=False)):
            raise ValueError(f"RUL engine {unit}: cycles must be strictly increasing.")
    if set(anomaly) != set(avoided):
        raise ValueError("anomaly and round1_alarms_avoided must name the same files.")
    for file_id, positions in anomaly.items():
        if is_excluded(file_id):
            raise ValueError(f"{file_id} is the development file.")
        if not isinstance(positions, list) or not 0 < len(positions) <= ALARMS_PER_FILE:
            raise ValueError(f"{file_id}: expected 1 to {ALARMS_PER_FILE} alarms.")
        if not all(_is_int(p) and p >= 0 for p in positions):
            raise ValueError(f"{file_id}: positions must be whole numbers from 0.")
        if any(a >= b for a, b in zip(positions, positions[1:], strict=False)):
            raise ValueError(f"{file_id}: positions must be strictly increasing.")
        if set(positions) & set(avoided[file_id]):
            raise ValueError(f"{file_id}: a fresh alarm is a round-1 evaluation alarm.")


def check_against_round1(
    doc: Mapping[str, Any],
    old_cuts: Mapping[int, Sequence[int]],
    old_alarms: Mapping[str, Sequence[int]],
    lifetimes: Mapping[int, int] | None = None,
    alarms: Mapping[str, Sequence[int]] | None = None,
) -> None:
    """Raise ValueError unless the fresh points keep the rules against round 1's.

    old_cuts and old_alarms are round 1's evaluation cuts and alarms. With lifetimes each cut must
    lie in its own stratum; with alarms (every alarm position per file) each fresh position must be
    an alarm in a run of its own that holds no round-1 alarm.
    """
    if {int(u) for u in doc["rul"]} != set(old_cuts):
        raise ValueError("Fresh RUL engines must be exactly the round-1 evaluation engines.")
    for unit, cycles in doc["rul"].items():
        old = old_cuts[int(unit)]
        for c in cycles:
            if any(abs(c - int(o)) < MIN_DISTANCE for o in old):
                raise ValueError(
                    f"Engine {unit}: cut {c} is within {MIN_DISTANCE} of a round-1 cut."
                )
        if lifetimes is not None:
            bounds = strata(int(lifetimes[int(unit)]), MIN_HISTORY, CUTS_PER_ENGINE)
            for c, (low, high) in zip(cycles, bounds, strict=True):
                if not low <= c <= high:
                    raise ValueError(
                        f"Engine {unit}: cut {c} is outside its stratum {low}..{high}."
                    )
    if set(doc["anomaly"]) != set(old_alarms):
        raise ValueError("Fresh alarm files must be exactly the round-1 evaluation files.")
    if doc["round1_alarms_avoided"] != {
        f: sorted(int(p) for p in old_alarms[f]) for f in sorted(old_alarms)
    }:
        raise ValueError("round1_alarms_avoided does not match round 1's evaluation alarms.")
    if alarms is not None:
        for file_id, positions in doc["anomaly"].items():
            runs = alarm_runs(alarms[file_id])
            owner = []
            for p in positions:
                run = next(((a, b) for a, b in runs if a <= p <= b), None)
                if run is None:
                    raise ValueError(f"{file_id}: position {p} is not an alarm.")
                if any(run[0] <= int(o) <= run[1] for o in old_alarms[file_id]):
                    raise ValueError(f"{file_id}: position {p} is in a run with a round-1 alarm.")
                owner.append(run)
            if len(set(owner)) != len(owner):
                raise ValueError(f"{file_id}: two fresh alarms share one run.")


def points_of(doc: Mapping[str, Any]) -> list[Point]:
    """The fresh points, RUL first then anomaly, each in a fixed order (like round 1)."""
    rul = [Point("rul", u, c) for u in sorted(doc["rul"], key=int) for c in doc["rul"][u]]
    anomaly = [Point("anomaly", f, p) for f in sorted(doc["anomaly"]) for p in doc["anomaly"][f]]
    return [*rul, *anomaly]


def points_problem(points: Path, hashes: Path) -> str | None:
    """Why the round-2 points file cannot be used, or None: it must exist, be valid, and be the
    file whose SHA-256 is recorded in manifest_hashes.json."""
    if not Path(points).exists():
        return f"{points} does not exist; Ganesh writes it with propose_round2_points.py (TAT-90)."
    try:
        read_points(points)
        recorded = json.loads(Path(hashes).read_text(encoding="utf-8")).get(FILENAME)
    except (ValueError, OSError) as problem:
        return f"cannot read the points file or the hashes ({problem})."
    if recorded != hashlib.sha256(Path(points).read_bytes()).hexdigest():
        return f"{Path(points).name} does not match the SHA-256 recorded in {Path(hashes).name}."
    return None


def tight_strata(sizes: Mapping[int, Sequence[int]], n: int = 3) -> list[tuple[int, int, int]]:
    """The n strata with the fewest allowed cycles: (engine, stratum, allowed), smallest first."""
    rows = [(count, unit, j) for unit, counts in sizes.items() for j, count in enumerate(counts)]
    return [(unit, j, count) for count, unit, j in sorted(rows)[:n]]


def read_points(path: Path) -> dict[str, Any]:
    """Read and validate the committed points file."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_document(doc)
    return doc
