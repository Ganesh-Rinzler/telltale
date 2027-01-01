"""Which validation points are narrated: the development set and the evaluation set.

Pure functions on ids and positions; no data is read here. The rule is fixed in the plan
(docs/plans/28-12-2026_plan_narratives.md, section 5), before any narrative exists:

  RUL      the 100 FD001 validation cuts of TAT-77. Development set: the cuts of the 4 smallest
           validation engine ids (20 cuts). Evaluation set: the cuts of the other validation
           engines.
  anomaly  the alarms TAT-77 selected (<= 25 per validation file, seed 2026). Development set: the
           alarms of the first file, in sorted id order, that has any. Evaluation set: for each
           other file, its first 10 selected alarms by row position.

The model and the prompt are chosen on the development set only; the evaluation set is narrated
after both are frozen. Points of one engine or file are correlated; the sets share no engine or
file, so the choice does not leak into the evaluation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

DEV_ENGINES = 4
EVAL_ALARMS_PER_FILE = 10


@dataclass(frozen=True, order=True)
class Point:
    """One thing to narrate: a RUL cut (engine, cycle) or a SKAB alarm (file, scored position)."""

    kind: str  # "rul" or "anomaly"
    group: str  # engine id as text, or SKAB file id
    position: int  # the cut cycle, or the position within the file's scored rows

    @property
    def point_id(self) -> str:
        return f"{self.kind}/{self.group}/{self.position}"


def split_engines(validation_units: Iterable[int]) -> tuple[list[int], list[int]]:
    """(development engines, evaluation engines): the DEV_ENGINES smallest ids, then the rest."""
    units = sorted({int(u) for u in validation_units})
    if len(units) <= DEV_ENGINES:
        raise ValueError(f"Need more than {DEV_ENGINES} validation engines, got {len(units)}.")
    return units[:DEV_ENGINES], units[DEV_ENGINES:]


def rul_points(cuts: Mapping[int, Sequence[int]], units: Iterable[int]) -> list[Point]:
    """The cuts of the given engines, in engine then cycle order."""
    wanted = sorted({int(u) for u in units})
    missing = [u for u in wanted if u not in cuts]
    if missing:
        raise ValueError(f"No cuts for engines {missing}.")
    return [Point("rul", str(u), int(c)) for u in wanted for c in sorted(cuts[u])]


def split_alarms(
    selection: Mapping[str, Sequence[int]],
) -> tuple[list[Point], list[Point]]:
    """(development points, evaluation points) from the selected alarms of each file."""
    files = [f for f in sorted(selection) if len(selection[f])]
    if len(files) < 2:
        raise ValueError("Need at least two files with selected alarms.")
    dev_file, rest = files[0], files[1:]
    development = [Point("anomaly", dev_file, int(p)) for p in sorted(selection[dev_file])]
    evaluation = [
        Point("anomaly", f, int(p))
        for f in rest
        for p in sorted(selection[f])[:EVAL_ALARMS_PER_FILE]
    ]
    return development, evaluation


def spread(points: Sequence[Point], n: int) -> list[Point]:
    """n points spread evenly over the sequence (all of them if n is at least its length)."""
    if n < 0:
        raise ValueError("n must not be negative.")
    if n >= len(points):
        return list(points)
    if n == 0:
        return []
    return [points[(2 * i + 1) * len(points) // (2 * n)] for i in range(n)]


def development_and_evaluation(
    validation_units: Iterable[int],
    cuts: Mapping[int, Sequence[int]],
    selection: Mapping[str, Sequence[int]],
) -> tuple[list[Point], list[Point]]:
    """The two sets of points, RUL first then anomaly, each in a fixed order."""
    dev_units, eval_units = split_engines(validation_units)
    dev_alarms, eval_alarms = split_alarms(selection)
    return (
        [*rul_points(cuts, dev_units), *dev_alarms],
        [*rul_points(cuts, eval_units), *eval_alarms],
    )
