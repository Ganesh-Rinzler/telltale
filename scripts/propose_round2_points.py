"""Propose the fresh evaluation points of round 2 (TAT-90).

Usage:
    uv run python scripts/propose_round2_points.py --dry-run
    uv run python scripts/propose_round2_points.py --write      # Ganesh only

One of the two flags is required. --dry-run prints the counts and the proposal and writes nothing.
--write creates data/splits/narrative_round2_points.json, refusing if it exists; only Ganesh runs
it, then checks the file, adds its SHA-256 to data/splits/manifest_hashes.json and commits both.
The draw rules are in telltale.narrative.round2_points and in the plan (section 1).

Reads validation data only (the FD001 training file and the SKAB validation files, through the
built models); no test file, and no narrative is generated or read.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

from telltale.config import (
    CMAPSS_RAW_DIR,
    CONFIGS_DIR,
    MODELS_DIR,
    SKAB_RAW_DIR,
    SPLITS_DIR,
)
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.narrative import round2_points as r2
from telltale.narrative.evaluation import write_json_exclusive
from telltale.narrative.inputs import ValidationSource

# Files the draw depends on (an alarm depends on the anomaly model and its threshold).
INPUT_FILES = {
    "data/splits/skab.json": SPLITS_DIR / splits.manifest_filename(splits.SKAB),
    "data/splits/cmapss_fd001.json": SPLITS_DIR / splits.manifest_filename(splits.FD001),
    "data/splits/cmapss_fd001_cuts.json": SPLITS_DIR / cuts_module.CUTS_FILENAME,
    "configs/iforest.json": CONFIGS_DIR / "iforest.json",
    "models/manifest.json": MODELS_DIR / "manifest.json",
}


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="print the proposal, write nothing")
    mode.add_argument("--write", action="store_true", help="create the file (Ganesh only)")
    args = parser.parse_args(argv)

    source = ValidationSource(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR, CMAPSS_RAW_DIR, SKAB_RAW_DIR)
    _, evaluation = source.points()
    eval_units = sorted({int(p.group) for p in evaluation if p.kind == "rul"})
    old_cuts = {u: list(source.cuts[u]) for u in eval_units}
    old_alarms: dict[str, list[int]] = defaultdict(list)
    for point in evaluation:
        if point.kind == "anomaly":
            old_alarms[point.group].append(point.position)

    anomaly, counts = r2.draw_alarms(source.alarm_positions, old_alarms)
    print("Anomaly: alarms, runs, free runs (no round-1 evaluation alarm), chosen")
    for file_id, c in counts.items():
        short = " (fewer than 10: a shortfall)" if c["chosen"] < r2.ALARMS_PER_FILE else ""
        print(
            f"  {file_id:<10} alarms {c['alarms']:>4}  runs {c['runs']:>3}  "
            f"free {c['free_runs']:>3} ({c['free_alarms']} alarms)  chosen {c['chosen']}{short}"
        )
    print(f"  total chosen: {sum(len(v) for v in anomaly.values())}")
    try:
        rul, sizes = r2.draw_rul_cuts(source.lifetimes, old_cuts)
    except ValueError as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1

    print("RUL: allowed cycles in each of the 5 strata, per evaluation engine")
    for unit in sorted(sizes):
        print(f"  engine {unit:>3} lifetime {source.lifetimes[unit]:>3}  {sizes[unit]}")
    print(f"  total cuts: {sum(len(v) for v in rul.values())}")

    doc = r2.build_document(
        rul,
        anomaly,
        old_alarms,
        {name: sha256_of(path) for name, path in INPUT_FILES.items()},
        date.today(),
    )
    r2.check_against_round1(doc, old_cuts, old_alarms, source.lifetimes, source.alarm_positions)
    points = r2.points_of(doc)
    print(f"Checks against round 1 passed; {len(points)} fresh points.")

    if args.dry_run:
        print("Dry run: nothing written. Proposed points:")
        print("  rul:", {u: v for u, v in doc["rul"].items()})
        print("  anomaly:", doc["anomaly"])
        return 0
    path = SPLITS_DIR / r2.FILENAME
    write_json_exclusive(path, doc)
    print(f"Wrote {path}. Check it, add its SHA-256 to manifest_hashes.json, commit both.")
    print(f"sha256 {sha256_of(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
