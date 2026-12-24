"""Write the frozen validation or calibration cut points for FD001 to data/splits/.

Usage:
    uv run python scripts/make_cuts.py --seed N [--split {validation,calibration}]

Uses the FD001 split manifest and the training lifetimes only: no sensor values, no test data.
Refuses to overwrite an existing file, and refuses if the manifest differs from the hash recorded
in data/splits/manifest_hashes.json. Prints a summary and the SHA-256 to copy into that file; it
does not write that file.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date

from telltale.config import CMAPSS_RAW_DIR, SPLITS_DIR
from telltale.data import cuts, splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes

# Only to describe the result: the share of cuts whose true RUL is above this. It is not the cap.
ILLUSTRATION_RUL = 125

# split -> (file name, cuts per engine)
SPLIT_FILES = {
    "validation": (cuts.CUTS_FILENAME, cuts.VALIDATION_CUTS_PER_ENGINE),
    "calibration": (cuts.CALIBRATION_CUTS_FILENAME, cuts.CALIBRATION_CUTS_PER_ENGINE),
}


def summary(doc: cuts.CutsFile, lifetimes: dict[int, int]) -> list[str]:
    """Per-engine cuts and true RULs, then totals."""
    points = cuts.cut_points(doc)
    lines = [f"{'unit':>5}{'life':>6}  cuts (true RUL = life - cut)"]
    ruls = []
    for unit, values in points.items():
        life = lifetimes[unit]
        ruls += [life - value for value in values]
        lines.append(f"{unit:>5}{life:>6}  " + ", ".join(f"{v} ({life - v})" for v in values))
    flat = [value for values in points.values() for value in values]
    above = sum(rul > ILLUSTRATION_RUL for rul in ruls)
    lines += [
        "",
        f"engines {len(points)}, cuts {len(flat)}",
        f"lowest cut {min(flat)}, highest cut {max(flat)}",
        f"true RUL: lowest {min(ruls)}, highest {max(ruls)}",
        f"cuts with true RUL above {ILLUSTRATION_RUL}: {above} of {len(ruls)}",
    ]
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--split", choices=sorted(SPLIT_FILES), default="validation")
    args = parser.parse_args(argv)

    filename, per_engine = SPLIT_FILES[args.split]
    target = SPLITS_DIR / filename
    refusal = f"ERROR: {target} already exists. Cut points are frozen and never overwritten."
    # Checked before building, so no summary of an alternative draw is ever shown.
    if target.exists():
        print(refusal, file=sys.stderr)
        return 1

    try:
        manifest_path = SPLITS_DIR / splits.manifest_filename(splits.FD001)
        manifest = splits.load_manifest(manifest_path, expected_ids=None)
        digest = splits.manifest_sha256(manifest_path)
        recorded = json.loads((SPLITS_DIR / splits.HASHES_FILENAME).read_text(encoding="utf-8"))
        if recorded.get(manifest_path.name) != digest:
            raise ValueError(
                f"{manifest_path.name} differs from the hash in {splits.HASHES_FILENAME}."
            )

        train = load_cmapss("FD001", "train", CMAPSS_RAW_DIR)
        lifetimes = {int(unit): int(life) for unit, life in engine_lifetimes(train).items()}
        doc = cuts.build_cuts(
            splits.split_ids(manifest, args.split),
            lifetimes,
            args.seed,
            date.today(),
            digest,
            split=args.split,
            cuts_per_engine=per_engine,
        )
        cuts.write_cuts(doc, target, manifest)
    except FileExistsError:
        print(refusal, file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"Wrote {target} (seed {args.seed})\n")
    print("\n".join(summary(doc, lifetimes)))
    print(f"\nAdd to data/splits/{splits.HASHES_FILENAME}:")
    print(f'  "{target.name}": "{splits.manifest_sha256(target)}"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
