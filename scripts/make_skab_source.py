"""Write the SKAB source record (upstream commit and per-file SHA-256) to data/splits/.

Usage:
    uv run python scripts/make_skab_source.py

Refuses to overwrite an existing record. Prints the SHA-256 to copy into
data/splits/manifest_hashes.json; it does not write that file.
"""

from __future__ import annotations

import argparse
import sys

from telltale.config import SKAB_RAW_DIR, SPLITS_DIR
from telltale.data import splits
from telltale.data.skab_source import SOURCE_FILENAME, build_skab_source, write_skab_source


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)

    target = SPLITS_DIR / SOURCE_FILENAME
    if target.exists():
        print(
            f"ERROR: {target} already exists. The record is frozen and never overwritten.",
            file=sys.stderr,
        )
        return 1

    try:
        record = build_skab_source(SKAB_RAW_DIR)
        write_skab_source(record, target)
    except FileExistsError:
        print(f"ERROR: {target} already exists.", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"Wrote {target}")
    print(f"  source: {record['source']}")
    print(f"  commit: {record['commit']}")
    print(f"  files:  {len(record['files'])}")
    print(f"\nAdd to data/splits/{splits.HASHES_FILENAME}:")
    print(f'  "{target.name}": "{splits.manifest_sha256(target)}"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
