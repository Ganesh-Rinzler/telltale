"""Write one frozen split manifest to data/splits/.

Usage:
    uv run python scripts/make_splits.py --dataset skab|cmapss_fd001 --seed N

Refuses to overwrite an existing manifest. Prints a summary and the SHA-256 to copy into
data/splits/manifest_hashes.json; it does not write that file.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date

from telltale.config import CMAPSS_RAW_DIR, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data import splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.data.skab import list_skab_files


def skab_summary(manifest: splits.Manifest) -> list[str]:
    """Files per split, in total and per folder."""
    assigned = manifest["splits"]
    folders = ["anomaly-free", *splits.SKAB_COUNTS]
    lines = ["folder        " + "".join(f"{name:>12}" for name in splits.SKAB_SPLITS)]
    for folder in folders:
        counts = [
            sum(file_id.startswith(f"{folder}/") for file_id in assigned[name])
            for name in splits.SKAB_SPLITS
        ]
        lines.append(f"{folder:<14}" + "".join(f"{count:>12}" for count in counts))
    totals = [len(assigned[name]) for name in splits.SKAB_SPLITS]
    lines.append(f"{'total':<14}" + "".join(f"{count:>12}" for count in totals))
    return lines


def fd001_summary(manifest: splits.Manifest, lifetimes: dict[int, int]) -> list[str]:
    """Engines and lifetimes per split, then engines per split in each lifetime band."""
    assigned = manifest["splits"]
    lines = [f"{'split':<14}{'engines':>9}{'mean life':>11}{'min':>6}{'max':>6}"]
    for name in splits.FD001_SPLITS:
        lives = [lifetimes[unit] for unit in assigned[name]]
        mean = sum(lives) / len(lives)
        lines.append(f"{name:<14}{len(lives):>9}{mean:>11.1f}{min(lives):>6}{max(lives):>6}")

    header = "".join(f"{name:>13}" for name in splits.FD001_SPLITS)
    lines += ["", f"{'band':<6}{'lifetimes':<11}{header}"]
    for number, band in enumerate(splits.fd001_bands(lifetimes), start=1):
        span = f"{lifetimes[band[0]]}-{lifetimes[band[-1]]}"
        counts = "".join(
            f"{len(set(band) & set(assigned[name])):>13}" for name in splits.FD001_SPLITS
        )
        lines.append(f"{number:<6}{span:<11}{counts}")
    return lines


def build(dataset: str, seed: int) -> tuple[splits.Manifest, list[str]]:
    """Build the manifest for a dataset from the downloaded data, with its summary lines."""
    if dataset == splits.SKAB:
        manifest = splits.build_skab_manifest(list_skab_files(SKAB_RAW_DIR), seed, date.today())
        return manifest, skab_summary(manifest)

    train = load_cmapss("FD001", "train", CMAPSS_RAW_DIR)
    lifetimes = {int(unit): int(life) for unit, life in engine_lifetimes(train).items()}
    final_test = splits.read_source_hashes(CMAPSS_RAW_DIR / "SOURCE.txt", splits.FD001_TEST_FILES)
    manifest = splits.build_fd001_manifest(lifetimes, seed, date.today(), final_test)
    return manifest, fd001_summary(manifest, lifetimes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, choices=splits.DATASETS)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args(argv)

    target = SPLITS_DIR / splits.manifest_filename(args.dataset)
    refusal = f"ERROR: {target} already exists. Manifests are frozen and never overwritten."
    # Checked before building, so no summary of an alternative split is ever shown.
    if target.exists():
        print(refusal, file=sys.stderr)
        return 1

    try:
        manifest, summary = build(args.dataset, args.seed)
        splits.write_manifest(manifest, target)
    except FileExistsError:
        print(refusal, file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"Wrote {target} (seed {args.seed})\n")
    print("\n".join(summary))
    print(f"\nAdd to data/splits/{splits.HASHES_FILENAME}:")
    print(f'  "{target.name}": "{splits.manifest_sha256(target)}"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
