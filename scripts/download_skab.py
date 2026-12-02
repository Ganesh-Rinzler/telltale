"""Download the SKAB CSV files, pinned to one commit, into data/raw/skab/<subfolder>/<file>.csv.

Usage:
    uv run python scripts/download_skab.py [--force]

Lists the files with the GitHub trees API at the pinned commit, checks the expected counts
before downloading anything, then fetches each file from raw.githubusercontent.com.
Writes data/raw/skab/SOURCE.txt with the source, commit, run date and SHA-256 of every file.
Standard library only. No code is taken from the SKAB repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from telltale.config import SKAB_RAW_DIR

REPO_URL = "https://github.com/waico/SKAB"
COMMIT_SHA = "b2c0d46c2971dcbfe71e26087b6d231998bb91c2"
TREE_URL = f"https://api.github.com/repos/waico/SKAB/git/trees/{COMMIT_SHA}?recursive=1"
RAW_URL = f"https://raw.githubusercontent.com/waico/SKAB/{COMMIT_SHA}/{{path}}"

EXPECTED_COUNTS: dict[str, int] = {"anomaly-free": 1, "valve1": 16, "valve2": 4, "other": 14}
EXPECTED_TOTAL = sum(EXPECTED_COUNTS.values())  # 35

USER_AGENT = "telltale-downloader"
TIMEOUT_S = 60


def fetch(url: str) -> bytes:
    """GET a URL and return the body; raises urllib.error.URLError on failure."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        return response.read()


def list_csv_paths(tree: dict) -> list[str]:
    """Return sorted repo paths data/<subfolder>/<name>.csv from a git-trees API response."""
    if tree.get("truncated"):
        raise ValueError("GitHub returned a truncated tree; the file list may be incomplete.")
    paths = []
    for entry in tree["tree"]:
        if entry.get("type") != "blob":
            continue
        path = PurePosixPath(entry["path"])
        if len(path.parts) == 3 and path.parts[0] == "data" and path.suffix == ".csv":
            paths.append(entry["path"])
    return sorted(paths)


def check_counts(paths: list[str]) -> None:
    """Raise ValueError unless the files per subfolder match EXPECTED_COUNTS exactly."""
    found = Counter(PurePosixPath(p).parts[1] for p in paths)
    if dict(found) == EXPECTED_COUNTS:
        return
    folders = sorted(set(EXPECTED_COUNTS) | set(found))
    lines = [
        f"  {folder}: expected {EXPECTED_COUNTS.get(folder, 0)}, found {found.get(folder, 0)}"
        for folder in folders
    ]
    raise ValueError(
        f"SKAB file count mismatch at commit {COMMIT_SHA} "
        f"(expected {EXPECTED_TOTAL}, found {len(paths)}):\n" + "\n".join(lines)
    )


def local_path(repo_path: str, dest: Path) -> Path:
    """Map data/<subfolder>/<name>.csv to dest/<subfolder>/<name>.csv."""
    _, subfolder, name = PurePosixPath(repo_path).parts
    return dest / subfolder / name


def download(url: str, target: Path) -> None:
    """Download to a .part file, then rename, so an interrupted run leaves no partial file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(fetch(url))
    partial.replace(target)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_source(dest: Path, paths: list[str]) -> Path:
    """Write SOURCE.txt with provenance and a SHA-256 line per file; return its path."""
    lines = [
        f"source: {REPO_URL}",
        f"commit: {COMMIT_SHA}",
        f"run_date_utc: {datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        "license: GPL-3.0 (dataset keeps its own terms; never committed to this repo)",
        f"files: {len(paths)}",
        "",
        "sha256  path",
    ]
    for repo_path in paths:
        target = local_path(repo_path, dest)
        lines.append(f"{sha256_file(target)}  {target.relative_to(dest).as_posix()}")
    source = dest / "SOURCE.txt"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return source


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args(argv)
    dest = SKAB_RAW_DIR

    try:
        tree = json.loads(fetch(TREE_URL))
        paths = list_csv_paths(tree)
        check_counts(paths)
    except (urllib.error.URLError, ValueError) as error:
        print(f"ERROR: could not list SKAB files: {error}", file=sys.stderr)
        return 1
    print(f"Found {len(paths)} CSV files at commit {COMMIT_SHA[:7]}.")

    downloaded = skipped = 0
    for repo_path in paths:
        target = local_path(repo_path, dest)
        if target.exists() and not args.force:
            skipped += 1
            continue
        try:
            download(RAW_URL.format(path=repo_path), target)
        except urllib.error.URLError as error:
            print(f"ERROR: failed to download {repo_path}: {error}", file=sys.stderr)
            return 1
        downloaded += 1
        print(f"  downloaded {target.relative_to(dest).as_posix()}")

    source = write_source(dest, paths)
    print(f"Done: {downloaded} downloaded, {skipped} already present. Wrote {source}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
