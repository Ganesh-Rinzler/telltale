"""Download NASA C-MAPSS and extract the train/test/RUL files flat into data/raw/cmapss/.

Usage:
    uv run python scripts/download_cmapss.py [--force]

The archive may contain folders and nested zips; both are walked, and only the 12 expected
files (train_/test_/RUL_FD001..FD004.txt) are written, by basename, into data/raw/cmapss/.
No path stored inside the archive is used, so nothing can be written outside that folder.
Writes data/raw/cmapss/SOURCE.txt with the URL, run date and SHA-256 of the zip and FD001 files.
Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import IO

from telltale.config import CMAPSS_RAW_DIR

DATA_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
LANDING_PAGE = "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data"
ZIP_NAME = "CMAPSSData.zip"

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
EXPECTED_FILES: tuple[str, ...] = tuple(
    f"{kind}_{subset}.txt" for subset in SUBSETS for kind in ("train", "test", "RUL")
)
FD001_FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")

MAX_ZIP_DEPTH = 3  # outer zip plus up to two levels of nesting
USER_AGENT = "telltale-downloader"
TIMEOUT_S = 120


def _basename(member_name: str) -> str:
    """Last path component of a zip member name, treating both / and \\ as separators."""
    return PurePosixPath(member_name.replace("\\", "/")).name


def list_members(archive: zipfile.ZipFile, prefix: str = "", depth: int = 1) -> list[str]:
    """Names of all file members, descending into nested zips (shown as outer.zip!inner)."""
    names = []
    for info in archive.infolist():
        if info.is_dir():
            continue
        names.append(prefix + info.filename)
        if info.filename.lower().endswith(".zip") and depth < MAX_ZIP_DEPTH:
            with zipfile.ZipFile(io.BytesIO(archive.read(info))) as inner:
                names += list_members(inner, f"{prefix}{info.filename}!", depth + 1)
    return names


def _collect(archive: zipfile.ZipFile, found: dict[str, bytes], depth: int) -> None:
    """Fill found[basename] = bytes for every expected file in the archive and nested zips."""
    for info in archive.infolist():
        if info.is_dir():
            continue
        name = _basename(info.filename)
        if name.lower().endswith(".zip"):
            if depth >= MAX_ZIP_DEPTH:
                raise ValueError(f"Zip nesting deeper than {MAX_ZIP_DEPTH} levels at {name}.")
            with zipfile.ZipFile(io.BytesIO(archive.read(info))) as inner:
                _collect(inner, found, depth + 1)
        elif name in EXPECTED_FILES:
            data = archive.read(info)
            if name in found and found[name] != data:
                raise ValueError(f"{name} appears more than once with different contents.")
            found[name] = data


def extract_expected(source: Path | IO[bytes], dest: Path) -> list[Path]:
    """Write the 12 expected files flat into dest; raise ValueError if any is missing."""
    found: dict[str, bytes] = {}
    with zipfile.ZipFile(source) as archive:
        _collect(archive, found, depth=1)
    missing = [name for name in EXPECTED_FILES if name not in found]
    if missing:
        raise ValueError(f"Archive is missing expected files: {', '.join(missing)}")
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for name in EXPECTED_FILES:
        target = dest / name
        target.write_bytes(found[name])
        written.append(target)
    return written


def download(url: str, target: Path) -> None:
    """Download to a .part file, check it is a zip, then rename; raises on any failure."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            with partial.open("wb") as out:
                shutil.copyfileobj(response, out)
        if not zipfile.is_zipfile(partial):
            raise ValueError(f"Downloaded file from {url} is not a zip archive.")
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(target)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_source(dest: Path, zip_path: Path, downloaded_now: bool) -> Path:
    """Write SOURCE.txt with provenance and SHA-256 of the zip and the FD001 files."""
    obtained = "downloaded this run" if downloaded_now else "already present (may be manual)"
    lines = [
        f"source: {DATA_URL}",
        f"landing_page: {LANDING_PAGE}",
        f"run_date_utc: {datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"zip: {obtained}",
        "license: public NASA dataset (keeps its own terms; never committed to this repo)",
        "",
        "sha256  path",
        f"{sha256_file(zip_path)}  {zip_path.name}",
    ]
    lines += [f"{sha256_file(dest / name)}  {name}" for name in FD001_FILES]
    source = dest / "SOURCE.txt"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return source


def _manual_instructions(zip_path: Path) -> str:
    return (
        f"Download it manually from {LANDING_PAGE}\n"
        f"save the zip as {zip_path}\n"
        "and run this script again (it will use the existing zip)."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download the zip")
    args = parser.parse_args(argv)
    dest = CMAPSS_RAW_DIR
    zip_path = dest / ZIP_NAME

    downloaded_now = False
    if zip_path.exists() and not args.force:
        print(f"Using existing {zip_path}.")
    else:
        print(f"Downloading {DATA_URL} ...")
        try:
            download(DATA_URL, zip_path)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            print(f"ERROR: download failed: {error}", file=sys.stderr)
            print(_manual_instructions(zip_path), file=sys.stderr)
            return 1
        downloaded_now = True

    try:
        with zipfile.ZipFile(zip_path) as archive:
            members = list_members(archive)
        print("Archive members:")
        for name in members:
            print(f"  {name}")
        written = extract_expected(zip_path, dest)
    except (zipfile.BadZipFile, ValueError) as error:
        print(f"ERROR: could not extract {zip_path}: {error}", file=sys.stderr)
        print(_manual_instructions(zip_path), file=sys.stderr)
        return 1

    source = write_source(dest, zip_path, downloaded_now)
    print(f"Done: wrote {len(written)} files to {dest}. Wrote {source}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
