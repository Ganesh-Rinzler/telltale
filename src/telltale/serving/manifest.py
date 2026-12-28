"""The manifest of a model folder: which files, built from which configs, on which library.

scripts/build_models.py writes it after every reproduction check has passed. The API recomputes
every hash at startup and refuses to start on any difference, and loads a pickle only after its
hash matched. The manifest sits next to the artifacts, so this guards against a stale, swapped or
hand-edited file, not against someone who can rewrite the whole folder.

A model version is the first VERSION_LENGTH hex characters of the SHA-256 of the recorded hashes
of everything one model family depends on (its artifacts, configs and frozen split files), in a
fixed order. Change any of them and the version changes.
"""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import sklearn

from telltale.data.skab_source import sha256_file

MANIFEST_NAME = "manifest.json"
FORMAT = 1
VERSION_LENGTH = 16
RUL, ANOMALY = "rul", "anomaly"

# Per model family: artifact files (in the model folder), config files (in configs/) and frozen
# split files (in data/splits/) that the family depends on.
FAMILIES: dict[str, dict[str, tuple[str, ...]]] = {
    RUL: {
        "artifacts": (
            "rul_point.joblib",
            "rul_quantile_low.joblib",
            "rul_quantile_high.joblib",
            "rul_spec.joblib",
        ),
        "configs": ("rul_baselines.json", "rul_gbm.json", "rul_intervals.json"),
        "splits": (
            "cmapss_fd001.json",
            "cmapss_fd001_cuts.json",
            "cmapss_fd001_calibration_cuts.json",
        ),
    },
    ANOMALY: {
        "artifacts": ("iforest.joblib", "deviation_ranges.json"),
        "configs": ("iforest.json",),
        "splits": ("skab.json",),
    },
}
GROUPS = ("artifacts", "configs", "splits")


def model_version(hashes: Mapping[str, Mapping[str, str]]) -> str:
    """Version of one family from its recorded hashes: {group: {file name: sha256}}."""
    ordered = [[group, sorted(hashes[group].items())] for group in GROUPS]
    digest = hashlib.sha256(json.dumps(ordered).encode("utf-8")).hexdigest()
    return digest[:VERSION_LENGTH]


def _folders(models_dir: Path, configs_dir: Path, splits_dir: Path) -> dict[str, Path]:
    return {"artifacts": models_dir, "configs": configs_dir, "splits": splits_dir}


def build_manifest(
    models_dir: Path,
    configs_dir: Path,
    splits_dir: Path,
    git_commit: str,
    git_dirty: bool,
) -> dict[str, Any]:
    """Hash every file of every family as it stands now. Raises if one is missing."""
    folders = _folders(models_dir, configs_dir, splits_dir)
    families: dict[str, Any] = {}
    for family, files in FAMILIES.items():
        hashes = {
            group: {name: sha256_file(folders[group] / name) for name in files[group]}
            for group in GROUPS
        }
        families[family] = {**hashes, "version": model_version(hashes)}
    return {
        "format": FORMAT,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "families": families,
    }


def write_manifest(manifest: Mapping[str, Any], models_dir: Path) -> None:
    text = json.dumps(manifest, indent=2) + "\n"
    (Path(models_dir) / MANIFEST_NAME).write_text(text, encoding="utf-8", newline="\n")


def read_manifest(models_dir: Path) -> dict[str, Any]:
    """The manifest, or ValueError if it is missing or not shaped as built here."""
    path = Path(models_dir) / MANIFEST_NAME
    if not path.is_file():
        raise ValueError(f"{path} is missing; run scripts/build_models.py.")
    data = json.loads(path.read_text(encoding="utf-8"))
    families = data.get("families") if isinstance(data, dict) else None
    if (
        data.get("format") != FORMAT
        or not isinstance(families, dict)
        or set(families) != set(FAMILIES)
    ):
        raise ValueError(
            f"{path} is not a format {FORMAT} manifest with families {sorted(FAMILIES)}."
        )
    return data


def verify_manifest(models_dir: Path, configs_dir: Path, splits_dir: Path) -> list[str]:
    """Every way the folder, configs and split files differ from the manifest; empty if none."""
    try:
        manifest = read_manifest(models_dir)
    except (ValueError, json.JSONDecodeError) as error:
        return [str(error)]
    problems = []
    if manifest.get("sklearn_version") != sklearn.__version__:
        problems.append(
            f"scikit-learn is {sklearn.__version__} but the models were built with "
            f"{manifest.get('sklearn_version')}"
        )
    folders = _folders(Path(models_dir), Path(configs_dir), Path(splits_dir))
    for family, files in FAMILIES.items():
        recorded = manifest["families"][family]
        for group in GROUPS:
            expected = recorded.get(group)
            if not isinstance(expected, dict) or set(expected) != set(files[group]):
                problems.append(f"{family}: manifest lists the wrong {group} files")
                continue
            for name, digest in expected.items():
                path = folders[group] / name
                if not path.is_file():
                    problems.append(f"{family}: {group[:-1]} file {name} is missing")
                elif sha256_file(path) != digest:
                    problems.append(f"{family}: {group[:-1]} file {name} differs from the manifest")
        if not problems and recorded.get("version") != model_version(recorded):
            problems.append(f"{family}: the recorded version does not match the recorded hashes")
    return problems
