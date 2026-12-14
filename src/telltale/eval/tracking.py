"""Start MLflow runs that always record what code and which frozen split they used.

tracked_run is the only way the project starts a run. Before creating anything it checks the
split name, the final-test rule, and that every frozen file in data/splits/ still has the
SHA-256 recorded in manifest_hashes.json. Every run then carries:
- tags: git_commit, git_dirty, split, final_test;
- params: manifest_sha256.<file> for each frozen file, skab_source_commit (the SKAB data
  version), config_sha256.<file> for each config file the caller passes (the settings the run
  used or compared against, as they stood when the run started), and the caller's params.
Metrics are logged by the caller through the yielded handle.

Store: a local SQLite database, mlruns/mlflow.db, with artifacts in mlruns/artifacts/ (both
gitignored). MLflow 3.18 refuses its plain-file store by default, so SQLite is used.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

from telltale.config import MLRUNS_DIR, PROJECT_ROOT, SPLITS_DIR
from telltale.data.skab_source import SOURCE_FILENAME, sha256_file
from telltale.data.splits import FD001_SPLITS, HASHES_FILENAME, SKAB_SPLITS

TEST_SPLIT = "test"
KNOWN_SPLITS: frozenset[str] = frozenset(SKAB_SPLITS) | frozenset(FD001_SPLITS)
_RESERVED_PREFIXES = ("manifest_sha256.", "config_sha256.")
_CONFIG_PREFIX = "config_sha256."
_RESERVED_PARAMS = frozenset({"skab_source_commit"})


@dataclass(frozen=True)
class GitState:
    commit: str
    dirty: bool


def git_state(repo: Path = PROJECT_ROOT) -> GitState:
    """Current commit and whether the working tree has changes (untracked files included)."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()

    return GitState(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))


def verified_hashes(splits_dir: Path = SPLITS_DIR) -> dict[str, str]:
    """Recorded SHA-256 of each frozen file; raise if any file is missing or has changed."""
    recorded = json.loads((splits_dir / HASHES_FILENAME).read_text(encoding="utf-8"))
    for name, digest in recorded.items():
        path = splits_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Frozen file {name} is missing from {splits_dir}.")
        if sha256_file(path) != digest:
            raise ValueError(f"Frozen file {name} differs from its recorded SHA-256.")
    return dict(recorded)


def store_uri(store_dir: Path = MLRUNS_DIR) -> str:
    """SQLite tracking URI for a store folder."""
    return f"sqlite:///{(Path(store_dir) / 'mlflow.db').resolve().as_posix()}"


def _check_split(split: str, final_test: bool) -> None:
    if split not in KNOWN_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(KNOWN_SPLITS)}.")
    if split == TEST_SPLIT and not final_test:
        raise PermissionError("Runs on the test split need final_test=True (final scoring only).")
    if final_test and split != TEST_SPLIT:
        raise ValueError(f"final_test=True is only for the test split, not {split!r}.")


def _check_params(params: Mapping[str, Any]) -> None:
    clashes = sorted(
        key for key in params if key in _RESERVED_PARAMS or key.startswith(_RESERVED_PREFIXES)
    )
    if clashes:
        raise ValueError(f"Params {clashes} are reserved for provenance.")


def config_hashes(paths: Sequence[Path]) -> dict[str, str]:
    """SHA-256 of each config file, keyed config_sha256.<file name>.

    Raises if a file is missing or two files share a name, so a run never records a hash for a
    config that was not read.
    """
    hashes: dict[str, str] = {}
    for path in map(Path, paths):
        if not path.is_file():
            raise FileNotFoundError(f"Config file {path} does not exist.")
        key = f"{_CONFIG_PREFIX}{path.name}"
        if key in hashes:
            raise ValueError(f"Two config files are named {path.name}; hashes are keyed by name.")
        hashes[key] = sha256_file(path)
    return hashes


def _experiment_id(client: MlflowClient, name: str, store_dir: Path) -> str:
    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        return experiment.experiment_id
    artifacts = (Path(store_dir) / "artifacts").resolve().as_uri()
    return client.create_experiment(name, artifact_location=artifacts)


@dataclass(frozen=True)
class TrackedRun:
    """Handle to an open run."""

    client: MlflowClient
    run_id: str

    def log_metrics(self, metrics: Mapping[str, float], step: int = 0) -> None:
        now = int(time.time() * 1000)
        batch = [Metric(key, float(value), now, step) for key, value in metrics.items()]
        self.client.log_batch(self.run_id, metrics=batch)

    def log_params(self, params: Mapping[str, Any]) -> None:
        _check_params(params)
        batch = [Param(key, str(value)) for key, value in params.items()]
        self.client.log_batch(self.run_id, params=batch)


@contextmanager
def tracked_run(
    experiment: str,
    split: str,
    params: Mapping[str, Any] | None = None,
    *,
    final_test: bool = False,
    config_files: Sequence[Path] = (),
    store_dir: Path = MLRUNS_DIR,
    splits_dir: Path = SPLITS_DIR,
) -> Iterator[TrackedRun]:
    """Open a run with provenance logged; mark it FINISHED, or FAILED if the body raises.

    Refuses, before creating any run, if the split is unknown, if split is "test" without
    final_test=True (or final_test=True with another split), if a frozen file has changed, if a
    config file is missing, or if final_test=True and the git tree is dirty.
    """
    params = dict(params or {})
    _check_split(split, final_test)
    _check_params(params)
    hashes = verified_hashes(splits_dir)
    configs = config_hashes(config_files)
    git = git_state()
    if final_test and git.dirty:
        raise PermissionError("Final-test runs need a clean git tree: commit the code first.")
    source = json.loads((splits_dir / SOURCE_FILENAME).read_text(encoding="utf-8"))

    Path(store_dir).mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=store_uri(store_dir))
    run = client.create_run(_experiment_id(client, experiment, store_dir))
    run_id = run.info.run_id
    tags = {
        "git_commit": git.commit,
        "git_dirty": str(git.dirty).lower(),
        "split": split,
        "final_test": str(final_test).lower(),
    }
    provenance = {f"manifest_sha256.{name}": digest for name, digest in hashes.items()}
    provenance.update(configs)
    provenance["skab_source_commit"] = source["commit"]
    client.log_batch(
        run_id,
        params=[Param(key, str(value)) for key, value in {**provenance, **params}.items()],
        tags=[RunTag(key, value) for key, value in tags.items()],
    )

    try:
        yield TrackedRun(client, run_id)
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
