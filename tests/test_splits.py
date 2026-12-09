"""Tests for split building, validation and scripts/make_splits.py, on synthetic ids only."""

import copy
import hashlib
import importlib.util
import json
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest

from telltale.config import PROJECT_ROOT
from telltale.data import splits

CREATED = date(2026, 1, 1)
ANOMALY_FREE = "anomaly-free/anomaly-free"
FINAL_TEST = {"test_FD001.txt": "a" * 64, "RUL_FD001.txt": "b" * 64}


def _skab_ids() -> list[str]:
    ids = [ANOMALY_FREE]
    ids += [f"valve1/{i}" for i in range(16)]
    ids += [f"valve2/{i}" for i in range(4)]
    ids += [f"other/{i}" for i in range(1, 15)]
    return ids


def _lifetimes() -> dict[int, int]:
    """100 units with scrambled, partly tied lifetimes (each value shared by two engines)."""
    return {unit: 100 + (unit * 37 % 100) // 2 for unit in range(1, 101)}


def _skab_manifest(seed: int = 1) -> splits.Manifest:
    return splits.build_skab_manifest(_skab_ids(), seed, CREATED)


def _fd001_manifest(seed: int = 1) -> splits.Manifest:
    return splits.build_fd001_manifest(_lifetimes(), seed, CREATED, FINAL_TEST)


def _all_ids(manifest: splits.Manifest) -> list:
    return [item for members in manifest["splits"].values() for item in members]


# --- builders ---


def test_seeded_order_ignores_input_order() -> None:
    ids = _skab_ids()
    assert splits.seeded_order(ids, 3) == splits.seeded_order(ids[::-1], 3)
    assert splits.seeded_order(ids, 3) != splits.seeded_order(ids, 4)


def test_seeded_order_is_sha256_of_seed_and_id() -> None:
    expected = sorted(range(10), key=lambda i: hashlib.sha256(f"7:{i}".encode()).hexdigest())
    assert splits.seeded_order(range(10), 7) == expected


@pytest.mark.parametrize("build", [_skab_manifest, _fd001_manifest])
def test_same_seed_same_manifest_and_different_seeds_differ(build) -> None:
    assert build(5) == build(5)
    assert build(5)["splits"] != build(6)["splits"]


def test_builders_ignore_input_order() -> None:
    assert splits.build_skab_manifest(_skab_ids()[::-1], 1, CREATED) == _skab_manifest()
    reversed_lifetimes = dict(reversed(list(_lifetimes().items())))
    rebuilt = splits.build_fd001_manifest(reversed_lifetimes, 1, CREATED, FINAL_TEST)
    assert rebuilt == _fd001_manifest()


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_skab_counts_per_folder_and_anomaly_free_in_train(seed: int) -> None:
    assigned = _skab_manifest(seed)["splits"]
    for folder, counts in {"valve1": (10, 3, 3), "valve2": (2, 1, 1), "other": (8, 3, 3)}.items():
        found = tuple(
            sum(i.startswith(f"{folder}/") for i in assigned[name])
            for name in ("train", "validation", "test")
        )
        assert found == counts
    assert ANOMALY_FREE in assigned["train"]
    assert [len(assigned[n]) for n in ("train", "validation", "test")] == [21, 7, 7]
    assert sorted(_all_ids(_skab_manifest(seed))) == sorted(_skab_ids())


def test_skab_wrong_folder_count_fails() -> None:
    with pytest.raises(ValueError, match="per folder"):
        splits.build_skab_manifest(_skab_ids()[:-1], 1, CREATED)


def test_skab_missing_anomaly_free_fails() -> None:
    with pytest.raises(ValueError, match="must include"):
        splits.build_skab_manifest(_skab_ids()[1:], 1, CREATED)


def test_fd001_bands_are_consecutive_in_lifetime_with_ties_by_unit() -> None:
    lifetimes = _lifetimes()
    bands = splits.fd001_bands(lifetimes)
    assert [len(band) for band in bands] == [5] * 20
    flat = [(lifetimes[unit], unit) for band in bands for unit in band]
    assert flat == sorted(flat)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_fd001_each_band_gives_3_1_1(seed: int) -> None:
    manifest = _fd001_manifest(seed)
    assigned = manifest["splits"]
    assert [len(assigned[n]) for n in ("fit", "validation", "calibration")] == [60, 20, 20]
    assert sorted(_all_ids(manifest)) == list(range(1, 101))
    for band in splits.fd001_bands(_lifetimes()):
        counts = [len(set(band) & set(assigned[n])) for n in ("fit", "validation", "calibration")]
        assert counts == [3, 1, 1]
    assert manifest["final_test"] == FINAL_TEST


def test_fd001_wrong_engine_count_fails() -> None:
    lifetimes = _lifetimes()
    del lifetimes[1]
    with pytest.raises(ValueError, match="Expected 100"):
        splits.build_fd001_manifest(lifetimes, 1, CREATED, FINAL_TEST)


def test_read_source_hashes(tmp_path: Path) -> None:
    source = tmp_path / "SOURCE.txt"
    source.write_text(
        f"source: x\n\nsha256  path\n{'a' * 64}  test_FD001.txt\n{'b' * 64}  RUL_FD001.txt\n",
        encoding="utf-8",
    )
    assert splits.read_source_hashes(source, splits.FD001_TEST_FILES) == FINAL_TEST
    with pytest.raises(ValueError, match="no SHA-256"):
        splits.read_source_hashes(source, ["train_FD001.txt"])


# --- validator ---


def test_built_manifests_validate_against_their_listing() -> None:
    splits.validate_manifest(_skab_manifest(), _skab_ids())
    splits.validate_manifest(_fd001_manifest(), range(1, 101))


def _break(manifest: splits.Manifest, change) -> splits.Manifest:
    broken = copy.deepcopy(manifest)
    change(broken)
    return broken


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m["splits"]["test"].append(m["splits"]["train"][1]), "more than once"),
        (lambda m: m["splits"]["train"].append(m["splits"]["train"][1]), "more than once"),
        (lambda m: m["splits"]["test"].pop(), "Missing"),
        (lambda m: m["splits"]["test"].append("valve1/99"), "Unknown"),
        (lambda m: m["splits"]["test"].append(3), "wrong type"),
        (lambda m: m["splits"].pop("test"), "splits must be exactly"),
        (lambda m: m.pop("seed"), "keys"),
        (lambda m: m.update(extra=1), "keys"),
        (lambda m: m.update(seed="1"), "seed"),
        (lambda m: m.update(version=2), "version"),
        (lambda m: m.update(created="today"), "created"),
        (lambda m: m.update(dataset="nab"), "Unknown dataset"),
        (lambda m: m["protocol"].update(unscored_prefix_rows=0), "protocol"),
        (
            lambda m: m["splits"]["test"].append(m["splits"]["train"].pop()),
            "must hold",
        ),
        (
            lambda m: m["splits"]["test"].append(m["splits"]["train"].pop(0)),
            "must be in train",
        ),
    ],
)
def test_validator_rejects_broken_skab_manifest(change, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        splits.validate_manifest(_break(_skab_manifest(), change), _skab_ids())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m["splits"]["calibration"].append(m["splits"]["fit"][0]), "more than once"),
        (lambda m: m["splits"]["fit"].append(m["splits"]["calibration"].pop()), "must hold"),
        (lambda m: m["splits"]["fit"].__setitem__(0, "7"), "wrong type"),
        (lambda m: m["protocol"].update(band_size=4), "protocol"),
        (lambda m: m.pop("final_test"), "keys"),
        (lambda m: m["final_test"].pop("RUL_FD001.txt"), "final_test"),
        (lambda m: m["final_test"].update({"test_FD001.txt": "abc"}), "SHA-256"),
    ],
)
def test_validator_rejects_broken_fd001_manifest(change, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        splits.validate_manifest(_break(_fd001_manifest(), change))


def test_swap_inside_a_folder_still_validates_but_changes_the_hash(tmp_path: Path) -> None:
    """Validation checks form, not history: only the hash notices this change."""
    original = _skab_manifest()
    swapped = copy.deepcopy(original)
    train = next(i for i in swapped["splits"]["train"] if i.startswith("valve1/"))
    test = next(i for i in swapped["splits"]["test"] if i.startswith("valve1/"))
    swapped["splits"]["train"][swapped["splits"]["train"].index(train)] = test
    swapped["splits"]["test"][swapped["splits"]["test"].index(test)] = train

    splits.write_manifest(original, tmp_path / "a.json")
    splits.write_manifest(swapped, tmp_path / "b.json")
    splits.validate_manifest(swapped, _skab_ids())
    assert splits.manifest_sha256(tmp_path / "a.json") != splits.manifest_sha256(
        tmp_path / "b.json"
    )


# --- reading and writing ---


def test_write_load_and_split_ids(tmp_path: Path) -> None:
    path = tmp_path / "skab.json"
    manifest = _skab_manifest()
    splits.write_manifest(manifest, path)
    assert b"\r\n" not in path.read_bytes()
    loaded = splits.load_manifest(path, _skab_ids())
    assert loaded == manifest
    train = splits.split_ids(loaded, "train")
    train.clear()
    assert len(splits.split_ids(loaded, "train")) == 21
    with pytest.raises(ValueError, match="Unknown split"):
        splits.split_ids(loaded, "fit")


def test_write_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "skab.json"
    splits.write_manifest(_skab_manifest(1), path)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        splits.write_manifest(_skab_manifest(2), path)
    assert path.read_bytes() == before


# --- script ---


def _load_script() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "make_splits.py"
    spec = importlib.util.spec_from_file_location("make_splits", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The script pointed at synthetic data and a temporary splits folder."""
    module = _load_script()
    skab_dir = tmp_path / "skab"
    for file_id in _skab_ids():
        target = skab_dir / f"{file_id}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")  # the SKAB split must not read contents

    cmapss_dir = tmp_path / "cmapss"
    cmapss_dir.mkdir()
    zeros = " ".join(["0"] * 24)
    rows = [
        f"{unit} {cycle} {zeros}"
        for unit, life in _lifetimes().items()
        for cycle in range(1, life + 1)
    ]
    (cmapss_dir / "train_FD001.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    # No test or RUL file on purpose: the script must work from SOURCE.txt alone.
    source = "".join(f"{digest}  {name}\n" for name, digest in FINAL_TEST.items())
    (cmapss_dir / "SOURCE.txt").write_text(source, encoding="utf-8")

    (tmp_path / "splits").mkdir()
    monkeypatch.setattr(module, "SKAB_RAW_DIR", skab_dir)
    monkeypatch.setattr(module, "CMAPSS_RAW_DIR", cmapss_dir)
    monkeypatch.setattr(module, "SPLITS_DIR", tmp_path / "splits")
    return module


@pytest.mark.parametrize("dataset", ["skab", "cmapss_fd001"])
def test_script_writes_once_and_prints_the_hash(
    script: ModuleType, dataset: str, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = ["--dataset", dataset, "--seed", "11"]
    assert script.main(arguments) == 0
    path = script.SPLITS_DIR / f"{dataset}.json"
    before = path.read_bytes()
    assert json.loads(before)["seed"] == 11
    assert hashlib.sha256(before).hexdigest() in capsys.readouterr().out
    assert not (script.SPLITS_DIR / "manifest_hashes.json").exists()

    assert script.main(["--dataset", dataset, "--seed", "12"]) == 1
    captured = capsys.readouterr()
    assert "already exists" in captured.err
    assert captured.out == ""
    assert path.read_bytes() == before
