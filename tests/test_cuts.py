"""Tests for the frozen validation and calibration cuts: synthetic checks, then the real files.

The real-file checks at the end FAIL (not skip) if a cuts file or its hash is missing;
only the rebuild check needs the downloaded training data and skips without it.
"""

import copy
import hashlib
import importlib.util
import json
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest

from telltale.config import CMAPSS_RAW_DIR, PROJECT_ROOT, SPLITS_DIR
from telltale.data import cuts, splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes

CREATED = date(2026, 1, 1)
FINAL_TEST = {"test_FD001.txt": "a" * 64, "RUL_FD001.txt": "b" * 64}
MANIFEST_HASH = "c" * 64


def _lifetimes() -> dict[int, int]:
    return {unit: 100 + (unit * 37 % 100) // 2 for unit in range(1, 101)}


def _manifest(seed: int = 1) -> splits.Manifest:
    return splits.build_fd001_manifest(_lifetimes(), seed, CREATED, FINAL_TEST)


UNIT = str(_manifest()["splits"]["validation"][0])  # a validation engine
FIT_UNIT = str(_manifest()["splits"]["fit"][0])


def _doc(seed: int = 5) -> cuts.CutsFile:
    manifest = _manifest()
    return cuts.build_cuts(
        manifest["splits"]["validation"], _lifetimes(), seed, CREATED, MANIFEST_HASH
    )


# --- strata and draws ---


@pytest.mark.parametrize(("lifetime", "n"), [(128, 5), (362, 5), (199, 1), (59, 5), (35, 3)])
def test_strata_partition_min_history_to_lifetime(lifetime: int, n: int) -> None:
    bounds = cuts.strata(lifetime, 30, n)
    assert len(bounds) == n
    assert bounds[0][0] == 30 and bounds[-1][1] == lifetime
    for (_, high), (low, _) in zip(bounds, bounds[1:], strict=False):
        assert low == high + 1  # consecutive, no gap, no overlap
    sizes = [high - low + 1 for low, high in bounds]
    assert min(sizes) >= 1 and max(sizes) - min(sizes) <= 1


def test_strata_by_hand() -> None:
    # 10 cycles (30..39) in 5 strata of 2.
    assert cuts.strata(39, 30, 5) == [(30, 31), (32, 33), (34, 35), (36, 37), (38, 39)]
    # 11 cycles (30..40): sizes differ by at most 1.
    assert cuts.strata(40, 30, 5) == [(30, 31), (32, 33), (34, 35), (36, 37), (38, 40)]


def test_strata_too_short() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        cuts.strata(33, 30, 5)  # 4 cycles, 5 strata
    with pytest.raises(ValueError, match="non-empty"):
        cuts.strata(100, 30, 0)


def test_draw_cycle_is_sha256_of_seed_unit_and_index() -> None:
    digest = hashlib.sha256(b"2026:7:3").digest()
    expected = 40 + int.from_bytes(digest[:8], "big") % 11
    assert cuts.draw_cycle(2026, 7, 3, 40, 50) == expected
    assert cuts.draw_cycle(2026, 7, 3, 45, 45) == 45  # one-cycle stratum


def test_engine_cuts_one_per_stratum_increasing_deterministic() -> None:
    got = cuts.engine_cuts(2026, 12, 199, 30, 5)
    assert got == cuts.engine_cuts(2026, 12, 199, 30, 5)
    assert all(a < b for a, b in zip(got, got[1:], strict=False))
    for value, (low, high) in zip(got, cuts.strata(199, 30, 5), strict=True):
        assert low <= value <= high
    assert got != cuts.engine_cuts(2027, 12, 199, 30, 5)
    assert cuts.engine_cuts(2026, 12, 199, 30, 1)[0] in range(30, 200)


# --- the builder ---


def test_build_is_deterministic_and_ignores_unit_order() -> None:
    units = list(_manifest()["splits"]["validation"])
    a = cuts.build_cuts(units, _lifetimes(), 5, CREATED, MANIFEST_HASH)
    b = cuts.build_cuts(units[::-1], _lifetimes(), 5, CREATED, MANIFEST_HASH)
    assert a == b == _doc(5)
    assert _doc(5) != _doc(6)


def test_one_engine_does_not_depend_on_the_others() -> None:
    lifetimes = _lifetimes()
    alone = cuts.build_cuts([7], lifetimes, 5, CREATED, MANIFEST_HASH)["cuts"]["validation"]["7"]
    both = cuts.build_cuts([7, 8], lifetimes, 5, CREATED, MANIFEST_HASH)["cuts"]["validation"]
    assert both["7"] == alone


def test_build_rejects_unknown_split_and_missing_lifetime() -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        cuts.build_cuts([1], _lifetimes(), 5, CREATED, MANIFEST_HASH, split="test")
    with pytest.raises(ValueError, match="No lifetime"):
        cuts.build_cuts([1, 999], _lifetimes(), 5, CREATED, MANIFEST_HASH)


def test_protocol_is_recorded() -> None:
    assert _doc()["protocol"] == {
        "rule": "stratified_uniform",
        "min_history": 30,
        "cuts_per_engine": 5,
    }


# --- the validator ---


def test_a_built_file_is_valid_and_covers_exactly_the_validation_engines() -> None:
    manifest, doc = _manifest(), _doc()
    assert cuts.validate_cuts(doc, manifest, _lifetimes(), MANIFEST_HASH) == "validation"
    points = cuts.cut_points(doc)
    assert sorted(points) == manifest["splits"]["validation"]
    assert all(len(values) == 5 for values in points.values())


def _broken(change) -> cuts.CutsFile:
    doc = copy.deepcopy(_doc())
    change(doc)
    return doc


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda d: d["cuts"]["validation"].update({FIT_UNIT: [40, 60, 80, 100, 120]}),
            "Not in that split",
        ),
        (lambda d: d["cuts"]["validation"].pop(UNIT), "Missing"),
        (lambda d: d["cuts"]["validation"].update({UNIT: [31, 32, 33]}), "expected 5 cuts"),
        (lambda d: d["cuts"]["validation"].update({UNIT: [31, 30, 90, 100, 120]}), "increasing"),
        (
            lambda d: d["cuts"]["validation"].update({UNIT: [31, 60, 90, 100, True]}),
            "whole numbers",
        ),
        (
            lambda d: d["cuts"]["validation"].update({UNIT: [5, 60, 90, 100, 120]}),
            "outside its stratum",
        ),
        (
            lambda d: d["cuts"]["validation"].update({UNIT: [31, 60, 90, 100, 999]}),
            "outside its stratum",
        ),
        (lambda d: d.update(cuts={"fit": d["cuts"]["validation"]}), "exactly one split"),
        (lambda d: d.update(cuts={}), "exactly one split"),
        (lambda d: d.update(extra=1), "keys"),
        (lambda d: d.update(version=2), "version"),
        (lambda d: d.update(seed="5"), "seed"),
        (lambda d: d.update(created="soon"), "created"),
        (lambda d: d.update(manifest_sha256="X"), "SHA-256"),
        (lambda d: d["protocol"].update(rule="uniform"), "rule"),
        (lambda d: d["protocol"].update(cuts_per_engine=0), "positive"),
        (lambda d: d["protocol"].pop("min_history"), "protocol keys"),
        (lambda d: d.update(dataset="skab"), "dataset"),
    ],
)
def test_validator_rejects(change, message: str) -> None:
    doc = _broken(change)
    with pytest.raises(ValueError, match=message):
        cuts.validate_cuts(doc, _manifest(), _lifetimes(), MANIFEST_HASH)


def test_validator_rejects_a_different_manifest_hash() -> None:
    with pytest.raises(ValueError, match="does not match the manifest"):
        cuts.validate_cuts(_doc(), _manifest(), _lifetimes(), "d" * 64)


def test_a_fit_or_calibration_engine_is_never_accepted() -> None:
    manifest = _manifest()
    for other in ("fit", "calibration"):
        doc = _doc()
        doc["cuts"]["validation"][str(manifest["splits"][other][0])] = [40, 60, 80, 100, 120]
        with pytest.raises(ValueError, match="Not in that split"):
            cuts.validate_cuts(doc, manifest)


def test_without_lifetimes_the_range_check_is_skipped() -> None:
    manifest = _manifest()
    unit = str(manifest["splits"]["validation"][0])
    doc = _doc()
    doc["cuts"]["validation"][unit] = [1, 2, 3, 4, 5]
    cuts.validate_cuts(doc, manifest)  # no lifetimes: only shape is checked
    with pytest.raises(ValueError, match="outside its stratum"):
        cuts.validate_cuts(doc, manifest, _lifetimes())


# --- calibration: one cut per engine ---


def _calibration_doc(seed: int = 5) -> cuts.CutsFile:
    return cuts.build_cuts(
        _manifest()["splits"]["calibration"],
        _lifetimes(),
        seed,
        CREATED,
        MANIFEST_HASH,
        split="calibration",
        cuts_per_engine=cuts.CALIBRATION_CUTS_PER_ENGINE,
    )


def test_calibration_has_one_cut_per_calibration_engine() -> None:
    manifest, doc, lifetimes = _manifest(), _calibration_doc(), _lifetimes()
    assert cuts.validate_cuts(doc, manifest, lifetimes, MANIFEST_HASH) == "calibration"
    points = cuts.cut_points(doc)
    assert sorted(points) == manifest["splits"]["calibration"]
    for unit, values in points.items():
        assert len(values) == 1 and 30 <= values[0] <= lifetimes[unit]
        # One stratum: the draw is uniform on the whole of min_history..lifetime.
        assert values[0] == cuts.draw_cycle(5, unit, 0, 30, lifetimes[unit])


@pytest.mark.parametrize("other", ["fit", "validation"])
def test_calibration_never_accepts_another_split(other: str) -> None:
    manifest, doc = _manifest(), _calibration_doc()
    doc["cuts"]["calibration"][str(manifest["splits"][other][0])] = [40]
    with pytest.raises(ValueError, match="Not in that split"):
        cuts.validate_cuts(doc, manifest)


def test_calibration_rejects_two_cuts_for_an_engine() -> None:
    doc = _calibration_doc()
    unit = next(iter(doc["cuts"]["calibration"]))
    doc["cuts"]["calibration"][unit] = [40, 60]
    with pytest.raises(ValueError, match="expected 1 cuts"):
        cuts.validate_cuts(doc, _manifest())


# --- writing ---


def test_write_validates_and_never_overwrites(tmp_path: Path) -> None:
    manifest, doc, path = _manifest(), _doc(), tmp_path / "cuts.json"
    cuts.write_cuts(doc, path, manifest)
    assert b"\r" not in path.read_bytes()
    assert cuts.load_cuts(path, manifest, _lifetimes(), MANIFEST_HASH) == doc
    with pytest.raises(FileExistsError):
        cuts.write_cuts(doc, path, manifest)
    broken = copy.deepcopy(doc)
    broken["cuts"]["validation"].popitem()
    with pytest.raises(ValueError, match="Missing"):
        cuts.write_cuts(broken, tmp_path / "other.json", manifest)
    assert not (tmp_path / "other.json").exists()


# --- script ---


def _load_script() -> ModuleType:
    path = PROJECT_ROOT / "scripts" / "make_cuts.py"
    spec = importlib.util.spec_from_file_location("make_cuts", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The script pointed at synthetic training data and a temporary splits folder."""
    module = _load_script()
    cmapss_dir, splits_dir = tmp_path / "cmapss", tmp_path / "splits"
    cmapss_dir.mkdir()
    splits_dir.mkdir()
    zeros = " ".join(["0"] * 24)
    rows = [
        f"{unit} {cycle} {zeros}"
        for unit, life in _lifetimes().items()
        for cycle in range(1, life + 1)
    ]
    (cmapss_dir / "train_FD001.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    splits.write_manifest(_manifest(), splits_dir / "cmapss_fd001.json")
    digest = splits.manifest_sha256(splits_dir / "cmapss_fd001.json")
    (splits_dir / "manifest_hashes.json").write_text(
        json.dumps({"cmapss_fd001.json": digest}), encoding="utf-8"
    )
    monkeypatch.setattr(module, "CMAPSS_RAW_DIR", cmapss_dir)
    monkeypatch.setattr(module, "SPLITS_DIR", splits_dir)
    return module


def test_script_writes_once_and_prints_the_hash(
    script: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.main(["--seed", "11"]) == 0
    path = script.SPLITS_DIR / "cmapss_fd001_cuts.json"
    before = path.read_bytes()
    out = capsys.readouterr().out
    assert hashlib.sha256(before).hexdigest() in out
    assert "lowest cut" in out and "cuts with true RUL above" in out
    assert json.loads(before)["seed"] == 11
    hashes = json.loads((script.SPLITS_DIR / "manifest_hashes.json").read_text(encoding="utf-8"))
    assert "cmapss_fd001_cuts.json" not in hashes  # the script never writes the hashes file

    assert script.main(["--seed", "12"]) == 1
    captured = capsys.readouterr()
    assert "already exists" in captured.err and captured.out == ""
    assert path.read_bytes() == before


def test_script_refuses_a_manifest_that_differs_from_its_recorded_hash(
    script: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    hashes = script.SPLITS_DIR / "manifest_hashes.json"
    hashes.write_text(json.dumps({"cmapss_fd001.json": "0" * 64}), encoding="utf-8")
    assert script.main(["--seed", "11"]) == 1
    assert "differs from the hash" in capsys.readouterr().err
    assert not (script.SPLITS_DIR / "cmapss_fd001_cuts.json").exists()


def test_script_writes_calibration_cuts_without_touching_validation(
    script: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    validation = script.SPLITS_DIR / cuts.CUTS_FILENAME
    path = script.SPLITS_DIR / cuts.CALIBRATION_CUTS_FILENAME
    assert script.main(["--seed", "11"]) == 0
    validation_bytes = validation.read_bytes()
    capsys.readouterr()

    assert script.main(["--seed", "11", "--split", "calibration"]) == 0
    before = path.read_bytes()
    out = capsys.readouterr().out
    assert hashlib.sha256(before).hexdigest() in out and "engines 20, cuts 20" in out
    assert list(json.loads(before)["cuts"]) == ["calibration"]
    assert json.loads(before)["protocol"]["cuts_per_engine"] == 1
    assert validation.read_bytes() == validation_bytes

    assert script.main(["--seed", "12", "--split", "calibration"]) == 1
    captured = capsys.readouterr()
    assert "already exists" in captured.err and captured.out == ""
    assert path.read_bytes() == before


# --- the real, frozen files (read-only) ---


def _real_manifest() -> splits.Manifest:
    return splits.load_manifest(SPLITS_DIR / "cmapss_fd001.json", expected_ids=None)


def _real_cuts_path() -> Path:
    path = SPLITS_DIR / cuts.CUTS_FILENAME
    assert path.exists(), f"frozen file {path.name} is missing: run scripts/make_cuts.py"
    return path


def _recorded_hashes() -> dict[str, str]:
    return json.loads((SPLITS_DIR / splits.HASHES_FILENAME).read_text(encoding="utf-8"))


def test_real_cuts_are_valid_and_cover_exactly_the_validation_engines() -> None:
    manifest = _real_manifest()
    doc = cuts.load_cuts(
        _real_cuts_path(), manifest, manifest_sha256=_recorded_hashes()["cmapss_fd001.json"]
    )
    assert sorted(cuts.cut_points(doc)) == manifest["splits"]["validation"]
    assert doc["seed"] == 2026
    assert doc["protocol"] == {
        "rule": "stratified_uniform",
        "min_history": 30,
        "cuts_per_engine": 5,
    }


def test_real_cuts_names_the_frozen_manifest() -> None:
    doc = json.loads(_real_cuts_path().read_text(encoding="utf-8"))
    actual = splits.manifest_sha256(SPLITS_DIR / "cmapss_fd001.json")
    assert doc["manifest_sha256"] == actual == _recorded_hashes()["cmapss_fd001.json"]


def test_real_cuts_rebuild_from_seed_and_training_lifetimes() -> None:
    path = _real_cuts_path()
    if not (CMAPSS_RAW_DIR / "train_FD001.txt").exists():
        pytest.skip("raw data for cmapss_fd001 is not downloaded (train_FD001.txt missing)")
    manifest = _real_manifest()
    doc = json.loads(path.read_text(encoding="utf-8"))
    train = load_cmapss("FD001", "train", CMAPSS_RAW_DIR)  # training file only
    lifetimes = {int(unit): int(life) for unit, life in engine_lifetimes(train).items()}
    rebuilt = cuts.build_cuts(
        manifest["splits"]["validation"],
        lifetimes,
        doc["seed"],
        date.fromisoformat(doc["created"]),
        doc["manifest_sha256"],
    )
    assert rebuilt == doc
    cuts.validate_cuts(doc, manifest, lifetimes)


# --- the real calibration file (read-only) ---


def _real_calibration_path() -> Path:
    path = SPLITS_DIR / cuts.CALIBRATION_CUTS_FILENAME
    assert path.exists(), (
        f"frozen file {path.name} is missing: run scripts/make_cuts.py --split calibration"
    )
    return path


def test_real_calibration_cuts_are_one_per_calibration_engine() -> None:
    manifest = _real_manifest()
    doc = cuts.load_cuts(
        _real_calibration_path(),
        manifest,
        manifest_sha256=_recorded_hashes()["cmapss_fd001.json"],
    )
    assert list(doc["cuts"]) == ["calibration"]
    assert sorted(cuts.cut_points(doc)) == manifest["splits"]["calibration"]
    assert doc["seed"] == 2026
    assert doc["protocol"] == {
        "rule": "stratified_uniform",
        "min_history": 30,
        "cuts_per_engine": 1,
    }


def test_real_calibration_cuts_rebuild_from_seed_and_training_lifetimes() -> None:
    path = _real_calibration_path()
    if not (CMAPSS_RAW_DIR / "train_FD001.txt").exists():
        pytest.skip("raw data for cmapss_fd001 is not downloaded (train_FD001.txt missing)")
    manifest = _real_manifest()
    doc = json.loads(path.read_text(encoding="utf-8"))
    train = load_cmapss("FD001", "train", CMAPSS_RAW_DIR)  # training file only
    lifetimes = {int(unit): int(life) for unit, life in engine_lifetimes(train).items()}
    rebuilt = cuts.build_cuts(
        manifest["splits"]["calibration"],
        lifetimes,
        doc["seed"],
        date.fromisoformat(doc["created"]),
        doc["manifest_sha256"],
        split="calibration",
        cuts_per_engine=cuts.CALIBRATION_CUTS_PER_ENGINE,
    )
    assert rebuilt == doc
    cuts.validate_cuts(doc, manifest, lifetimes)
