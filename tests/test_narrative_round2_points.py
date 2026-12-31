"""The fresh round-2 points: draw rules, checks against round 1, the file and its hash."""

import json
import random
from datetime import date

import pytest

from telltale.config import SPLITS_DIR
from telltale.data import splits
from telltale.data.cuts import MIN_HISTORY, strata
from telltale.narrative import round2_points as r2
from telltale.narrative.points import Point

HASH = "a" * 64


def make_alarms(seed: int = 1, n_runs: int = 30) -> list[int]:
    """Alarm positions in n_runs runs of varying length, separated by gaps."""
    rng = random.Random(seed)
    positions, at = [], 100
    for _ in range(n_runs):
        length = rng.randint(1, 9)
        positions += list(range(at, at + length))
        at += length + rng.randint(2, 20)
    return positions


ALARMS = {"valve1/0": make_alarms(1), "valve2/2": make_alarms(2, 12), "other/10": make_alarms(3)}
OLD_ALARMS = {
    "valve1/0": [ALARMS["valve1/0"][0], ALARMS["valve1/0"][40]],
    "valve2/2": [ALARMS["valve2/2"][5]],
}
LIFETIMES = {21: 137, 22: 199, 23: 362}
OLD_CUTS = {21: [40, 61, 82, 103, 124], 22: [35, 70, 105, 140, 175], 23: [50, 120, 200, 280, 350]}


def test_runs_are_maximal_stretches_of_consecutive_positions():
    assert r2.alarm_runs([5, 3, 4, 9, 10, 20, 4]) == [(3, 5), (9, 10), (20, 20)]
    assert r2.alarm_runs([]) == []


def test_free_runs_drop_runs_holding_an_avoided_position():
    runs = [(3, 5), (9, 10), (20, 20)]
    assert r2.free_runs(runs, [4, 20]) == [(9, 10)]
    assert r2.free_runs(runs, []) == runs


def test_one_alarm_per_chosen_free_run_at_most_ten_per_file():
    for file_id, old in OLD_ALARMS.items():
        chosen, counts = r2.draw_file_alarms(file_id, ALARMS[file_id], old)
        runs = r2.alarm_runs(ALARMS[file_id])
        free = r2.free_runs(runs, old)
        assert len(chosen) == min(10, len(free)) == counts["chosen"]
        in_run = [next(r for r in free if r[0] <= p <= r[1]) for p in chosen]
        assert len(set(in_run)) == len(chosen)  # one per run
        assert chosen == sorted(chosen)
        assert not set(chosen) & set(old)


def test_a_file_with_fewer_than_ten_free_runs_gives_fewer_and_says_so():
    chosen, counts = r2.draw_file_alarms("f", [1, 2, 10, 11, 30], [], per_file=10)
    assert len(chosen) == 3 == counts["free_runs"] == counts["chosen"]


def test_the_development_file_is_never_drawn_from():
    out, _ = r2.draw_alarms(ALARMS, OLD_ALARMS)
    assert "other/10" not in out
    with pytest.raises(ValueError, match="development file"):
        r2.draw_alarms(ALARMS, {**OLD_ALARMS, "other/10": [1]})


def test_a_file_without_alarms_given_is_refused():
    with pytest.raises(ValueError, match="No alarms"):
        r2.draw_alarms({"valve1/0": ALARMS["valve1/0"]}, OLD_ALARMS)


def test_the_alarm_draw_is_deterministic_and_ignores_input_order():
    first, _ = r2.draw_alarms(ALARMS, OLD_ALARMS)
    shuffled = {f: random.Random(9).sample(v, len(v)) for f, v in reversed(list(ALARMS.items()))}
    again, _ = r2.draw_alarms(shuffled, dict(reversed(list(OLD_ALARMS.items()))))
    assert first == again
    other_seed, _ = r2.draw_alarms(ALARMS, OLD_ALARMS, seed=7)
    assert other_seed != first


def test_the_rul_draw_gives_five_increasing_cuts_in_their_strata_far_from_old_cuts():
    cuts, sizes = r2.draw_rul_cuts(LIFETIMES, OLD_CUTS)
    assert set(cuts) == set(OLD_CUTS)
    for unit, values in cuts.items():
        assert len(values) == 5 and values == sorted(set(values))
        for value, (low, high) in zip(values, strata(LIFETIMES[unit], MIN_HISTORY, 5), strict=True):
            assert low <= value <= high
        assert all(abs(v - o) >= r2.MIN_DISTANCE for v in values for o in OLD_CUTS[unit])
        assert all(n > 0 for n in sizes[unit])


def test_the_rul_draw_is_deterministic_and_depends_on_the_seed():
    assert r2.draw_rul_cuts(LIFETIMES, OLD_CUTS) == r2.draw_rul_cuts(
        LIFETIMES, dict(reversed(list(OLD_CUTS.items())))
    )
    assert (
        r2.draw_rul_cuts(LIFETIMES, OLD_CUTS, seed=1)[0] != r2.draw_rul_cuts(LIFETIMES, OLD_CUTS)[0]
    )


def test_a_stratum_with_no_allowed_cycle_raises_and_names_the_engine():
    # lifetime 40: strata of 2 cycles; old cuts every 2 cycles leave no cycle 10 away.
    with pytest.raises(ValueError, match="Engine 5: stratum 0"):
        r2.draw_rul_cuts({5: 40}, {5: [31, 33, 35, 37, 39]})


def make_doc():
    cuts, _ = r2.draw_rul_cuts(LIFETIMES, OLD_CUTS)
    anomaly, _ = r2.draw_alarms(ALARMS, OLD_ALARMS)
    return r2.build_document(cuts, anomaly, OLD_ALARMS, {"a.json": HASH}, date(2026, 12, 29))


def test_a_built_document_passes_every_check_against_round_1():
    doc = make_doc()
    r2.check_against_round1(doc, OLD_CUTS, OLD_ALARMS, LIFETIMES, ALARMS)
    points = r2.points_of(doc)
    assert len(points) == 15 + sum(len(v) for v in doc["anomaly"].values())
    assert points[0] == Point("rul", "21", doc["rul"]["21"][0])
    assert [p.kind for p in points] == ["rul"] * 15 + ["anomaly"] * (len(points) - 15)


def test_a_cut_too_close_to_a_round_1_cut_is_refused():
    doc = make_doc()
    doc["rul"]["21"][0] = OLD_CUTS[21][0] + 3
    with pytest.raises(ValueError, match="within 7"):
        r2.check_against_round1(doc, OLD_CUTS, OLD_ALARMS)


def test_a_fresh_alarm_in_a_round_1_run_is_refused():
    doc = make_doc()
    old = OLD_ALARMS["valve1/0"][0]
    run = next((a, b) for a, b in r2.alarm_runs(ALARMS["valve1/0"]) if a <= old <= b)
    doc["anomaly"]["valve1/0"] = sorted(
        {*doc["anomaly"]["valve1/0"][:-1], run[0] if run[0] != old else run[1]}
    )
    with pytest.raises(ValueError, match="round-1"):
        r2.check_against_round1(doc, OLD_CUTS, OLD_ALARMS, LIFETIMES, ALARMS)


def test_two_fresh_alarms_in_one_run_are_refused():
    doc = make_doc()
    old_runs = {
        next(r for r in r2.alarm_runs(ALARMS["valve2/2"]) if r[0] <= o <= r[1])
        for o in OLD_ALARMS["valve2/2"]
    }
    long_runs = [r for r in r2.alarm_runs(ALARMS["valve2/2"]) if r[1] > r[0] and r not in old_runs]
    a, b = long_runs[0]
    doc["anomaly"]["valve2/2"] = [a, b]
    with pytest.raises(ValueError, match="share one run"):
        r2.check_against_round1(doc, OLD_CUTS, OLD_ALARMS, LIFETIMES, ALARMS)


def test_a_position_that_is_not_an_alarm_is_refused():
    doc = make_doc()
    doc["anomaly"]["valve1/0"] = [0]
    with pytest.raises(ValueError, match="not an alarm"):
        r2.check_against_round1(doc, OLD_CUTS, OLD_ALARMS, LIFETIMES, ALARMS)


def test_the_validator_refuses_a_malformed_document():
    good = make_doc()
    for mutate, message in [
        (lambda d: d.pop("rul"), "keys"),
        (lambda d: d.update(version=2), "version"),
        (lambda d: d["protocol"].update(min_distance=5), "protocol"),
        (lambda d: d["inputs_sha256"].update(x="short"), "SHA-256"),
        (lambda d: d["rul"].update({"21": [40, 41]}), "expected 5"),
        (lambda d: d["rul"].update({"21": [90, 80, 70, 60, 50]}), "increasing"),
        (
            lambda d: (
                d["anomaly"].update({"other/10": [1]}),
                d["round1_alarms_avoided"].update({"other/10": [2]}),
            ),
            "development file",
        ),
    ]:
        doc = json.loads(json.dumps(good))
        mutate(doc)
        with pytest.raises(ValueError, match=message):
            r2.validate_document(doc)


def test_the_script_has_two_modes_and_writes_nothing_by_default():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "propose_round2_points.py"
    spec = importlib.util.spec_from_file_location("propose_round2_points", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit) as stop:
        module.main([])  # neither flag: argparse refuses before anything is read
    assert stop.value.code == 2
    with pytest.raises(SystemExit):
        module.main(["--dry-run", "--write"])


# --- the committed file (these skip until Ganesh has committed it) -----------------------------

COMMITTED = SPLITS_DIR / r2.FILENAME


def real_source():
    """The validation source; skips (never fails) without built models or raw data."""
    from telltale.config import CMAPSS_RAW_DIR, CONFIGS_DIR, MODELS_DIR, SKAB_RAW_DIR
    from telltale.data import skab_source
    from telltale.narrative.inputs import ValidationSource
    from telltale.serving import manifest as manifest_module

    problems = manifest_module.verify_manifest(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR)
    if problems:
        pytest.skip(f"built models are absent or do not match their manifest: {problems[0]}")
    if not (CMAPSS_RAW_DIR / "train_FD001.txt").exists():
        pytest.skip("raw data for cmapss_fd001 is not downloaded (train_FD001.txt missing)")
    if not (SKAB_RAW_DIR / skab_source.DOWNLOAD_RECORD).exists():
        pytest.skip("raw SKAB data is not downloaded")
    return ValidationSource(MODELS_DIR, CONFIGS_DIR, SPLITS_DIR, CMAPSS_RAW_DIR, SKAB_RAW_DIR)


@pytest.mark.skipif(not COMMITTED.exists(), reason="narrative_round2_points.json not committed yet")
def test_the_committed_file_is_valid_and_its_hash_is_recorded():
    doc = r2.read_points(COMMITTED)
    assert len(r2.points_of(doc)) == 140
    recorded = json.loads((SPLITS_DIR / splits.HASHES_FILENAME).read_text(encoding="utf-8"))
    assert recorded.get(r2.FILENAME) == splits.manifest_sha256(COMMITTED)


@pytest.mark.skipif(not COMMITTED.exists(), reason="narrative_round2_points.json not committed yet")
def test_the_committed_file_keeps_the_rules_against_round_1_with_the_real_source():
    source = real_source()
    _, evaluation = source.points()
    old_cuts = {
        int(p.group): list(source.cuts[int(p.group)]) for p in evaluation if p.kind == "rul"
    }
    old_alarms: dict[str, list[int]] = {}
    for p in evaluation:
        if p.kind == "anomaly":
            old_alarms.setdefault(p.group, []).append(p.position)
    r2.check_against_round1(
        r2.read_points(COMMITTED), old_cuts, old_alarms, source.lifetimes, source.alarm_positions
    )


def write_points_and_hashes(tmp_path, tamper=False):
    points = tmp_path / r2.FILENAME
    points.write_text(json.dumps(make_doc(), indent=2), encoding="utf-8")
    import hashlib

    digest = hashlib.sha256(points.read_bytes()).hexdigest()
    hashes = tmp_path / splits.HASHES_FILENAME
    hashes.write_text(json.dumps({r2.FILENAME: ("0" * 64 if tamper else digest)}), encoding="utf-8")
    return points, hashes


def test_points_problem_is_none_for_the_recorded_file(tmp_path):
    points, hashes = write_points_and_hashes(tmp_path)
    assert r2.points_problem(points, hashes) is None


def test_points_problem_names_a_missing_file_a_wrong_hash_and_an_unreadable_hashes_file(tmp_path):
    assert "does not exist" in r2.points_problem(tmp_path / "none.json", tmp_path / "h.json")
    points, hashes = write_points_and_hashes(tmp_path, tamper=True)
    assert "does not match" in r2.points_problem(points, hashes)
    hashes.write_text("not json", encoding="utf-8")
    assert "cannot read" in r2.points_problem(points, hashes)
    assert "cannot read" in r2.points_problem(points, tmp_path / "absent.json")


def test_points_problem_refuses_an_invalid_document(tmp_path):
    points, hashes = write_points_and_hashes(tmp_path)
    points.write_text(json.dumps({"rul": {}}), encoding="utf-8")
    assert "cannot read" in r2.points_problem(points, hashes)


def test_tight_strata_lists_the_smallest_first_and_breaks_ties_by_engine_then_stratum():
    sizes = {57: [9, 2, 11, 12, 30], 3: [9, 20, 9, 40, 50], 5: [30, 9, 40, 50, 60]}
    assert r2.tight_strata(sizes) == [(57, 1, 2), (3, 0, 9), (3, 2, 9)]
    assert r2.tight_strata(sizes, n=1) == [(57, 1, 2)]
