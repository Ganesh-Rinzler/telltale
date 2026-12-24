"""Stage 3 verdict, report and script wiring, on hand-made numbers and synthetic engines only."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from telltale.eval.tracking import GitState
from telltale.rul import coverage_eval as ce
from telltale.rul import lower_bound as lb
from telltale.rul.conformal import CQR, SPLIT
from telltale.rul.gbm_config import read_gbm_config
from telltale.rul.interval_config import read_intervals_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("covered", "passed"), [(79, False), (80, True), (97, True), (98, False), (100, False)]
)
def test_verdict_ends_are_included(covered: int, passed: bool) -> None:
    true = np.full(100, 50.0)
    upper = np.where(np.arange(100) < covered, 50.0, 49.0)  # a bound equal to the truth covers
    verdict = ce.exit_verdict(np.zeros(100), upper, true)
    assert (verdict.covered, verdict.passed) == (covered, passed)


def test_miss_counts_by_band_by_hand() -> None:
    rows = ce.interval_rows(
        lower=[30.0, 0.0, 0.0], upper=[40.0, 100.0, 100.0], true=[20, 50, 150], observed=[40] * 3
    )
    assert rows[2].startswith("| all | 3 | 33.3% |") and rows[2].endswith("| 1 | 1 |")
    assert "| true RUL 61 to 100 | 0 | - | - | - | 0 | 0 |" in rows


def test_report_says_second_use_and_takes_the_verdict_from_cqr() -> None:
    true = [20.0, 50.0]
    intervals = {CQR: ([0.0, 0.0], [30.0, 40.0]), SPLIT: ([0.0, 0.0], [99.0, 99.0])}
    estimates = {lb.POINT: [25.0, 45.0], lb.BOUND: [0.0, 0.0]}
    text = ce.format_report("T", ["h"], intervals, estimates, true, [40, 40])
    assert text.startswith("# T (second use of the test set)")
    assert text.endswith("STAGE 3 EXIT: FAIL")  # CQR covers 1 of 2; split covers both
    assert "Late and early" in text


def test_quantile_check() -> None:
    config = read_intervals_config(ROOT / "configs" / "rul_intervals.json")
    assert ce.check_quantiles(config.split_q, config.cqr_q, config) == []
    assert len(ce.check_quantiles(config.split_q + 1, config.cqr_q, config)) == 1


# --- the script, end to end on synthetic engines ---


def _engines(units: range, life: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    kept = read_gbm_config(ROOT / "configs" / "rul_gbm.json").kept_columns
    raw = [f"setting_{i}" for i in (1, 2, 3)] + [f"sensor_{i}" for i in range(1, 22)]
    frames = []
    for unit in units:
        data = {n: rng.normal(size=life) if n in kept else np.ones(life) for n in raw}
        data.update(unit=unit, cycle=np.arange(1, life + 1), rul=np.arange(life - 1, -1, -1))
        frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def script(tmp_path: Path, monkeypatch):
    path = ROOT / "scripts" / "final_eval_coverage_fd001.py"
    spec = importlib.util.spec_from_file_location("final_eval_coverage_fd001", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    train = _engines(range(1, 101), 60, 0)
    seen = {"test_loads": 0, "logged": 0}

    def fake_cuts(cuts_path, manifest, lifetimes, manifest_sha):
        split = "calibration" if "calibration" in cuts_path.name else "validation"
        cycles = [40] if split == "calibration" else [30, 45]
        return {
            "protocol": {"cuts_per_engine": len(cycles)},
            "cuts": {split: {str(u): cycles for u in manifest["splits"][split]}},
        }

    def fake_test():
        seen["test_loads"] += 1
        return _engines(range(1, 101), 40, 1)

    def fake_log(*args):
        seen["logged"] += 1

    stubs = {
        "git_state": lambda: GitState("abc", False),
        "load_cmapss": lambda *args: train,
        "load_final_test": fake_test,
        "REPORT_PATH": tmp_path / "report.md",
    }
    for name, value in stubs.items():
        monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(module.cuts_module, "load_cuts", fake_cuts)
    monkeypatch.setattr(module.fe, "check_features", lambda *a: [])
    monkeypatch.setattr(module.fe, "selection_rmse", lambda *a: (1.0, "gbm-run"))
    monkeypatch.setattr(module.fe, "check_reproduction", lambda *a: [])
    monkeypatch.setattr(module.lower_bound, "recorded_intervals", lambda *a: ({}, ["run"]))
    monkeypatch.setattr(module.lower_bound, "check_interval_reproduction", lambda *a: [])
    monkeypatch.setattr(module.coverage_eval, "check_quantiles", lambda *a: [])
    monkeypatch.setattr(module.coverage_eval, "log_run", fake_log)
    module.seen = seen
    return module


def test_script_runs_once_and_writes_the_report(script) -> None:
    assert script.main([]) == 0
    text = script.REPORT_PATH.read_text(encoding="utf-8")
    assert "second use of the test set" in text and "STAGE 3 EXIT: " in text
    assert "| all | 100 |" in text
    assert script.seen == {"test_loads": 1, "logged": 1}
    assert script.main([]) == 1  # the report exists
    assert script.seen["test_loads"] == 1


def test_rehearsal_loads_no_test_file_and_writes_nothing(script, capsys) -> None:
    assert script.main(["--rehearse"]) == 0
    assert "REHEARSAL" in capsys.readouterr().out
    assert script.seen == {"test_loads": 0, "logged": 0}
    assert not script.REPORT_PATH.exists()


@pytest.mark.parametrize("failure", ["dirty", "quantiles", "reproduction", "config"])
def test_a_failed_check_never_loads_the_test_set(script, monkeypatch, failure: str) -> None:
    if failure == "dirty":
        monkeypatch.setattr(script, "git_state", lambda: GitState("abc", True))
    elif failure == "quantiles":
        monkeypatch.setattr(script.coverage_eval, "check_quantiles", lambda *a: ["off"])
    elif failure == "reproduction":
        monkeypatch.setattr(script.lower_bound, "check_interval_reproduction", lambda *a: ["x"])
    else:
        real = script.read_intervals_config
        monkeypatch.setattr(
            script, "read_intervals_config", lambda p: replace(real(p), gbm_config_sha256="0")
        )
    assert script.main([]) == 1
    assert script.seen == {"test_loads": 0, "logged": 0}
    assert not script.REPORT_PATH.exists()
