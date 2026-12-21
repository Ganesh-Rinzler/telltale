"""Lower-bound rule metrics, report and checks, on hand-made numbers only."""

from __future__ import annotations

import importlib.util
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from telltale.data.skab_source import sha256_file
from telltale.eval.tracking import config_hashes, tracked_run
from telltale.rul import lower_bound as lb
from telltale.rul.conformal import CQR, QUANTILES, quantile_model_params
from telltale.rul.gbm_config import read_gbm_config
from telltale.rul.interval_config import read_intervals_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

TRUE = [20.0, 50.0, 80.0, 150.0]
ESTIMATE = [30.0, 50.0, 67.0, 124.0]  # late by 10, exact, early by 13, early by 26
OBSERVED = [200, 120, 80, 40]


def test_late_early_and_exact_points() -> None:
    m = lb.decision_metrics(ESTIMATE, TRUE)
    assert (m.n, m.n_late, m.n_early) == (4, 1, 2)  # the exact point is neither
    assert (m.late_mean, m.late_max, m.wasted_mean) == (10.0, 10.0, 19.5)


def test_nasa_total_and_top_point_share_by_hand() -> None:
    costs = [math.e - 1, 0.0, math.e - 1, math.e**2 - 1]
    m = lb.decision_metrics(ESTIMATE, TRUE)
    assert m.nasa_total == pytest.approx(sum(costs))
    assert m.nasa_mean == pytest.approx(sum(costs) / 4)
    assert m.top_point_share == pytest.approx(max(costs) / sum(costs))


def test_no_late_points_gives_none() -> None:
    m = lb.decision_metrics([1.0, 2.0], [3.0, 4.0])
    assert (m.n_late, m.late_mean, m.late_max) == (0, None, None)


def test_bands_cover_every_point_once_and_empty_bands_are_none() -> None:
    rows = dict(lb.breakdown(ESTIMATE, TRUE, OBSERVED))
    for prefix in ("true RUL", "cycles observed"):
        assert sum(m.n for k, m in rows.items() if k.startswith(prefix) and m) == 4
    one = dict(lb.breakdown([5.0], [10.0], [40]))
    assert one["true RUL over 100"] is None


def _report() -> str:
    estimates = {lb.POINT: ESTIMATE, lb.BOUND: [10.0, 40.0, 90.0, 100.0]}
    return lb.format_report(["header"], estimates, TRUE, OBSERVED)


def test_report_is_deterministic_labelled_and_counts_bound_above_point() -> None:
    text = _report()
    assert text == _report()
    assert "VALIDATION" in text
    assert "above the point prediction: 1." in text
    assert "| all | A: point prediction | 4 |" in text


def test_empty_band_prints_dashes() -> None:
    estimates = {lb.POINT: [5.0], lb.BOUND: [4.0]}
    text = lb.format_report([], estimates, [10.0], [40])
    assert "| true RUL over 100 | B: CQR lower bound | 0 | - | - | - | - |" in text


def test_run_metrics_names_and_skips_undefined() -> None:
    metrics = lb.run_metrics([1.0], [3.0], [40])
    assert metrics["n_early"] == 1.0
    assert metrics["cycles_observed_1_to_60.wasted_mean"] == 2.0
    assert "late_max" not in metrics


def test_save_report_writes_then_compares(tmp_path: Path) -> None:
    path = tmp_path / "r.md"
    assert lb.save_report("a\n", path).startswith("Wrote")
    assert "matches" in lb.save_report("a\n", path)
    assert "DIFFERS" in lb.save_report("b\n", path)
    assert path.read_text(encoding="utf-8") == "a\n"
    lb.save_report("b\n", path, force=True)
    assert path.read_text(encoding="utf-8") == "b\n"


def _configs():
    """The committed configs (settings only) and hashes that agree with them."""
    intervals = read_intervals_config(CONFIGS / "rul_intervals.json")
    gbm = read_gbm_config(CONFIGS / "rul_gbm.json")
    shared = quantile_model_params(QUANTILES[0])
    del shared["quantile"]
    names = ("manifest", "cuts", "calibration_cuts", "baselines_config", "gbm_config")
    hashes = {name: getattr(intervals, f"{name}_sha256") for name in names}
    return intervals, gbm, hashes


def test_intervals_config_check() -> None:
    intervals, gbm, hashes = _configs()
    version = intervals.sklearn_version
    assert lb.check_intervals_config(intervals, gbm, hashes, version) == []
    assert lb.check_intervals_config(intervals, gbm, {**hashes, "gbm_config": "x"}, version)
    assert lb.check_intervals_config(intervals, gbm, hashes, "0.0")
    other = replace(intervals, chosen_method="split_conformal")
    assert lb.check_intervals_config(other, gbm, hashes, version)


def test_interval_reproduction_check() -> None:
    logged = {"coverage": 0.9, "mean_width": 10.0, "interval_score": 20.0}
    assert lb.check_interval_reproduction(logged, logged) == []
    assert len(lb.check_interval_reproduction({**logged, "coverage": 0.89}, logged)) == 1


def _log_cqr(store: Path, config: Path, q: float, width: float = 10.0) -> None:
    metrics = {"coverage": 0.9, "mean_width": width, "interval_score": 20.0, "conformal_q": q}
    with tracked_run(
        lb.INTERVALS_EXPERIMENT,
        "validation",
        {"method": CQR},
        config_files=[config],
        store_dir=store,
    ) as run:
        run.log_metrics(metrics)


def test_recorded_intervals_needs_matching_hashes_q_and_agreement(tmp_path: Path) -> None:
    config = tmp_path / "rul_intervals.json"
    config.write_text("{}\n", encoding="utf-8")
    store = tmp_path / "store"
    now = config_hashes([config])
    with pytest.raises(lb.IntervalRecordError, match="not in the store"):
        lb.recorded_intervals(now, 1.0, store)
    _log_cqr(store, config, 1.0)
    values, runs = lb.recorded_intervals(now, 1.0, store)
    assert values["mean_width"] == 10.0 and len(runs) == 1
    with pytest.raises(lb.IntervalRecordError, match="conformal_q"):
        lb.recorded_intervals(now, 2.0, store)
    with pytest.raises(lb.IntervalRecordError, match="no finished"):
        lb.recorded_intervals({key: "other" for key in now}, 1.0, store)
    _log_cqr(store, config, 1.0, width=11.0)
    with pytest.raises(lb.IntervalRecordError, match="disagrees"):
        lb.recorded_intervals(now, 1.0, store)


def test_script_wiring_on_synthetic_engines(tmp_path: Path, monkeypatch, capsys) -> None:
    """The whole script on random engines: no project data, no MLflow store, no real report."""
    script = load_script()
    rng = np.random.default_rng(0)
    columns = read_gbm_config(CONFIGS / "rul_gbm.json").kept_columns
    rows = []
    for unit in range(1, 101):
        life = 60
        raw = [f"setting_{i}" for i in (1, 2, 3)] + [f"sensor_{i}" for i in range(1, 22)]
        # Columns the model drops are constant, as in the drop rule.
        data = {n: rng.normal(size=life) if n in columns else np.ones(life) for n in raw}
        data.update(unit=unit, cycle=np.arange(1, life + 1), rul=np.arange(life - 1, -1, -1))
        rows.append(pd.DataFrame(data))
    frame = pd.concat(rows, ignore_index=True)
    seen: dict[str, list] = {"rules": [], "units": []}

    def fake_cuts(path, manifest, lifetimes, manifest_sha):
        units = manifest["splits"]["validation"]
        seen["units"] = sorted(lifetimes)
        return {"cuts": {"validation": {str(u): [30, 45] for u in units}}}

    monkeypatch.setattr(script, "load_cmapss", lambda *args: frame)
    monkeypatch.setattr(script.cuts_module, "load_cuts", fake_cuts)
    monkeypatch.setattr(script.fe, "check_features", lambda *args: [])
    monkeypatch.setattr(script.fe, "selection_rmse", lambda *args: (1.0, "gbm-run-id"))
    monkeypatch.setattr(script.fe, "check_reproduction", lambda *args: [])
    monkeypatch.setattr(script.lower_bound, "recorded_intervals", lambda *a: ({}, ["run-id"]))
    monkeypatch.setattr(script.lower_bound, "check_interval_reproduction", lambda *a: [])
    monkeypatch.setattr(script.lower_bound, "log_rule", lambda rule, *a: seen["rules"].append(rule))
    monkeypatch.setattr(script, "REPORT_PATH", tmp_path / "report.md")

    assert script.main([]) == 0
    assert seen["rules"] == [lb.POINT, lb.BOUND]
    assert len(seen["units"]) == 80  # fit and validation only: no calibration engine
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert sha256_file(CONFIGS / "rul_intervals.json") in report
    assert "| all | B: CQR lower bound | 40 |" in report
    assert script.main([]) == 0
    assert "matches it" in capsys.readouterr().out

    monkeypatch.setattr(script.lower_bound, "check_interval_reproduction", lambda *a: ["off"])
    (tmp_path / "report.md").unlink()
    assert script.main([]) == 1
    assert not (tmp_path / "report.md").exists()


def load_script():
    path = CONFIGS.parent / "scripts" / "eval_rul_lower_bound.py"
    spec = importlib.util.spec_from_file_location("eval_rul_lower_bound", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
