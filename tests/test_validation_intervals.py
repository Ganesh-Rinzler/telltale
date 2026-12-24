"""The validation-only interval report: format, guards, optional MLflow check, no test data.

Hand-made numbers and random engines only. No project data, no real report, no real MLflow store.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import telltale.data.final_test as final_test
from telltale.data.skab_source import sha256_file
from telltale.eval.interval_metrics import interval_metrics
from telltale.eval.tracking import GitState, tracked_run
from telltale.rul import conformal
from telltale.rul import validation_intervals as vi
from telltale.rul.gbm_config import read_gbm_config

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
SCRIPT = ROOT / "scripts" / "eval_rul_validation_intervals.py"
MODULE = ROOT / "src" / "telltale" / "rul" / "validation_intervals.py"

TRUE = np.array([20.0, 50.0, 80.0, 150.0])
OBSERVED = np.array([200, 120, 80, 40])
CQR_BOUNDS = (np.array([10.0, 60.0, 60.0, 100.0]), np.array([30.0, 90.0, 100.0, 160.0]))
SPLIT_BOUNDS = (np.array([0.0, 20.0, 40.0, 100.0]), np.array([40.0, 80.0, 120.0, 200.0]))


# --- the report ---


def _report() -> str:
    intervals = {conformal.CQR: CQR_BOUNDS, conformal.SPLIT: SPLIT_BOUNDS}
    return vi.format_report(["- header line"], intervals, TRUE, OBSERVED)


def test_report_is_labelled_validation_only_and_has_both_methods() -> None:
    text = _report()
    assert text.splitlines()[0].endswith("VALIDATION ONLY")
    assert "- header line" in text
    assert "## Intervals: CQR (chosen)" in text and "## Intervals: split conformal" in text
    assert "not a held-out result" in text


def test_report_numbers_equal_interval_metrics() -> None:
    text = _report()
    for lower, upper in (CQR_BOUNDS, SPLIT_BOUNDS):
        m = interval_metrics(lower, upper, TRUE)
        row = f"| all | {m.n} | {m.coverage:.1%} | {m.mean_width:.2f} | {m.interval_score:.2f} |"
        assert row in text


def test_save_is_exclusive_and_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "reports" / "r.md"
    vi.save_report_exclusive("first", path)
    with pytest.raises(FileExistsError):
        vi.save_report_exclusive("second", path)
    assert path.read_text(encoding="utf-8") == "first\n"


# --- guards, before anything is read ---


def _forbid_reading(monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("something was read before the guard refused")

    monkeypatch.setattr(vi, "verified_hashes", refuse)
    monkeypatch.setattr(vi, "load_cmapss", refuse)


def test_a_dirty_tree_refuses_to_write_before_anything_is_read(tmp_path, monkeypatch) -> None:
    _forbid_reading(monkeypatch)
    monkeypatch.setattr(vi, "git_state", lambda: GitState("abc", True))
    with pytest.raises(vi.Refused, match="not clean"):
        vi.run(False, tmp_path / "r.md")


def test_an_existing_report_refuses_before_anything_is_read(tmp_path, monkeypatch) -> None:
    _forbid_reading(monkeypatch)
    monkeypatch.setattr(vi, "git_state", lambda: GitState("abc", False))
    (tmp_path / "r.md").write_text("old", encoding="utf-8")
    with pytest.raises(vi.Refused, match="already exists"):
        vi.run(False, tmp_path / "r.md")
    assert (tmp_path / "r.md").read_text(encoding="utf-8") == "old"


# --- the optional MLflow cross-check ---

GBM_PARAMS = {"cap": "200", "k": 50, "learning_rate": 0.1, "max_leaf_nodes": 31}
SELECTION_FILES = [CONFIGS / "rul_baselines.json", CONFIGS / "rul_gbm.json"]
INTERVAL_FILES = [*SELECTION_FILES, CONFIGS / "rul_intervals.json"]
CQR_METRICS = {"coverage": 0.92, "mean_width": 80.0, "interval_score": 115.0}


def _cross_check(store: Path, rmse: float = 25.0, metrics=CQR_METRICS) -> vi.CrossCheck:
    return vi.mlflow_cross_check(
        rmse, metrics, GBM_PARAMS, SELECTION_FILES, INTERVAL_FILES, 19.0, store
    )


def _log(store: Path, experiment: str, params: dict, files: list[Path], metrics: dict) -> None:
    with tracked_run(experiment, "validation", params, config_files=files, store_dir=store) as run:
        run.log_metrics(metrics)


def test_a_missing_store_does_not_stop_the_check_and_is_not_created(tmp_path: Path) -> None:
    store = tmp_path / "mlruns"
    result = _cross_check(store)
    assert not result.ran and not result.agrees
    assert result.lines[0].startswith("not run")
    assert not store.exists()


def test_a_store_without_records_is_reported_not_raised(tmp_path: Path) -> None:
    store = tmp_path / "mlruns"
    _log(store, "other-experiment", {}, [], {"x": 1.0})
    result = _cross_check(store)
    assert result.ran and not result.agrees
    assert all(line.startswith("no usable record") for line in result.lines)


def test_matching_records_agree_and_changed_numbers_differ(tmp_path: Path) -> None:
    store = tmp_path / "mlruns"
    _log(store, "fd001-gbm", GBM_PARAMS, SELECTION_FILES, {"rmse": 25.0})
    _log(
        store,
        "fd001-intervals",
        {"method": conformal.CQR},
        INTERVAL_FILES,
        {**CQR_METRICS, "conformal_q": 19.0},
    )
    result = _cross_check(store)
    assert result.agrees and len(result.lines) == 2
    changed = _cross_check(store, rmse=26.0, metrics={**CQR_METRICS, "coverage": 0.5})
    assert changed.ran and not changed.agrees
    assert sum(line.startswith("DIFFERS") for line in changed.lines) == 2


# --- no test data ---


def _parse(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", [MODULE, SCRIPT])
def test_the_code_has_no_path_to_test_data(path: Path) -> None:
    tree = _parse(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "telltale.data.final_test"
            assert not (
                node.module == "telltale.data" and any(a.name == "final_test" for a in node.names)
            )
        if isinstance(node, ast.Import):
            assert all(a.name != "telltale.data.final_test" for a in node.names)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value != "test"
            assert "test_FD" not in node.value and "RUL_" not in node.value
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", getattr(node.func, "attr", None))
            if name == "load_cmapss":
                assert isinstance(node.args[1], ast.Constant) and node.args[1].value == "train"


def _script():
    spec = importlib.util.spec_from_file_location("eval_rul_validation_intervals", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _engines(columns: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    raw = [f"setting_{i}" for i in (1, 2, 3)] + [f"sensor_{i}" for i in range(1, 22)]
    rows = []
    for unit in range(1, 101):
        life = 60
        data = {n: rng.normal(size=life) if n in columns else np.ones(life) for n in raw}
        data.update(unit=unit, cycle=np.arange(1, life + 1), rul=np.arange(life - 1, -1, -1))
        rows.append(pd.DataFrame(data))
    return pd.concat(rows, ignore_index=True)


def _wire(monkeypatch, tmp_path: Path, dirty: bool = False) -> dict:
    """Replace what needs real data with synthetic stand-ins; keep every real check that can run."""
    frame = _engines(read_gbm_config(CONFIGS / "rul_gbm.json").kept_columns)
    seen: dict = {"loads": [], "logged": []}

    def fake_load(subset, split, root):
        seen["loads"].append((subset, split))
        return frame

    def fake_cuts(path, manifest, lifetimes, manifest_sha):
        if "calibration" in Path(path).name:
            return {
                "cuts": {"calibration": {str(u): [40] for u in manifest["splits"]["calibration"]}}
            }
        return {
            "cuts": {"validation": {str(u): [30, 45] for u in manifest["splits"]["validation"]}}
        }

    def fail_if_called(*args, **kwargs):
        raise AssertionError("the test entry point was called")

    monkeypatch.setattr(vi, "git_state", lambda: GitState("abc123", dirty))
    monkeypatch.setattr(vi, "load_cmapss", fake_load)
    monkeypatch.setattr(vi.cuts_module, "load_cuts", fake_cuts)
    monkeypatch.setattr(vi.conformal, "check_calibration_cuts", lambda doc: [])
    monkeypatch.setattr(vi.fe, "check_features", lambda *args: [])
    monkeypatch.setattr(vi.coverage_eval, "check_quantiles", lambda *args: [])
    monkeypatch.setattr(vi, "log_runs", lambda *args: seen["logged"].append(args[0]))
    monkeypatch.setattr(final_test, "load_final_test", fail_if_called)
    return seen


def test_the_run_loads_only_the_training_file(tmp_path, monkeypatch) -> None:
    seen = _wire(monkeypatch, tmp_path)
    vi.run(True, tmp_path / "r.md", tmp_path / "mlruns")
    assert seen["loads"] == [("FD001", "train")]


# --- the whole run on random engines ---


def test_the_run_on_synthetic_engines_writes_a_labelled_report_once(tmp_path, monkeypatch) -> None:
    seen = _wire(monkeypatch, tmp_path)
    path = tmp_path / "reports" / "r.md"
    vi.run(False, path, tmp_path / "mlruns")
    text = path.read_text(encoding="utf-8")
    assert "VALIDATION ONLY" in text and "git commit: abc123; git_dirty: false" in text
    assert sha256_file(CONFIGS / "rul_intervals.json") in text
    assert sha256_file(CONFIGS / "rul_gbm.json") in text
    assert "MLflow cross-check (optional): not run" in text
    assert "none is read from MLflow" in text
    assert "| all | 40 |" in text  # 20 validation engines x 2 cuts
    assert list(seen["logged"][0]) == [conformal.CQR, conformal.SPLIT]
    with pytest.raises(vi.Refused, match="already exists"):
        vi.run(False, path, tmp_path / "mlruns")
    assert path.read_text(encoding="utf-8") == text


def test_print_only_writes_and_logs_nothing_and_needs_no_clean_tree(tmp_path, monkeypatch) -> None:
    seen = _wire(monkeypatch, tmp_path, dirty=True)
    path = tmp_path / "r.md"
    text = vi.run(True, path, tmp_path / "mlruns")
    assert "git_dirty: true" in text
    assert not path.exists() and seen["logged"] == [] and not (tmp_path / "mlruns").exists()


def test_the_script_refuses_with_exit_code_1(tmp_path, monkeypatch, capsys) -> None:
    _wire(monkeypatch, tmp_path, dirty=True)
    monkeypatch.setattr(vi, "REPORT_PATH", tmp_path / "r.md")
    monkeypatch.setattr(vi.fe, "check_features", lambda *args: ["off"])
    assert _script().main(["--print"]) == 1
    assert "REFUSED" in capsys.readouterr().out
