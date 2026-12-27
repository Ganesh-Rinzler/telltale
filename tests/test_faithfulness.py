"""Faithfulness rule, point selection, report and the guards (synthetic; no real data)."""

from __future__ import annotations

import ast
import contextlib
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import make_recording

from telltale.anomaly.prepare import prepare_files
from telltale.eval.tracking import GitState
from telltale.explain import faithfulness as fa
from telltale.explain import faithfulness_inputs as fi
from telltale.explain import faithfulness_report as fr
from telltale.explain.anomaly_inputs import AnomalyData
from telltale.explain.rul_shap import RulExplainer
from telltale.rul.features import transform

ROOT = Path(__file__).resolve().parents[1]
MODULES = [
    ROOT / "src/telltale/explain/faithfulness.py",
    ROOT / "src/telltale/explain/faithfulness_inputs.py",
    ROOT / "src/telltale/explain/faithfulness_report.py",
    ROOT / "scripts/eval_faithfulness.py",
]


def _linear(n=40, p=10, seed=0, important=3):
    """A linear model where the first `important` of p columns carry nearly all the weight."""
    rng = np.random.default_rng(seed)
    w = np.full(p, 0.01)
    w[:important] = [50.0, 40.0, 30.0][:important]
    x = rng.normal(size=(n, p))
    ref = np.zeros(p)
    # contributions of a linear model against the reference point: w * (x - ref), exactly additive
    return (lambda a: a @ w), x, w * (x - ref), ref, w


# --- the definitions ---


def test_linear_model_effects_equal_the_summed_contributions():
    predict, x, c, ref, _ = _linear(p=30)
    result = fa.evaluate(predict, x, c, ref, fa.column_units([f"c{i}" for i in range(30)]))
    top = np.argsort(-np.abs(c), axis=1, kind="stable")[:, :3]
    expected = np.abs(np.take_along_axis(c, top, 1).sum(axis=1))
    assert result.mean_top_effect == pytest.approx(expected.mean())
    assert result.per_point["delta_top"] == pytest.approx(np.take_along_axis(c, top, 1).sum(1))
    assert result.direction == 1.0  # delta equals the summed contribution, same sign
    assert result.win_share > 0.9 and result.ratio > fa.RATIO_MIN  # 3 of 30 columns matter
    assert result.control_ratio < result.ratio  # the bottom-3 columns matter far less


def test_a_model_that_ignores_its_input_has_no_usable_point():
    _, x, c, ref, _ = _linear()
    result = fa.evaluate(lambda a: np.zeros(len(a)), x, c, ref, fa.column_units(list("abcdefghij")))
    assert np.isnan(result.ratio) and result.n_ratio_excluded == len(x)
    assert result.direction == 0.0 and result.n_direction_zero == len(x)
    assert result.win_share == 0.0  # 0 > 0 is false (strict)
    assert not fa.verdict(result.ratio, result.win_share, result.direction).h41


def test_point_ratio_zero_denominator_rules():
    ratio = fa._point_ratio(np.array([2.0, 3.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 4.0]))
    assert ratio[0] == 2.0 and np.isposinf(ratio[1])
    assert np.isnan(ratio[2]) and ratio[3] == 0.0
    assert fa._median(np.array([np.inf, 1.0, np.nan, 5.0])) == 5.0  # nan left out, inf counts


def test_verdict_boundaries_are_inclusive_and_unrounded():
    assert fa.verdict(3.0, 0.75, 0.75).exit_faithfulness
    assert not fa.verdict(2.999, 0.9, 0.9).h41
    assert not fa.verdict(4.0, 0.7499, 0.9).h41
    only_h41 = fa.verdict(4.0, 0.8, 0.7499)
    assert only_h41.h41 and not only_h41.exit_faithfulness
    assert not fa.verdict(float("nan"), 1.0, 1.0).h41


def test_same_seed_same_result_other_seed_differs():
    predict, x, c, ref, _ = _linear()
    units = fa.column_units(list("abcdefghij"))
    a = fa.evaluate(predict, x, c, ref, units)
    b = fa.evaluate(predict, x, c, ref, units)
    other = fa.evaluate(predict, x, c, ref, units, seed=1)
    assert a.ratio == b.ratio and a.mean_random_effect == b.mean_random_effect
    assert other.mean_random_effect != a.mean_random_effect


def test_replacements_touch_only_the_chosen_columns_and_draws_have_size_k():
    _, x, c, _, _ = _linear(n=6)
    ref = x.max(axis=0) + 10.0  # every replaced column differs from x
    calls = []

    def spy(a):
        calls.append(np.array(a))
        return a.sum(axis=1)

    fa.evaluate(spy, x, c, ref, fa.column_units(list("abcdefghij")), draws=7)
    base, top, bottom, rand = calls
    assert np.array_equal(base, x)
    top_cols = np.argsort(-np.abs(c), axis=1, kind="stable")[:, :3]
    for i in range(len(x)):
        changed = np.flatnonzero(top[i] != x[i])
        assert sorted(changed) == sorted(top_cols[i])
        assert (bottom[i] != x[i]).sum() == 3
    assert rand.shape[0] == len(x) * 7
    assert ((rand != np.repeat(x, 7, axis=0)).sum(axis=1) == 3).all()  # without replacement


def test_sensor_units_replace_all_columns_of_a_sensor():
    names = ["s1__last", "s1__mean", "s2__last", "s2__mean"]
    units = fa.group_units(names, lambda n: n.split("__")[0])
    assert units.names == ["s1", "s2"]
    assert [c.tolist() for c in units.columns] == [[0, 1], [2, 3]]


def test_bootstrap_resamples_whole_groups_and_is_seeded():
    predict, x, c, ref, _ = _linear(n=40)
    result = fa.evaluate(predict, x, c, ref, fa.column_units(list("abcdefghij")))
    groups = np.repeat(np.arange(8), 5)
    a = fa.bootstrap(result, groups, resamples=200)
    assert a == fa.bootstrap(result, groups, resamples=200)
    assert a["ratio"][0] <= result.ratio <= a["ratio"][1] or np.isinf(a["ratio"][1])
    with pytest.raises(ValueError):
        fa.bootstrap(result, groups[:-1])


def test_bad_shapes_and_k_are_refused():
    predict, x, c, ref, _ = _linear()
    units = fa.column_units(list("abcdefghij"))
    with pytest.raises(ValueError):
        fa.evaluate(predict, x, c[:, :5], ref, units)
    with pytest.raises(ValueError):
        fa.evaluate(predict, x, c, ref, units, k=11)


# --- the anomaly point selection ---


def test_selection_uses_scores_and_threshold_only_and_is_seeded():
    assert list(inspect.signature(fa.select_alarm_points).parameters) == [
        "scores",
        "threshold",
        "per_file",
        "seed",
    ]
    rng = np.random.default_rng(1)
    scores = {"b": rng.uniform(size=300), "a": rng.uniform(size=300), "c": np.zeros(50)}
    chosen = fa.select_alarm_points(scores, 0.5)
    again = fa.select_alarm_points(dict(reversed(list(scores.items()))), 0.5)
    assert list(chosen) == ["a", "b", "c"]
    assert all(np.array_equal(chosen[k], again[k]) for k in chosen)
    for file_id, positions in chosen.items():
        assert len(positions) <= 25 and (np.diff(positions) > 0).all()
        assert (scores[file_id][positions] >= 0.5).all()
    assert len(chosen["c"]) == 0
    assert fa.select_alarm_points({"x": np.array([0.5, 0.4, 0.6])}, 0.5)["x"].tolist() == [0, 2]


# --- the synthetic world: inputs, ordering, report, guards ---


@pytest.fixture
def anomaly_data(world):
    frames = {
        f"x/{i}": make_recording(300, seed=i).assign(anomaly=0, changepoint=0) for i in range(3)
    }
    floor = pd.Series(world.iforest.std_floor)
    train = prepare_files(frames, world.iforest.window_rows, floor)
    burst = {
        "v/0": make_recording(260, seed=50, shift_from=150).assign(anomaly=0, changepoint=0),
        "v/1": make_recording(260, seed=51, shift_from=170).assign(anomaly=0, changepoint=0),
    }
    for frame in burst.values():
        frame.iloc[150:200, frame.columns.get_loc("anomaly")] = 1
    validation = prepare_files(burst, world.iforest.window_rows, floor)
    return AnomalyData(world.forest, world.iforest, train, validation)


def test_alarms_are_selected_before_the_explainer_is_built(world, anomaly_data, monkeypatch):
    events = []
    real = fi.AnomalyExplainer

    class Spy(real):
        def __init__(self, *args, **kwargs):
            events.append("explainer")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(fi, "load_anomaly_data", lambda *a, **k: anomaly_data)
    monkeypatch.setattr(fi, "AnomalyExplainer", Spy)
    inp = fi.load_anomaly_input(
        Path("m"), Path("c"), Path("s"), Path("r"), lambda sel, n: events.append("selected")
    )
    assert events == ["selected", "explainer"]
    assert len(inp.x) == sum(len(p) for p in inp.selection.values()) > 0
    assert inp.contributions.shape == inp.x.shape and len(inp.labels) == len(inp.x)
    results = fr.evaluate_input(inp)
    assert set(results) >= {"primary", "verdict", "bootstrap", "sensor", "k1", "k5"}
    assert results["primary"].n_points == len(inp.x)
    text = "\n".join(fr.anomaly_extras(inp))
    assert "before any SHAP value was computed" in text and "deviation view" in text


def _rul_input(world):
    x = transform(world.frame, world.bundle.spec, 10).iloc[::9]
    contributions = RulExplainer(world.bundle.point).explain(x).contributions.to_numpy()
    cols = list(x.columns)
    return fi.FaithfulnessInput(
        predict=lambda a: world.bundle.point.predict(pd.DataFrame(a, columns=cols)),
        x=x,
        contributions=contributions,
        reference=transform(world.frame, world.bundle.spec, 10).median().to_numpy(),
        groups=np.asarray(x.index.get_level_values("unit")),
        sensor_of_column=lambda n: n.rsplit("__", 1)[0],
    )


def _patch_run(monkeypatch, world, anomaly_data, tmp_path, dirty=False):
    monkeypatch.setattr(fr, "git_state", lambda: GitState("abc123", dirty))
    monkeypatch.setattr(fr, "verified_hashes", lambda *a, **k: {})
    monkeypatch.setattr(fr, "load_rul_input", lambda *a, **k: _rul_input(world))
    monkeypatch.setattr(fi, "load_anomaly_data", lambda *a, **k: anomaly_data)
    monkeypatch.setattr(fr.splits, "manifest_sha256", lambda p: "0" * 64)
    monkeypatch.setattr(fr, "tracked_run", lambda *a, **k: contextlib.nullcontext(_NoLog()))
    return {
        "report_path": tmp_path / "r.md",
        "models_dir": world.models_dir,
        "configs_dir": world.configs_dir,
        "splits_dir": world.splits_dir,
    }


class _NoLog:
    def log_metrics(self, metrics):
        self.metrics = metrics


def test_print_only_writes_nothing_and_the_report_is_labelled(
    world, anomaly_data, tmp_path, monkeypatch
):
    paths = _patch_run(monkeypatch, world, anomaly_data, tmp_path, dirty=True)  # dirty is fine
    text = fr.run(True, **paths)
    assert not paths["report_path"].exists()
    assert "validation only; not a held-out result" in text
    assert "## The rule (fixed before the run)" in text and "## Limitations" in text
    assert "RUL (H4.1)" in text and "Anomaly faithfulness" in text
    assert "bottom-3" in text and "sensors (secondary, not in the rule)" in text


def test_the_report_is_written_once_and_never_overwritten(
    world, anomaly_data, tmp_path, monkeypatch
):
    paths = _patch_run(monkeypatch, world, anomaly_data, tmp_path)
    fr.run(False, **paths)
    first = paths["report_path"].read_text(encoding="utf-8")
    assert "git commit: abc123" in first
    with pytest.raises(FileExistsError):
        fr.run(False, **paths)
    assert paths["report_path"].read_text(encoding="utf-8") == first


def test_a_dirty_tree_refuses_to_write_before_anything_is_read(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("something was read before the guard refused")

    monkeypatch.setattr(fr, "git_state", lambda: GitState("abc", True))
    monkeypatch.setattr(fr, "verified_hashes", refuse)
    monkeypatch.setattr(fr, "load_rul_input", refuse)
    with pytest.raises(RuntimeError, match="not clean"):
        fr.run(False, tmp_path / "r.md")


def test_an_existing_report_refuses_before_anything_is_read(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("something was read before the guard refused")

    monkeypatch.setattr(fr, "git_state", lambda: GitState("abc", False))
    monkeypatch.setattr(fr, "verified_hashes", refuse)
    (tmp_path / "r.md").write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        fr.run(False, tmp_path / "r.md")
    assert (tmp_path / "r.md").read_text(encoding="utf-8") == "old"


# --- no test data ---


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_the_code_has_no_path_to_test_data(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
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
