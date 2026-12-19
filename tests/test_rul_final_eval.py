"""Tests for the FD001 final-evaluation helpers, on synthetic engines. No raw or test data."""

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from telltale.eval.rul_metrics import NasaScore, RulScores
from telltale.eval.tracking import config_hashes, tracked_run
from telltale.rul import final_eval as fe
from telltale.rul.baseline_config import RulBaselinesConfig
from telltale.rul.baselines import fit_constant, fit_linear, fit_matrix
from telltale.rul.features import DROP_MODAL_SHARE, fit_feature_spec, transform
from telltale.rul.gbm import FIXED_PARAMS, GbmSettings, KData, fit_gbm, predict_gbm
from telltale.rul.gbm_config import RulGbmConfig

LIVES = {1: 70, 2: 80, 3: 90, 4: 75, 5: 85}
FIT = [1, 2, 3]
COLUMNS = ["a", "b"]
ROOT = Path(__file__).resolve().parents[1]


def make_frame(lifetimes=LIVES, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for unit, life in lifetimes.items():
        cycle = np.arange(1, life + 1)
        rul = life - cycle
        parts.append(
            pd.DataFrame(
                {
                    "unit": unit,
                    "cycle": cycle,
                    "a": 100.0 - 0.5 * rul + rng.normal(scale=0.5, size=life),
                    "b": rng.normal(size=life),
                    "rul": rul,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def make_configs(spec, constant_value=0.0):
    baselines = RulBaselinesConfig(
        cap_grid=[80, None],
        chosen_cap={"constant": 60, "linear_regression": 70},
        constant_value=constant_value,
        kept_columns=list(spec.columns),
        drop_modal_share=DROP_MODAL_SHARE,
        objective="o",
        selected_on="validation",
        tie_break="t",
        manifest_sha256="m",
        cuts_sha256="c",
        cut_protocol={},
    )
    gbm = RulGbmConfig(
        cap=60,
        k=10,
        learning_rate=0.1,
        max_leaf_nodes=7,
        model_params=dict(FIXED_PARAMS),
        sklearn_version="1.0",
        feature_set="f",
        kept_columns=list(spec.columns),
        drop_modal_share=DROP_MODAL_SHARE,
        fit_rule="r",
        grids_searched={},
        objective="o",
        selected_on="validation",
        tie_break="t",
        manifest_sha256="m",
        cuts_sha256="c",
        baselines_config_sha256="b",
        cut_protocol={},
    )
    return baselines, gbm


@pytest.fixture(scope="module")
def setup():
    frame = make_frame()
    spec = fit_feature_spec(frame, FIT, columns=COLUMNS)
    baselines, gbm = make_configs(spec)
    models = fe.refit_models(frame, FIT, spec, baselines, gbm)
    return frame, spec, baselines, gbm, models


# --- checks name the difference ---


def test_hash_checks(setup):
    _, _, baselines, gbm, _ = setup
    assert fe.check_hashes(baselines, gbm, "m", "c", "b") == []
    problems = fe.check_hashes(baselines, gbm, "x", "y", "z")
    text = " ".join(problems)
    assert "manifest_sha256" in text and "cuts_sha256" in text and "baselines_config_sha256" in text
    assert len(problems) == 5


def test_settings_checks(setup):
    _, _, baselines, gbm, _ = setup
    assert fe.check_settings(baselines, gbm, "1.0") == []
    assert "scikit-learn" in fe.check_settings(baselines, gbm, "2.0")[0]
    drifted = replace(gbm, model_params={**FIXED_PARAMS, "early_stopping": True})
    assert "model_params" in fe.check_settings(baselines, drifted, "1.0")[0]
    assert (
        "drop_modal_share"
        in fe.check_settings(replace(baselines, drop_modal_share=0.9), gbm, "1.0")[0]
    )


def test_feature_checks(setup):
    _, spec, baselines, gbm, models = setup
    ok = replace(baselines, constant_value=models.constant.value * (1 + 1e-12))
    assert fe.check_features(spec, ok, gbm, models.constant) == []
    bad = replace(baselines, kept_columns=["a"], constant_value=models.constant.value + 1)
    text = " ".join(fe.check_features(spec, bad, replace(gbm, kept_columns=["b"]), models.constant))
    assert "kept columns" in text and "constant refit" in text


def test_reproduction_check():
    assert fe.check_reproduction("m", 27.5882659, 27.5882659 * (1 + 1e-10)) == []
    assert "validation RMSE" in fe.check_reproduction("m", 27.6, 27.5)[0]


# --- selection-time lookup against a temporary MLflow store ---


def _log(store, experiment, params, rmse, configs=(), split="validation"):
    with tracked_run(experiment, split, params, config_files=list(configs), store_dir=store) as run:
        run.log_metrics({"rmse": rmse})


def test_lookup_exactly_one(tmp_path):
    _log(tmp_path, "e", {"baseline": "constant", "cap": "130"}, 57.1)
    _log(tmp_path, "e", {"baseline": "constant", "cap": "1300"}, 1.0)
    _log(tmp_path, "e", {"baseline": "constant", "cap": "120"}, 2.0)
    value, run_id = fe.selection_rmse(
        "e", {"baseline": "constant", "cap": 130}, {}, store_dir=tmp_path
    )
    assert value == 57.1 and run_id


def test_lookup_refuses_none_and_several(tmp_path):
    _log(tmp_path, "e", {"cap": "130"}, 1.0)
    with pytest.raises(fe.SelectionRecordError, match="0 matching"):
        fe.selection_rmse("e", {"cap": "140"}, {}, store_dir=tmp_path)
    with pytest.raises(fe.SelectionRecordError, match="not in the MLflow store"):
        fe.selection_rmse("missing", {"cap": "130"}, {}, store_dir=tmp_path)
    _log(tmp_path, "e", {"cap": "130"}, 1.0)  # an equal second run is still a refusal
    with pytest.raises(fe.SelectionRecordError, match="2 matching"):
        fe.selection_rmse("e", {"cap": "130"}, {}, store_dir=tmp_path)


def test_lookup_uses_config_hashes(tmp_path):
    cfg = tmp_path / "rul_gbm.json"
    cfg.write_text("v1\n", encoding="utf-8")
    other = tmp_path / "rul_baselines.json"
    other.write_text("b\n", encoding="utf-8")
    _log(tmp_path, "e", {"cap": "200"}, 27.0)  # original run: no hash recorded
    _log(tmp_path, "e", {"cap": "200"}, 27.0, [other])  # records only the baselines hash
    _log(tmp_path, "e", {"cap": "200"}, 27.0, [other, cfg])  # rerun after the config existed
    now = config_hashes([other, cfg])
    # Requiring both hashes selects the one run that recorded them.
    value, _ = fe.selection_rmse(
        "e", {"cap": 200}, now, ["rul_baselines.json", "rul_gbm.json"], tmp_path
    )
    assert value == 27.0
    # A config edited since the run makes that run stale: nothing matches.
    cfg.write_text("v2\n", encoding="utf-8")
    with pytest.raises(fe.SelectionRecordError, match="0 matching"):
        fe.selection_rmse(
            "e",
            {"cap": 200},
            config_hashes([other, cfg]),
            ["rul_baselines.json", "rul_gbm.json"],
            tmp_path,
        )


def test_lookup_ignores_other_splits(tmp_path):
    _log(tmp_path, "e", {"cap": "130"}, 1.0, split="train")
    with pytest.raises(fe.SelectionRecordError):
        fe.selection_rmse("e", {"cap": "130"}, {}, store_dir=tmp_path)


# --- points ---


def test_last_cycle_points_and_truncation_property(setup):
    frame, spec, _, _, models = setup
    # Hand-made test-like frame: engines stop early, the true RUL of the last cycle is 25 or 40.
    cut = pd.concat(
        [
            frame[(frame["unit"] == 4) & (frame["cycle"] <= 50)],
            frame[(frame["unit"] == 5) & (frame["cycle"] <= 8)],
        ]
    ).copy()
    cut["rul"] = cut["rul"] + cut["unit"].map({4: 0, 5: 0})
    points = fe.last_cycle_points(cut)
    assert points.units.tolist() == [4, 5]
    assert points.cycles.tolist() == [50, 8]
    assert points.observed.tolist() == [50, 8]
    assert points.true_rul.tolist() == [25.0, 77.0]
    # Features at the last cycle equal those of the engine truncated there (nothing looks ahead).
    full = predict_row(models, frame[frame["unit"] == 4], 50)
    truncated = fe.predict_models(
        models, cut[cut["unit"] == 4], fe.last_cycle_points(cut[cut["unit"] == 4])
    )
    for name in fe.MODEL_ORDER:
        assert truncated[name][0] == pytest.approx(full[name][0], rel=1e-12, abs=1e-12)
    # A history shorter than k stays finite.
    preds = fe.predict_models(models, cut, points)
    assert all(np.isfinite(p).all() for p in preds.values())


def predict_row(models, frame, cycle):
    pts = fe.Points(np.array([4]), np.array([cycle]), np.array([cycle]), np.array([0.0]))
    return fe.predict_models(models, frame, pts)


def test_cut_points_of():
    pts = fe.cut_points_of({4: [10, 30], 5: [15]}, LIVES)
    assert pts.units.tolist() == [4, 4, 5]
    assert pts.true_rul.tolist() == [65.0, 45.0, 70.0]
    assert pts.observed.tolist() == [10, 30, 15]


# --- refit equals selection ---


def test_refit_equals_direct_fit(setup):
    frame, spec, baselines, gbm, models = setup
    x_last, fit_rul = fit_matrix(frame, spec, FIT)
    assert models.constant == fit_constant(fit_rul, 60)
    assert models.linear == fit_linear(x_last, fit_rul, 70)
    settings = GbmSettings(60, 10, 0.1, 7)
    x_fit = transform(frame[frame["unit"].isin(FIT)], spec, 10)
    rul = frame.set_index(["unit", "cycle"])["rul"].loc[x_fit.index].to_numpy(dtype=float)
    direct = fit_gbm(KData(10, x_fit, rul, x_fit.iloc[0:0]), settings)
    sample = transform(frame[frame["unit"] == 4], spec, 10)
    assert np.array_equal(predict_gbm(direct, sample), predict_gbm(models.gbm, sample))
    # The two-engine refit path uses only the fit engines: validation rows change nothing.
    again = fe.refit_models(frame[frame["unit"].isin([*FIT, 4])], FIT, spec, baselines, gbm)
    assert again.constant == models.constant and again.linear == models.linear


# --- verdict ---


def _scores(rmse, total):
    return RulScores(rmse, NasaScore(total, total / 100))


def test_verdict_requires_all_four_strict():
    base = {fe.CONSTANT: _scores(50.0, 5000.0), fe.LINEAR: _scores(40.0, 4000.0)}
    assert fe.exit_verdict({**base, fe.GBM: _scores(30.0, 3000.0)}).passed
    assert fe.exit_verdict({**base, fe.GBM: _scores(30.0 - 1e-12 * 0, 3999.9999999999)}).passed
    for rmse, total in [(40.0, 3000.0), (30.0, 4000.0), (50.1, 3000.0), (30.0, 5000.1)]:
        v = fe.exit_verdict({**base, fe.GBM: _scores(rmse, total)})
        assert not v.passed  # each failing alone, or tied, is FAIL
    assert len(fe.exit_verdict({**base, fe.GBM: _scores(1.0, 1.0)}).margins) == 4


# --- bands and report ---


def test_band_edges():
    assert [fe.in_band(v, (31, 60)) for v in (30, 31, 60, 61)] == [False, True, True, False]
    assert [fe.in_band(v, (101, None)) for v in (100, 101, 400)] == [False, True, True]
    values = np.array([0, 30, 31, 60, 61, 100, 101, 200])
    err = {"m": np.ones(8)}
    lines = fe.band_table("t", values, fe.TRUE_BANDS, err)
    assert [line.split("|")[2].strip() for line in lines[3:]] == ["2", "2", "2", "2"]
    with pytest.raises(ValueError, match="Bands cover"):
        fe.band_table("t", np.array([-5.0]), fe.TRUE_BANDS, err)


def test_report_content(setup):
    frame, spec, _, _, models = setup
    pts = fe.last_cycle_points(frame)
    preds = fe.predict_models(models, frame, pts)
    scores = fe.score_models(preds, pts.true_rul)
    verdict = fe.exit_verdict(scores)
    text = fe.format_report(
        ["- h"], ["a check"], fe.model_names(models), models.constant.value, pts, preds, verdict
    )
    assert f"EXIT CRITERION: {'PASS' if verdict.passed else 'FAIL'}" in text
    table = text.split("## Results")[1].split("Share of the NASA")[0]
    assert table.index("constant (cap 60)") < table.index("linear regression")
    assert table.index("RMSE") < table.index("NASA total")
    engine_rows = [
        ln
        for ln in text.split("## Per-engine")[1].split("## Errors")[0].splitlines()
        if ln.startswith("| ") and ln[2].isdigit()
    ]
    assert len(engine_rows) == len(LIVES)
    assert "By true RUL:" in text and "By cycles observed:" in text
    assert text.count("%") >= 3  # largest-engine share per model


def test_top_engine_share():
    share, unit = fe.top_engine_share(
        np.array([100.0, 0.0]), np.array([0.0, 0.0]), np.array([7, 9])
    )
    assert unit == 7 and share == pytest.approx(1.0)


# --- source scan ---


def test_final_eval_module_never_names_test_files_or_loader():
    source = (ROOT / "src/telltale/rul/final_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not any("final_test" in (m or "") for m in imported)
    assert "load_final_test" not in source and "test_FD" not in source and "RUL_" not in source
