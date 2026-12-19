"""Final scoring of the three FD001 RUL models: checks, refits, scoring, verdict and report.

Pure functions only. This module never names a test file and never loads data; the script
scripts/final_eval_fd001.py is the only place that loads the scored engines, and it hands the
frame in. The same code scores the official test engines (last recorded cycle of each)
and, for a rehearsal, the frozen validation cut points.

Nothing here chooses anything. Every setting comes from configs/rul_baselines.json and
configs/rul_gbm.json; the checks prove that a refit reproduces what was selected before any
test file is read.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from telltale.config import MLRUNS_DIR
from telltale.eval.rul_metrics import RulScores, rul_results_table, score_rul
from telltale.eval.tracking import store_uri, tracked_run
from telltale.rul.baseline_config import RulBaselinesConfig
from telltale.rul.baselines import (
    ConstantModel,
    LinearModel,
    cap_label,
    fit_constant,
    fit_linear,
    fit_matrix,
    predict_constant,
    predict_linear,
)
from telltale.rul.features import DROP_MODAL_SHARE, FeatureSpec, standardize, transform
from telltale.rul.gbm import (
    FIXED_PARAMS,
    GbmSettings,
    KData,
    fit_gbm,
    predict_gbm,
)
from telltale.rul.gbm_config import RulGbmConfig

EXPERIMENT = "fd001-final-test"
RTOL = 1e-9
CONSTANT, LINEAR, GBM = "constant", "linear_regression", "gradient_boosting"
MODEL_ORDER: tuple[str, ...] = (CONSTANT, LINEAR, GBM)
TRUE_BANDS: tuple[tuple[int, int | None], ...] = ((0, 30), (31, 60), (61, 100), (101, None))
OBSERVED_BANDS: tuple[tuple[int, int | None], ...] = ((1, 60), (61, 100), (101, 150), (151, None))


# --- checks: each returns a list of problems, empty when everything agrees ---


def check_hashes(
    baselines: RulBaselinesConfig,
    gbm: RulGbmConfig,
    manifest_sha256: str,
    cuts_sha256: str,
    baselines_file_sha256: str,
) -> list[str]:
    """Config hashes against the frozen files and the baselines config as it stands."""
    problems = []
    for name, config in (("rul_baselines.json", baselines), ("rul_gbm.json", gbm)):
        if config.manifest_sha256 != manifest_sha256:
            problems.append(f"{name}: manifest_sha256 differs from cmapss_fd001.json")
        if config.cuts_sha256 != cuts_sha256:
            problems.append(f"{name}: cuts_sha256 differs from cmapss_fd001_cuts.json")
    if gbm.baselines_config_sha256 != baselines_file_sha256:
        problems.append(
            "rul_gbm.json: baselines_config_sha256 differs from configs/rul_baselines.json"
        )
    return problems


def check_settings(
    baselines: RulBaselinesConfig, gbm: RulGbmConfig, sklearn_version: str
) -> list[str]:
    """Library version, every model argument and the feature settings against the code."""
    problems = []
    if gbm.sklearn_version != sklearn_version:
        problems.append(
            f"scikit-learn version differs: running {sklearn_version}, config {gbm.sklearn_version}"
        )
    if gbm.model_params != FIXED_PARAMS:
        problems.append("rul_gbm.json: model_params differ from FIXED_PARAMS in gbm.py")
    for name, share in (
        ("rul_baselines.json", baselines.drop_modal_share),
        ("rul_gbm.json", gbm.drop_modal_share),
    ):
        if share != DROP_MODAL_SHARE:
            problems.append(
                f"{name}: drop_modal_share {share} differs from the code's {DROP_MODAL_SHARE}"
            )
    return problems


def check_features(
    spec: FeatureSpec,
    baselines: RulBaselinesConfig,
    gbm: RulGbmConfig,
    constant: ConstantModel,
) -> list[str]:
    """Kept columns re-derived on the fit engines and the constant refit, against the configs."""
    problems = []
    for name, columns in (
        ("rul_baselines.json", baselines.kept_columns),
        ("rul_gbm.json", gbm.kept_columns),
    ):
        if list(spec.columns) != list(columns):
            problems.append(f"{name}: kept columns differ from those re-derived on the fit engines")
    if not math.isclose(constant.value, baselines.constant_value, rel_tol=RTOL):
        problems.append(
            f"constant refit {constant.value!r} differs from the stored "
            f"{baselines.constant_value!r}"
        )
    return problems


def check_reproduction(model: str, reproduced: float, selection_time: float) -> list[str]:
    """The validation RMSE of the refit against the value logged when the setting was chosen."""
    if math.isclose(reproduced, selection_time, rel_tol=RTOL, abs_tol=0.0):
        return []
    return [
        f"{model}: validation RMSE of the refit {reproduced!r} differs from the selection-time "
        f"{selection_time!r}"
    ]


# --- selection-time RMSE from the local MLflow store ---


class SelectionRecordError(RuntimeError):
    """Zero or several selection runs match, so the selection-time RMSE is not proven."""


def selection_rmse(
    experiment: str,
    params: Mapping[str, object],
    config_hashes_now: Mapping[str, str],
    required_configs: Sequence[str] = (),
    store_dir: Path = MLRUNS_DIR,
) -> tuple[float, str]:
    """RMSE and run id of the one validation run that matches; raise unless exactly one does.

    A run matches when it FINISHED on the validation split, has an rmse metric, its params equal
    params exactly (compared as text), every config_sha256.* param it recorded equals the current
    hash of that file, and it recorded a hash for each name in required_configs. Runs from an
    older version of a config are therefore excluded, and a second matching run is a refusal.
    """
    client = MlflowClient(tracking_uri=store_uri(store_dir))
    found = client.get_experiment_by_name(experiment)
    if found is None:
        raise SelectionRecordError(f"experiment {experiment!r} is not in the MLflow store")
    wanted = {key: str(value) for key, value in params.items()}
    matches = []
    for run in client.search_runs([found.experiment_id], max_results=50000):
        data = run.data
        if run.info.status != "FINISHED" or data.tags.get("split") != "validation":
            continue
        if "rmse" not in data.metrics or any(data.params.get(k) != v for k, v in wanted.items()):
            continue
        recorded = {k: v for k, v in data.params.items() if k.startswith("config_sha256.")}
        if any(k in config_hashes_now and v != config_hashes_now[k] for k, v in recorded.items()):
            continue
        if any(f"config_sha256.{name}" not in recorded for name in required_configs):
            continue
        matches.append((run.info.run_id, float(data.metrics["rmse"])))
    if len(matches) != 1:
        ids = ", ".join(run_id[:8] for run_id, _ in matches) or "none"
        raise SelectionRecordError(
            f"{experiment} {dict(wanted)}: {len(matches)} matching runs (need exactly 1): {ids}"
        )
    run_id, value = matches[0]
    return value, run_id


# --- points to score ---


@dataclass(frozen=True)
class Points:
    """The scored points: one per entry; observed is the number of cycles seen so far."""

    units: np.ndarray
    cycles: np.ndarray
    observed: np.ndarray
    true_rul: np.ndarray

    def __len__(self) -> int:
        return len(self.units)

    def keys(self) -> list[tuple[int, int]]:
        return [(int(u), int(c)) for u, c in zip(self.units, self.cycles, strict=True)]


def last_cycle_points(frame: pd.DataFrame) -> Points:
    """The last recorded cycle of every engine, with the frame's true RUL at that cycle."""
    ordered = frame.sort_values(["unit", "cycle"], ignore_index=True)
    last = ordered.groupby("unit", sort=True).tail(1)
    observed = ordered.groupby("unit", sort=True)["cycle"].count()
    return Points(
        units=last["unit"].to_numpy(dtype=int),
        cycles=last["cycle"].to_numpy(dtype=int),
        observed=observed.loc[last["unit"]].to_numpy(dtype=int),
        true_rul=last["rul"].to_numpy(dtype=float),
    )


def cut_points_of(cuts: Mapping[int, Iterable[int]], lifetimes: Mapping[int, int]) -> Points:
    """The frozen validation cuts as points; true RUL = lifetime - cut, observed = cut."""
    units, cycles, rul = [], [], []
    for unit, cut_cycles in cuts.items():
        for cycle in cut_cycles:
            units.append(int(unit))
            cycles.append(int(cycle))
            rul.append(float(lifetimes[unit] - int(cycle)))
    return Points(
        units=np.array(units),
        cycles=np.array(cycles),
        observed=np.array(cycles),
        true_rul=np.array(rul),
    )


# --- models ---


@dataclass(frozen=True)
class Models:
    spec: FeatureSpec
    constant: ConstantModel
    linear: LinearModel
    gbm: object  # fitted HistGradientBoostingRegressor
    settings: GbmSettings


def refit_models(
    train_frame: pd.DataFrame,
    fit_units: Iterable[int],
    spec: FeatureSpec,
    baselines: RulBaselinesConfig,
    gbm: RulGbmConfig,
) -> Models:
    """Refit the three models on the fit engines exactly as selection did, from the configs."""
    units = sorted({int(u) for u in fit_units})
    x_last, fit_rul = fit_matrix(train_frame, spec, units)
    constant = fit_constant(fit_rul, baselines.chosen_cap["constant"])
    linear = fit_linear(x_last, fit_rul, baselines.chosen_cap["linear_regression"])

    settings = GbmSettings(gbm.cap, gbm.k, gbm.learning_rate, gbm.max_leaf_nodes)
    fit_rows = train_frame[train_frame["unit"].isin(units)]
    x_fit = transform(fit_rows, spec, settings.k)
    rul = fit_rows.set_index(["unit", "cycle"])["rul"].loc[x_fit.index].to_numpy(dtype=float)
    data = KData(settings.k, x_fit, rul, x_fit.iloc[0:0])
    return Models(spec, constant, linear, fit_gbm(data, settings), settings)


def predict_models(models: Models, frame: pd.DataFrame, points: Points) -> dict[str, np.ndarray]:
    """Predictions of the three models at the points, from rows up to each point's cycle.

    Nothing is clipped. Linear regression reads the standardized row at the point's cycle,
    gradient boosting the window features ending at that cycle.
    """
    keys = points.keys()
    standardized = standardize(frame, models.spec).set_index(["unit", "cycle"])
    x_last = standardized.loc[keys, list(models.spec.columns)].reset_index(drop=True)
    features = transform(frame, models.spec, models.settings.k).loc[keys]
    return {
        CONSTANT: predict_constant(models.constant, len(points)),
        LINEAR: predict_linear(models.linear, x_last),
        GBM: predict_gbm(models.gbm, features),  # type: ignore[arg-type]
    }


def score_models(
    predictions: Mapping[str, np.ndarray], true_rul: np.ndarray
) -> dict[str, RulScores]:
    return {name: score_rul(pred, true_rul) for name, pred in predictions.items()}


def top_engine_share(pred: np.ndarray, true: np.ndarray, units: np.ndarray) -> tuple[float, int]:
    """Share of the NASA total from the single most costly point, and that point's unit."""
    d = np.asarray(pred, dtype=float) - np.asarray(true, dtype=float)
    cost = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    total = float(cost.sum())
    i = int(np.argmax(cost))
    return (float(cost[i] / total) if total > 0 else 0.0), int(units[i])


# --- verdict ---


@dataclass(frozen=True)
class Verdict:
    passed: bool
    margins: dict[str, float]  # gradient boosting minus the other model; negative is better


def exit_verdict(scores: Mapping[str, RulScores]) -> Verdict:
    """PASS only if gradient boosting is strictly below both baselines on RMSE and NASA total.

    Compared on unrounded values; a tie on any of the four comparisons is FAIL.
    """
    g = scores[GBM]
    margins = {}
    for name, label in ((CONSTANT, "constant"), (LINEAR, "linear regression")):
        margins[f"RMSE vs {label}"] = g.rmse - scores[name].rmse
        margins[f"NASA total vs {label}"] = g.nasa.total - scores[name].nasa.total
    return Verdict(all(m < 0 for m in margins.values()), margins)


# --- bands ---


def band_label(band: tuple[int, int | None]) -> str:
    low, high = band
    return f"over {low - 1}" if high is None else f"{low} to {high}"


def in_band(value: float, band: tuple[int, int | None]) -> bool:
    low, high = band
    return value >= low and (high is None or value <= high)


def band_table(
    title: str,
    values: np.ndarray,
    bands: Sequence[tuple[int, int | None]],
    errors: Mapping[str, np.ndarray],
) -> list[str]:
    """Count and RMSE per band for each model; an empty band prints '-'."""
    lines = [
        title,
        "| band | n | " + " | ".join(f"{name} RMSE" for name in errors) + " |",
        "| --- | ---: |" + " ---: |" * len(errors),
    ]
    counted = 0
    for band in bands:
        mask = np.array([in_band(v, band) for v in values], dtype=bool)
        counted += int(mask.sum())
        cells = [
            f"{np.sqrt(np.mean(e[mask] ** 2)):.2f}" if mask.any() else "-" for e in errors.values()
        ]
        lines.append(f"| {band_label(band)} | {int(mask.sum())} | " + " | ".join(cells) + " |")
    if counted != len(values):
        raise ValueError(f"Bands cover {counted} of {len(values)} points.")
    return lines


# --- report ---


def model_names(models: Models) -> dict[str, str]:
    s = models.settings
    return {
        CONSTANT: f"constant (cap {cap_label(models.constant.cap)})",
        LINEAR: f"linear regression (cap {cap_label(models.linear.cap)})",
        GBM: f"gradient boosting ({s.label()})",
    }


def format_report(
    header: Sequence[str],
    checks: Sequence[str],
    names: Mapping[str, str],
    reference_value: float,
    points: Points,
    predictions: Mapping[str, np.ndarray],
    verdict: Verdict,
) -> str:
    """The whole report as Markdown; the exit line is printed whatever the outcome."""
    true = points.true_rul
    out = ["# Stage 2: FD001 final evaluation", "", *header, "", "## Checks passed before scoring"]
    out += [f"- {line}" for line in checks]
    out += ["", "## Results (RMSE first; reference row first; negative difference is better)", ""]
    out.append(
        rul_results_table(
            true,
            {names[m]: predictions[m] for m in (LINEAR, GBM)},
            reference_value,
            reference_name=names[CONSTANT],
        )
    )
    out += ["", "Share of the NASA total from the single most costly engine:"]
    for m in MODEL_ORDER:
        share, unit = top_engine_share(predictions[m], true, points.units)
        out.append(f"- {names[m]}: {share:.1%} (unit {unit})")

    errors = {m: predictions[m] - true for m in MODEL_ORDER}
    out += ["", "## Per-engine errors (predicted minus true RUL; diagnostic only)", ""]
    out.append(
        "| unit | cycles observed | true RUL | constant | linear regression | gradient boosting |"
    )
    out.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for i in np.argsort(points.units, kind="stable"):
        out.append(
            f"| {points.units[i]} | {points.observed[i]} | {true[i]:.0f} | "
            + " | ".join(f"{errors[m][i]:+.1f}" for m in MODEL_ORDER)
            + " |"
        )
    short = {CONSTANT: "constant", LINEAR: "linear regression", GBM: "gradient boosting"}
    by_model = {short[m]: errors[m] for m in MODEL_ORDER}
    out += ["", "## Errors by band (edges fixed in the plan before the run; diagnostic only)", ""]
    out += band_table("By true RUL:", true, TRUE_BANDS, by_model)
    out += [""]
    out += band_table("By cycles observed:", points.observed, OBSERVED_BANDS, by_model)

    out += ["", "## Exit criterion", ""]
    out.append(
        "Gradient boosting strictly below both baselines on RMSE and on NASA total "
        "(unrounded; a tie is FAIL). Margins, gradient boosting minus the other model:"
    )
    out += [f"- {label}: {value:+.6f}" for label, value in verdict.margins.items()]
    out += ["", f"EXIT CRITERION: {'PASS' if verdict.passed else 'FAIL'}", ""]
    out.append(
        "These numbers come from the one test run. A second run is refused, so reproduction means "
        "checking the code, the configs and the refits at the recorded commit."
    )
    return "\n".join(out)


# --- MLflow ---


def log_final(
    models: Models,
    names: Mapping[str, str],
    points: Points,
    predictions: Mapping[str, np.ndarray],
    scores: Mapping[str, RulScores],
    verdict: Verdict,
    common_params: Mapping[str, object],
    config_files: Sequence[Path],
) -> None:
    """One run per model in fd001-final-test, split test, final_test=True."""
    caps = {CONSTANT: models.constant.cap, LINEAR: models.linear.cap, GBM: models.settings.cap}
    for m in MODEL_ORDER:
        s = scores[m]
        share, _ = top_engine_share(predictions[m], points.true_rul, points.units)
        params = {
            **common_params,
            "model": m,
            "label": names[m],
            "cap": cap_label(caps[m]),
            "exit_criterion": "PASS" if verdict.passed else "FAIL",
        }
        if m == GBM:
            params.update(
                k=models.settings.k,
                learning_rate=models.settings.learning_rate,
                max_leaf_nodes=models.settings.max_leaf_nodes,
            )
        metrics = {
            "rmse": s.rmse,
            "nasa_total": s.nasa.total,
            "nasa_mean": s.nasa.mean,
            "top_engine_nasa_share": share,
        }
        if m != CONSTANT:
            metrics["rmse_vs_constant"] = s.rmse - scores[CONSTANT].rmse
            metrics["nasa_total_vs_constant"] = s.nasa.total - scores[CONSTANT].nasa.total
        with tracked_run(
            EXPERIMENT, "test", params, final_test=True, config_files=config_files
        ) as run:
            run.log_metrics(metrics)
