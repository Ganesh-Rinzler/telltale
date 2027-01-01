"""Build the model folder the API serves, only after every reproduction check has passed.

The order of checks mirrors scripts/select_rul_intervals.py and scripts/select_iforest.py and
calls the same functions; those scripts are left as they are. Nothing is written to the model
folder unless every check passes, and the folder is replaced as a whole, so a failed build never
leaves a half-written one.

Data read: FD001 training files and SKAB training and validation files (the SKAB training files
also give the deviation ranges the explanations use). No test file, of either
dataset, is loaded here, and there is no code path to one.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from telltale.anomaly.features import FEATURE_SET
from telltale.anomaly.iforest import (
    SEED,
    FittedForest,
    IForestSettings,
    evaluate_iforest,
    fit_iforest,
    iforest_scores,
)
from telltale.anomaly.iforest_config import IForestConfig, read_iforest_config
from telltale.anomaly.prepare import load_frames, prepare_files, sensors_only
from telltale.anomaly.preprocess import (
    FLOOR_FRACTION,
    fit_std_floor,
    protocol_window,
    standardize_file,
)
from telltale.config import CMAPSS_RAW_DIR, CONFIGS_DIR, MODELS_DIR, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.data.skab_source import sha256_file
from telltale.eval.rul_metrics import score_rul
from telltale.eval.tracking import config_hashes, git_state, tracked_run, verified_hashes
from telltale.explain import deviation as deviation_module
from telltale.rul import conformal, coverage_eval, lower_bound
from telltale.rul import final_eval as fe
from telltale.rul.baseline_config import read_baselines_config
from telltale.rul.baselines import cap_label, select_engines
from telltale.rul.features import transform
from telltale.rul.gbm_config import read_gbm_config
from telltale.rul.interval_config import read_intervals_config
from telltale.rul.intervals_report import method_metrics
from telltale.serving import anomaly as anomaly_serving
from telltale.serving import manifest as manifest_module
from telltale.serving import rul as rul_serving

RTOL = 1e-9
RUL_EXPERIMENT = "fd001-build-models"
ANOMALY_EXPERIMENT = "skab-build-models"


class Refused(RuntimeError):
    """A check failed; nothing was written to the model folder."""


def refuse_if(problems: list[str]) -> None:
    if problems:
        raise Refused("\n".join(f"  - {p}" for p in problems))


# --- writing the folder ---


def write_models(
    models_dir: Path,
    rul: rul_serving.RulBundle,
    forest: FittedForest,
    ranges: deviation_module.DeviationRanges,
    configs_dir: Path,
    splits_dir: Path,
    git_commit: str,
    git_dirty: bool,
) -> dict:
    """Write artifacts and manifest to a side folder, then replace models_dir with it.

    The ranges file is read back from the side folder and compared with ranges before anything
    replaces the real folder.
    """
    models_dir = Path(models_dir)
    side = models_dir.with_name(models_dir.name + ".building")
    if side.exists():
        shutil.rmtree(side)
    side.mkdir(parents=True)
    try:
        rul_serving.save_bundle(rul, side)
        anomaly_serving.save_forest(forest, side)
        deviation_module.write_ranges(ranges, side / anomaly_serving.RANGES_FILE)
        refuse_if(
            deviation_module.ranges_differences(
                ranges, deviation_module.read_ranges(side / anomaly_serving.RANGES_FILE)
            )
        )
        manifest = manifest_module.build_manifest(
            side, configs_dir, splits_dir, git_commit, git_dirty
        )
        manifest_module.write_manifest(manifest, side)
        if models_dir.exists():
            shutil.rmtree(models_dir)
        side.replace(models_dir)
    except BaseException:
        shutil.rmtree(side, ignore_errors=True)
        raise
    return manifest


# --- RUL: refit, check, calibrate ---


@dataclass(frozen=True)
class RulBuild:
    bundle: rul_serving.RulBundle
    metrics: dict[str, float] = field(default_factory=dict)
    params: dict[str, str] = field(default_factory=dict)


def build_rul(configs_dir: Path, splits_dir: Path, raw_dir: Path) -> RulBuild:
    """Refit the FD001 models from the configs and prove they are the ones selected."""
    verified_hashes(splits_dir)  # frozen files unchanged
    manifest_path = splits_dir / splits.manifest_filename(splits.FD001)
    cuts_path = splits_dir / cuts_module.CUTS_FILENAME
    calibration_path = splits_dir / cuts_module.CALIBRATION_CUTS_FILENAME
    baselines_path = configs_dir / "rul_baselines.json"
    gbm_path = configs_dir / "rul_gbm.json"
    intervals_path = configs_dir / "rul_intervals.json"

    manifest = splits.load_manifest(manifest_path, None)
    manifest_sha = splits.manifest_sha256(manifest_path)
    cuts_sha = splits.manifest_sha256(cuts_path)
    baselines, gbm = read_baselines_config(baselines_path), read_gbm_config(gbm_path)
    intervals = read_intervals_config(intervals_path)
    refuse_if(
        fe.check_hashes(baselines, gbm, manifest_sha, cuts_sha, sha256_file(baselines_path))
        + fe.check_settings(baselines, gbm, sklearn.__version__)
        + lower_bound.check_intervals_config(
            intervals,
            gbm,
            {
                "manifest": manifest_sha,
                "cuts": cuts_sha,
                "calibration_cuts": splits.manifest_sha256(calibration_path),
                "baselines_config": sha256_file(baselines_path),
                "gbm_config": sha256_file(gbm_path),
            },
            sklearn.__version__,
        )
    )

    train = load_cmapss("FD001", "train", raw_dir)
    lifetimes = {int(u): int(v) for u, v in engine_lifetimes(train).items()}
    cuts_doc = cuts_module.load_cuts(cuts_path, manifest, lifetimes, manifest_sha)
    calibration_doc = cuts_module.load_cuts(calibration_path, manifest, lifetimes, manifest_sha)
    refuse_if(conformal.check_calibration_cuts(calibration_doc))

    # The point model sees fit and validation engines only; calibration engines are not in it.
    fit_units = splits.split_ids(manifest, "fit")
    validation_units = splits.split_ids(manifest, "validation")
    model_frame = select_engines(train, fit_units, validation_units)
    bundle = rul_serving.fit_rul_bundle(model_frame, fit_units, gbm)
    models = fe.refit_models(model_frame, fit_units, bundle.spec, baselines, gbm)
    refuse_if(fe.check_features(bundle.spec, baselines, gbm, models.constant))
    service = rul_serving.RulService(bundle, gbm, intervals)

    # Validation: the served models reproduce the selection-time RMSE and the logged intervals.
    val_points = fe.cut_points_of(cuts_module.cut_points(cuts_doc), lifetimes)
    validation_frame = model_frame[model_frame["unit"].isin(validation_units)]
    val_x = transform(validation_frame, bundle.spec, gbm.k).loc[val_points.keys()]
    batch = service.from_features(val_x)
    problems = []
    refit_point = fe.predict_models(models, validation_frame, val_points)[fe.GBM]
    if not np.allclose(batch.point, refit_point, rtol=RTOL, atol=0.0):
        problems.append("point predictions of the served model differ from the Stage 2 refit")
    s = models.settings
    try:
        selection_time, run_id = fe.selection_rmse(
            "fd001-gbm",
            {
                "cap": cap_label(s.cap),
                "k": s.k,
                "learning_rate": s.learning_rate,
                "max_leaf_nodes": s.max_leaf_nodes,
            },
            config_hashes([baselines_path, gbm_path]),
            (baselines_path.name, gbm_path.name),
        )
    except fe.SelectionRecordError as error:
        raise Refused(f"  - {error}") from error
    rmse = score_rul(batch.point, val_points.true_rul).rmse
    problems += fe.check_reproduction(fe.GBM, rmse, selection_time)

    # Calibration cuts: recompute both conformal quantiles and compare with the config.
    cal_points = fe.cut_points_of(cuts_module.cut_points(calibration_doc), lifetimes)
    cal_frame = train[train["unit"].isin(np.unique(cal_points.units).tolist())]
    cal_x = transform(cal_frame, bundle.spec, gbm.k).loc[cal_points.keys()]
    split_q = conformal.conformal_quantile(
        conformal.absolute_residuals(bundle.point.predict(cal_x), cal_points.true_rul)
    )
    cqr = conformal.calibrate_cqr(
        bundle.low.predict(cal_x),
        bundle.high.predict(cal_x),
        cal_points.true_rul,
        bundle.low.predict(val_x),
        bundle.high.predict(val_x),
    )
    problems += coverage_eval.check_quantiles(split_q, cqr.q, intervals)

    # The CQR interval metrics at the validation cuts equal the logged ones.
    reproduced = method_metrics(batch.lower, batch.upper, val_points.true_rul)
    try:
        recorded, run_ids = lower_bound.recorded_intervals(
            config_hashes([baselines_path, gbm_path, intervals_path]), intervals.cqr_q
        )
    except lower_bound.IntervalRecordError as error:
        raise Refused(f"  - {error}") from error
    problems += lower_bound.check_interval_reproduction(reproduced, recorded)
    refuse_if(problems)

    print(
        f"RUL checks passed: validation RMSE {rmse:.6f} equals the selection-time value "
        f"(MLflow run {run_id[:8]}); CQR validation coverage {reproduced['coverage']:.4f}, mean "
        f"width {reproduced['mean_width']:.4f}, interval score {reproduced['interval_score']:.4f} "
        f"equal the logged ones ({', '.join(r[:8] for r in run_ids)}). "
        "Unreproduced until you rerun."
    )
    metrics = {
        "rmse": rmse,
        "cqr_coverage": reproduced["coverage"],
        "cqr_mean_width": reproduced["mean_width"],
        "cqr_interval_score": reproduced["interval_score"],
        "split_q": split_q,
        "cqr_q": cqr.q,
    }
    params = {"cap": cap_label(s.cap), "k": s.k, "sklearn_version": sklearn.__version__}
    return RulBuild(bundle, metrics, {k: str(v) for k, v in params.items()})


# --- anomaly: refit, check ---


@dataclass(frozen=True)
class AnomalyBuild:
    fitted: FittedForest
    ranges: deviation_module.DeviationRanges
    metrics: dict[str, float] = field(default_factory=dict)
    params: dict[str, str] = field(default_factory=dict)


def check_iforest_config(
    config: IForestConfig, manifest_sha: str, window_rows: int, sklearn_version: str
) -> list[str]:
    """The config against the code and the frozen manifest as they stand."""
    expected = {
        "sklearn_version": sklearn_version,
        "manifest_sha256": manifest_sha,
        "window_rows": window_rows,
        "floor_fraction": FLOOR_FRACTION,
        "feature_set": FEATURE_SET,
        "random_state": SEED,
        "sampling_seed": SEED,
        "contamination": "auto",
        "max_features": 1.0,
        "bootstrap": False,
    }
    return [
        f"iforest.json: {name} is {getattr(config, name)!r}, expected {value!r}"
        for name, value in expected.items()
        if getattr(config, name) != value
    ]


def build_anomaly(configs_dir: Path, splits_dir: Path, raw_dir: Path) -> AnomalyBuild:
    """Refit the Isolation Forest on the training files and prove it is the selected one."""
    verified_hashes(splits_dir)
    manifest_path = splits_dir / splits.manifest_filename(splits.SKAB)
    manifest = splits.load_manifest(manifest_path, None)
    window_rows = protocol_window(manifest)
    config = read_iforest_config(configs_dir / "iforest.json")
    refuse_if(
        check_iforest_config(
            config, splits.manifest_sha256(manifest_path), window_rows, sklearn.__version__
        )
    )

    train_frames = load_frames(splits.split_ids(manifest, "train"), raw_dir)
    std_floor = fit_std_floor((sensors_only(f) for f in train_frames.values()), window_rows)
    problems = [
        f"std floor of {sensor} is {value!r}, the config has {config.std_floor.get(sensor)!r}"
        for sensor, value in std_floor.items()
        if not math.isclose(value, config.std_floor.get(sensor, math.nan), rel_tol=RTOL)
    ]
    train = prepare_files(train_frames, window_rows, std_floor)
    validation_frames = load_frames(splits.split_ids(manifest, "validation"), raw_dir)
    validation = prepare_files(validation_frames, window_rows, std_floor)

    fitted = fit_iforest(train, IForestSettings(config.k, config.n_estimators, config.max_samples))
    if fitted.rows_per_file != config.rows_per_file:
        problems.append(
            f"rows per file is {fitted.rows_per_file}, the config has {config.rows_per_file}"
        )
    result = evaluate_iforest(fitted, validation)
    if not math.isclose(result.threshold, config.threshold, rel_tol=RTOL):
        problems.append(
            f"validation threshold of the refit {result.threshold!r} differs from the config's "
            f"{config.threshold!r}"
        )

    # The service, fed the raw recordings, gives the same scores as the offline path.
    service = anomaly_serving.AnomalyService(fitted, config)
    for file_id, frame in validation_frames.items():
        standardized, scored, _ = validation[file_id]
        offline = iforest_scores(fitted, standardized, scored)
        if not np.allclose(service.score(frame).scores, offline, rtol=RTOL, atol=0.0):
            problems.append(f"{file_id}: service scores differ from the offline scores")

    # The deviation ranges (training files only), recomputed independently: each raw training
    # recording standardized again with the std floor stored in the config, the way the service
    # does it, and the ranges fitted again from the same equal-weight normal rows.
    ranges = deviation_module.fit_ranges_from_training(train, config.k, anomaly_serving.SENSORS)
    config_floor = pd.Series(config.std_floor, dtype=float)
    again = {
        file_id: (
            *standardize_file(sensors_only(frame), window_rows, config_floor),
            frame["anomaly"].to_numpy(),
        )
        for file_id, frame in train_frames.items()
    }
    again_ranges = deviation_module.fit_ranges_from_training(
        again, config.k, anomaly_serving.SENSORS
    )
    problems += [
        f"deviation ranges: {p}" for p in deviation_module.ranges_differences(ranges, again_ranges)
    ]
    refuse_if(problems)

    print(
        f"Anomaly checks passed: validation threshold {result.threshold:.6f} equals the config's; "
        f"pooled plain F1 on validation {result.plain.pooled.f1:.4f}. Unreproduced until you rerun."
    )
    metrics = {"threshold": result.threshold, "plain_f1": result.plain.pooled.f1}
    params = {"k": config.k, "sklearn_version": sklearn.__version__}
    return AnomalyBuild(fitted, ranges, metrics, {k: str(v) for k, v in params.items()})


# --- the whole build ---


def build_all(
    models_dir: Path = MODELS_DIR,
    configs_dir: Path = CONFIGS_DIR,
    splits_dir: Path = SPLITS_DIR,
    cmapss_dir: Path = CMAPSS_RAW_DIR,
    skab_dir: Path = SKAB_RAW_DIR,
) -> dict:
    """Check, fit, write, then log one provenance MLflow run per family. Raises Refused."""
    rul = build_rul(configs_dir, splits_dir, cmapss_dir)
    anomaly = build_anomaly(configs_dir, splits_dir, skab_dir)
    git = git_state()
    manifest = write_models(
        models_dir,
        rul.bundle,
        anomaly.fitted,
        anomaly.ranges,
        configs_dir,
        splits_dir,
        git.commit,
        git.dirty,
    )
    for family, experiment, built, files in (
        (
            manifest_module.RUL,
            RUL_EXPERIMENT,
            rul,
            ["rul_baselines.json", "rul_gbm.json", "rul_intervals.json"],
        ),
        (manifest_module.ANOMALY, ANOMALY_EXPERIMENT, anomaly, ["iforest.json"]),
    ):
        recorded = manifest["families"][family]
        params = {
            **built.params,
            "model_version": recorded["version"],
            **{f"artifact_sha256.{n}": h for n, h in recorded["artifacts"].items()},
        }
        with tracked_run(
            experiment, "validation", params, config_files=[configs_dir / n for n in files]
        ) as run:
            run.log_metrics(built.metrics)
    return manifest
