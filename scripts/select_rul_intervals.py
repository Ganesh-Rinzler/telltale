"""Prediction intervals for the Stage 2 gradient boosting model, scored on the validation cuts.

Usage:
    uv run python scripts/select_rul_intervals.py [--force]

Refits the model on the fit engines exactly as configs/rul_gbm.json says and proves it is the
selected one (config hashes, library and model arguments, kept columns, and the validation RMSE
logged at selection time). Then builds split conformal and CQR intervals, calibrated on one cut
per calibration engine, reports coverage, width and interval score of both at the frozen
validation cuts, and applies the choice rule. Writes configs/rul_intervals.json only if it is
missing or with --force, and not at all if neither method qualifies. Logs one run per method to
the MLflow experiment fd001-intervals. Validation numbers are selection evidence, not held-out
results. The test split is not loaded.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import pandas as pd
import sklearn

from telltale.config import CMAPSS_RAW_DIR, CONFIGS_DIR, SPLITS_DIR
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.data.skab_source import sha256_file
from telltale.eval.interval_metrics import ALPHA
from telltale.eval.tracking import config_hashes, verified_hashes
from telltale.rul import conformal, intervals_report
from telltale.rul import final_eval as fe
from telltale.rul.baseline_config import read_baselines_config
from telltale.rul.baselines import cap_label, select_engines
from telltale.rul.features import fit_feature_spec
from telltale.rul.gbm_config import read_gbm_config
from telltale.rul.interval_config import (
    RulIntervalsConfig,
    intervals_config_differences,
    read_intervals_config,
    write_intervals_config,
)

BASELINES_PATH = CONFIGS_DIR / "rul_baselines.json"
GBM_PATH = CONFIGS_DIR / "rul_gbm.json"
CONFIG_PATH = CONFIGS_DIR / "rul_intervals.json"
CLIP_RULE = "both bounds clipped at 0"
CROSSING_RULE = (
    "raw quantiles sorted per point before calibration and prediction; if a negative Q still "
    "crosses the bounds, both are set to their midpoint"
)
CHOICE_RULE = (
    "lowest pooled validation interval score among methods with pooled validation coverage at "
    "or above the threshold; equal within 1e-9 goes to split conformal"
)


class Refused(RuntimeError):
    """A check failed; nothing is calibrated or scored."""


@dataclass(frozen=True)
class Checked:
    """The refit model, proven to be the selected one, and the data it may be used with."""

    models: fe.Models
    train: pd.DataFrame  # every training engine
    lifetimes: dict[int, int]
    calibration_cuts: dict[int, list[int]]
    val_points: fe.Points
    val_predictions: object  # gradient boosting at the validation cuts
    fit_units: list[int]


def refuse_if(problems: list[str]) -> None:
    if problems:
        raise Refused("\n".join(f"  - {p}" for p in problems))


def load_checked() -> Checked:
    """Run every check and refit. Computes no calibration error and no interval."""
    verified_hashes()  # raises if a frozen file differs from manifest_hashes.json
    manifest_path = SPLITS_DIR / splits.manifest_filename(splits.FD001)
    cuts_path = SPLITS_DIR / cuts_module.CUTS_FILENAME
    calibration_path = SPLITS_DIR / cuts_module.CALIBRATION_CUTS_FILENAME
    manifest = splits.load_manifest(manifest_path, None)
    manifest_sha = splits.manifest_sha256(manifest_path)
    baselines, gbm = read_baselines_config(BASELINES_PATH), read_gbm_config(GBM_PATH)
    refuse_if(
        fe.check_hashes(
            baselines,
            gbm,
            manifest_sha,
            splits.manifest_sha256(cuts_path),
            sha256_file(BASELINES_PATH),
        )
        + fe.check_settings(baselines, gbm, sklearn.__version__)
    )

    train = load_cmapss("FD001", "train", CMAPSS_RAW_DIR)
    lifetimes = {int(u): int(v) for u, v in engine_lifetimes(train).items()}
    cuts_doc = cuts_module.load_cuts(cuts_path, manifest, lifetimes, manifest_sha)
    calibration_doc = cuts_module.load_cuts(calibration_path, manifest, lifetimes, manifest_sha)
    refuse_if(conformal.check_calibration_cuts(calibration_doc))

    # The model sees fit and validation engines only; calibration engines are not in this frame.
    fit_units = splits.split_ids(manifest, "fit")
    validation_units = splits.split_ids(manifest, "validation")
    model_frame = select_engines(train, fit_units, validation_units)
    spec = fit_feature_spec(model_frame, fit_units)
    models = fe.refit_models(model_frame, fit_units, spec, baselines, gbm)
    refuse_if(fe.check_features(spec, baselines, gbm, models.constant))

    val_points = fe.cut_points_of(cuts_module.cut_points(cuts_doc), lifetimes)
    validation_frame = model_frame[model_frame["unit"].isin(validation_units)]
    predictions = fe.predict_models(models, validation_frame, val_points)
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
            config_hashes([BASELINES_PATH, GBM_PATH]),
            (BASELINES_PATH.name, GBM_PATH.name),
        )
    except fe.SelectionRecordError as error:
        raise Refused(f"  - {error}") from error
    reproduced = fe.score_models(predictions, val_points.true_rul)[fe.GBM].rmse
    refuse_if(fe.check_reproduction(fe.GBM, reproduced, selection_time))
    print(
        f"Checks passed. Refit validation RMSE {reproduced:.6f} equals the selection-time value "
        f"(MLflow run {run_id[:8]})."
    )
    return Checked(
        models,
        train,
        lifetimes,
        cuts_module.cut_points(calibration_doc),
        val_points,
        predictions[fe.GBM],
        fit_units,
    )


def build_config(checked: Checked, chosen: str, split_q: float, cqr_q: float) -> RulIntervalsConfig:
    s = checked.models.settings
    shared = conformal.quantile_model_params(conformal.QUANTILES[0])
    del shared["quantile"]
    return RulIntervalsConfig(
        chosen_method=chosen,
        alpha=ALPHA,
        split_q=split_q,
        cqr_q=cqr_q,
        quantiles=list(conformal.QUANTILES),
        quantile_model_params=shared,
        cap=s.cap,
        k=s.k,
        learning_rate=s.learning_rate,
        max_leaf_nodes=s.max_leaf_nodes,
        sklearn_version=sklearn.__version__,
        kept_columns=list(checked.models.spec.columns),
        clip_rule=CLIP_RULE,
        crossing_rule=CROSSING_RULE,
        coverage_threshold=conformal.COVERAGE_THRESHOLD,
        late_share_flag=conformal.LATE_SHARE_FLAG,
        choice_rule=CHOICE_RULE,
        selected_on="validation",
        manifest_sha256=splits.manifest_sha256(SPLITS_DIR / splits.manifest_filename(splits.FD001)),
        cuts_sha256=splits.manifest_sha256(SPLITS_DIR / cuts_module.CUTS_FILENAME),
        calibration_cuts_sha256=splits.manifest_sha256(
            SPLITS_DIR / cuts_module.CALIBRATION_CUTS_FILENAME
        ),
        baselines_config_sha256=sha256_file(BASELINES_PATH),
        gbm_config_sha256=sha256_file(GBM_PATH),
    )


def save_config(config: RulIntervalsConfig, force: bool) -> None:
    """Write if missing or forced; otherwise say whether this run matches the saved file."""
    if CONFIG_PATH.exists() and not force:
        differences = intervals_config_differences(config, read_intervals_config(CONFIG_PATH))
        verdict = f"DIFFERS from it in: {differences}" if differences else "matches it"
        print(f"{CONFIG_PATH.name} NOT rewritten. This run {verdict}.")
    else:
        write_intervals_config(config, CONFIG_PATH, force=force)
        print(f"Wrote {CONFIG_PATH}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite the saved config")
    args = parser.parse_args(argv)
    try:
        checked = load_checked()
    except Refused as refusal:
        print(f"REFUSED. Nothing was calibrated or scored. Problems:\n{refusal}")
        return 1
    points, models = checked.val_points, checked.models
    s = models.settings

    # Split conformal.
    scores = conformal.calibration_scores(
        models, checked.train, checked.calibration_cuts, checked.lifetimes
    )
    split_q = conformal.conformal_quantile(scores, ALPHA)
    rank = conformal.conformal_rank(scores.size, ALPHA)
    split = conformal.split_intervals(checked.val_predictions, split_q)

    # CQR: quantile models on the fit engines, correction from the calibration cuts.
    quantile_models = conformal.fit_quantile_models(
        checked.train, checked.fit_units, models.spec, s
    )
    cal_points = fe.cut_points_of(checked.calibration_cuts, checked.lifetimes)
    cal_low, cal_high = conformal.predict_quantiles(
        quantile_models, models.spec, s.k, checked.train, cal_points
    )
    val_low, val_high = conformal.predict_quantiles(
        quantile_models, models.spec, s.k, checked.train, points
    )
    cqr = conformal.calibrate_cqr(cal_low, cal_high, cal_points.true_rul, val_low, val_high)

    intervals = {conformal.SPLIT: split, conformal.CQR: (cqr.lower, cqr.upper)}
    quantile_of = {conformal.SPLIT: split_q, conformal.CQR: cqr.q}
    print(f"\nSplit conformal: half-width q = {split_q:.2f} cycles (rank {rank} of {scores.size}).")
    print(f"CQR: correction Q = {cqr.q:+.2f} cycles (rank {rank} of {scores.size}).")
    print(
        f"CQR crossed quantiles sorted: {cqr.raw_crossed_calibration} of {len(cal_points)} "
        f"calibration points, {cqr.raw_crossed_scored} of {len(points)} validation points. "
        f"Empty after Q, set to the midpoint: {cqr.collapsed_scored} validation points.\n"
    )
    metrics = {}
    for name, (lower, upper) in intervals.items():
        print(
            intervals_report.format_method(
                f"{name}, validation cuts", lower, upper, points.true_rul, points.observed
            ),
            end="\n\n",
        )
        metrics[name] = intervals_report.method_metrics(lower, upper, points.true_rul)

    chosen = conformal.choose_method(
        {name: (m["coverage"], m["interval_score"]) for name, m in metrics.items()}
    )
    wins = conformal.engine_wins(points.units, points.true_rul, *intervals.values())
    print(intervals_report.format_choice(metrics, chosen, wins), end="\n\n")

    config_files = [BASELINES_PATH, GBM_PATH]
    if chosen is not None:
        save_config(build_config(checked, chosen, split_q, cqr.q), args.force)
        config_files.append(CONFIG_PATH)

    common = {
        "alpha": ALPHA,
        "rank": rank,
        "n_calibration": scores.size,
        "n_validation_points": len(points),
        "cap": cap_label(s.cap),
        "k": s.k,
        "learning_rate": s.learning_rate,
        "max_leaf_nodes": s.max_leaf_nodes,
        "sklearn_version": sklearn.__version__,
        "chosen_method": chosen or "none",
    }
    for name in intervals:
        extra = {}
        if name == conformal.CQR:
            extra = {
                "raw_crossed_calibration": float(cqr.raw_crossed_calibration),
                "raw_crossed_validation": float(cqr.raw_crossed_scored),
                "collapsed_validation": float(cqr.collapsed_scored),
            }
        intervals_report.log_method(
            name,
            {**metrics[name], "conformal_q": quantile_of[name], **extra},
            common,
            config_files,
        )
    print("\nValidation only, not a held-out result. Unreproduced until you rerun it.")
    return 0 if chosen is not None else 1


if __name__ == "__main__":
    sys.exit(main())
