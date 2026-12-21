"""Prediction intervals for the Stage 2 gradient boosting model, scored on the validation cuts.

Usage:
    uv run python scripts/select_rul_intervals.py

Refits the model on the fit engines exactly as configs/rul_gbm.json says and proves it is the
selected one (config hashes, library and model arguments, kept columns, and the validation RMSE
logged at selection time). Calibrates on one cut per calibration engine, then reports coverage,
width and interval score at the frozen validation cuts, and logs the run to the MLflow
experiment fd001-intervals. Validation numbers are selection evidence, not held-out results.
The test split is not loaded.
"""

from __future__ import annotations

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

BASELINES_PATH = CONFIGS_DIR / "rul_baselines.json"
GBM_PATH = CONFIGS_DIR / "rul_gbm.json"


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
    )


def main() -> int:
    try:
        checked = load_checked()
    except Refused as refusal:
        print(f"REFUSED. Nothing was calibrated or scored. Problems:\n{refusal}")
        return 1
    points = checked.val_points

    scores = conformal.calibration_scores(
        checked.models, checked.train, checked.calibration_cuts, checked.lifetimes
    )
    q = conformal.conformal_quantile(scores, ALPHA)
    rank = conformal.conformal_rank(scores.size, ALPHA)
    lower, upper = conformal.split_intervals(checked.val_predictions, q)

    print(f"\nSplit conformal: half-width q = {q:.2f} cycles (rank {rank} of {scores.size}).\n")
    print(
        intervals_report.format_method(
            "Split conformal, validation cuts", lower, upper, points.true_rul, points.observed
        )
    )
    s = checked.models.settings
    intervals_report.log_method(
        "split_conformal",
        {**intervals_report.method_metrics(lower, upper, points.true_rul), "conformal_q": q},
        {
            "alpha": ALPHA,
            "rank": rank,
            "n_calibration": scores.size,
            "n_validation_points": len(points),
            "cap": cap_label(s.cap),
            "k": s.k,
            "learning_rate": s.learning_rate,
            "max_leaf_nodes": s.max_leaf_nodes,
            "sklearn_version": sklearn.__version__,
        },
        [BASELINES_PATH, GBM_PATH],
    )
    print("\nValidation only, not a held-out result. Unreproduced until you rerun it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
