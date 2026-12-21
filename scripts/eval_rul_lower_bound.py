"""Compare acting on the point prediction with acting on the CQR lower bound, on validation.

Usage:
    uv run python scripts/eval_rul_lower_bound.py [--force]

Refits the point model and the two quantile models on the fit engines exactly as
configs/rul_gbm.json and configs/rul_intervals.json say, and refuses unless both reproduce what
was logged when they were chosen. Then scores the two fixed rules at the frozen validation cuts,
prints the report, writes reports/stage3_lower_bound_validation.md (compared, not rewritten, if
it exists, unless --force) and logs one run per rule to the MLflow experiment fd001-lower-bound.
Nothing is chosen or changed. Calibration engines and the test split are not used.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import sklearn

from telltale.config import CMAPSS_RAW_DIR, CONFIGS_DIR, PROJECT_ROOT, SPLITS_DIR
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.data.skab_source import sha256_file
from telltale.eval.tracking import config_hashes, verified_hashes
from telltale.rul import conformal, intervals_report, lower_bound
from telltale.rul import final_eval as fe
from telltale.rul.baseline_config import read_baselines_config
from telltale.rul.baselines import cap_label, select_engines
from telltale.rul.features import fit_feature_spec
from telltale.rul.gbm_config import read_gbm_config
from telltale.rul.interval_config import read_intervals_config

BASELINES_PATH = CONFIGS_DIR / "rul_baselines.json"
GBM_PATH = CONFIGS_DIR / "rul_gbm.json"
INTERVALS_PATH = CONFIGS_DIR / "rul_intervals.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "stage3_lower_bound_validation.md"


class Refused(RuntimeError):
    """A check failed; nothing is scored."""


def refuse_if(problems: list[str]) -> None:
    if problems:
        raise Refused("\n".join(f"  - {p}" for p in problems))


def run(force: bool) -> None:
    verified_hashes()  # raises if a frozen file differs from manifest_hashes.json
    manifest_path = SPLITS_DIR / splits.manifest_filename(splits.FD001)
    cuts_path = SPLITS_DIR / cuts_module.CUTS_FILENAME
    manifest = splits.load_manifest(manifest_path, None)
    manifest_sha = splits.manifest_sha256(manifest_path)
    baselines, gbm = read_baselines_config(BASELINES_PATH), read_gbm_config(GBM_PATH)
    intervals = read_intervals_config(INTERVALS_PATH)
    file_hashes = {
        "manifest": manifest_sha,
        "cuts": splits.manifest_sha256(cuts_path),
        "calibration_cuts": splits.manifest_sha256(
            SPLITS_DIR / cuts_module.CALIBRATION_CUTS_FILENAME
        ),
        "baselines_config": sha256_file(BASELINES_PATH),
        "gbm_config": sha256_file(GBM_PATH),
    }
    refuse_if(
        fe.check_hashes(
            baselines, gbm, manifest_sha, file_hashes["cuts"], file_hashes["baselines_config"]
        )
        + fe.check_settings(baselines, gbm, sklearn.__version__)
        + lower_bound.check_intervals_config(intervals, gbm, file_hashes, sklearn.__version__)
    )
    config_files = [BASELINES_PATH, GBM_PATH, INTERVALS_PATH]
    recorded, interval_runs = lower_bound.recorded_intervals(
        config_hashes(config_files), intervals.cqr_q
    )

    # Fit and validation engines only; the rows of every other engine are dropped on loading.
    fit_units = splits.split_ids(manifest, "fit")
    validation_units = splits.split_ids(manifest, "validation")
    frame = select_engines(
        load_cmapss("FD001", "train", CMAPSS_RAW_DIR), fit_units, validation_units
    )
    lifetimes = {int(u): int(v) for u, v in engine_lifetimes(frame).items()}
    cuts_doc = cuts_module.load_cuts(cuts_path, manifest, lifetimes, manifest_sha)
    points = fe.cut_points_of(cuts_module.cut_points(cuts_doc), lifetimes)

    spec = fit_feature_spec(frame, fit_units)
    models = fe.refit_models(frame, fit_units, spec, baselines, gbm)
    refuse_if(fe.check_features(spec, baselines, gbm, models.constant))
    validation_frame = frame[frame["unit"].isin(validation_units)]
    point = fe.predict_models(models, validation_frame, points)[fe.GBM]
    s = models.settings
    selection_time, gbm_run = fe.selection_rmse(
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
    reproduced = fe.score_models({fe.GBM: point}, points.true_rul)[fe.GBM].rmse
    refuse_if(fe.check_reproduction(fe.GBM, reproduced, selection_time))

    quantile_models = conformal.fit_quantile_models(frame, fit_units, spec, s)
    low, high = conformal.predict_quantiles(quantile_models, spec, s.k, frame, points)
    low, high, _ = conformal.sort_quantiles(low, high)
    lower, upper, _ = conformal.cqr_intervals(low, high, intervals.cqr_q)
    refuse_if(
        lower_bound.check_interval_reproduction(
            intervals_report.method_metrics(lower, upper, points.true_rul), recorded
        )
    )
    print("Checks passed: both models reproduce what was logged when they were chosen.\n")

    estimates = {lower_bound.POINT: np.asarray(point, dtype=float), lower_bound.BOUND: lower}
    header = [
        f"Validation figures, not held-out results: {len(points)} frozen cuts of "
        f"{len(validation_units)} validation engines. These cuts chose the point model and the "
        "interval method, so both rules are probably flattered. Calibration engines and the "
        "test set are not used.",
        "",
        f"- configs/rul_intervals.json SHA-256: `{sha256_file(INTERVALS_PATH)}`",
        f"- configs/rul_gbm.json SHA-256: `{file_hashes['gbm_config']}`",
        f"- CQR correction Q: {intervals.cqr_q:+.2f} cycles",
        "- Rules fixed in advance; no tuning and no other quantile.",
    ]
    text = lower_bound.format_report(header, estimates, points.true_rul, points.observed)
    print(text)

    common = {
        "cap": cap_label(s.cap),
        "k": s.k,
        "learning_rate": s.learning_rate,
        "max_leaf_nodes": s.max_leaf_nodes,
        "cqr_q": intervals.cqr_q,
        "n_validation_points": len(points),
        "sklearn_version": sklearn.__version__,
    }
    for rule, estimate in estimates.items():
        metrics = lower_bound.run_metrics(estimate, points.true_rul, points.observed)
        lower_bound.log_rule(rule, metrics, common, config_files)
    print(lower_bound.save_report(text, REPORT_PATH, force))
    print(
        f"Proven against fd001-gbm run {gbm_run[:8]} and fd001-intervals runs "
        f"{', '.join(r[:8] for r in interval_runs)}."
    )
    print("\nValidation only, not a held-out result. Unreproduced until you rerun it.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite the saved report")
    args = parser.parse_args(argv)
    try:
        run(args.force)
    except (Refused, fe.SelectionRecordError, lower_bound.IntervalRecordError) as refusal:
        print(f"REFUSED. Nothing was scored or written. Problems:\n{refusal}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
