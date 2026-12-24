"""Stage 3 coverage on the official FD001 test set: its second use. Run it once.

Usage:
    uv run python scripts/final_eval_coverage_fd001.py --rehearse    # validation cuts
    uv run python scripts/final_eval_coverage_fd001.py               # the one test run

Refits the point model and the two quantile models as configs/rul_gbm.json and
configs/rul_intervals.json say, and proves they are the chosen ones before any test file is
read. Then scores the 100 test engines at their last recorded cycle: coverage, width and interval
score of CQR and split conformal, the lower-bound rule (report only) and the Stage 3 exit
verdict. Writes reports/stage3_test_coverage.md (never overwritten) and logs to the MLflow
experiment fd001-coverage-test.

Refuses, before any test file is read, on: a dirty git tree, an existing report, a changed frozen
file or config hash, a library or model-argument mismatch, or a refit that does not reproduce the
selection-time RMSE, split_q, cqr_q or the logged validation intervals. Nothing is chosen or
changed here. --rehearse uses the same code path on the frozen validation cuts: no test file, no
report, no MLflow runs, no clean-tree requirement.
"""

from __future__ import annotations

import argparse
import datetime
import sys

import numpy as np
import sklearn

from telltale.config import CMAPSS_RAW_DIR, CONFIGS_DIR, PROJECT_ROOT, SPLITS_DIR
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.data.final_test import load_final_test
from telltale.data.skab_source import sha256_file
from telltale.eval.tracking import config_hashes, git_state, verified_hashes
from telltale.rul import conformal, coverage_eval, intervals_report, lower_bound
from telltale.rul import final_eval as fe
from telltale.rul.baseline_config import read_baselines_config
from telltale.rul.baselines import cap_label, select_engines
from telltale.rul.features import fit_feature_spec
from telltale.rul.gbm_config import read_gbm_config
from telltale.rul.interval_config import read_intervals_config

BASELINES_PATH = CONFIGS_DIR / "rul_baselines.json"
GBM_PATH = CONFIGS_DIR / "rul_gbm.json"
INTERVALS_PATH = CONFIGS_DIR / "rul_intervals.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "stage3_test_coverage.md"


class Refused(RuntimeError):
    """A check failed; no test file has been read."""


def refuse_if(problems: list[str]) -> None:
    if problems:
        raise Refused("\n".join(f"  - {p}" for p in problems))


def run(rehearse: bool) -> None:
    # 1. Repository state and the once-only guard.
    git = git_state()
    if not rehearse:
        if git.dirty:
            refuse_if(["git tree is not clean: commit the code first."])
        if REPORT_PATH.exists():
            refuse_if([f"{REPORT_PATH.name} already exists: the test run happens once."])

    # 2. Frozen files, configs, library.
    verified_hashes()  # raises if a frozen file differs from manifest_hashes.json
    manifest_path = SPLITS_DIR / splits.manifest_filename(splits.FD001)
    cuts_path = SPLITS_DIR / cuts_module.CUTS_FILENAME
    calibration_path = SPLITS_DIR / cuts_module.CALIBRATION_CUTS_FILENAME
    manifest = splits.load_manifest(manifest_path, None)
    manifest_sha = splits.manifest_sha256(manifest_path)
    baselines, gbm = read_baselines_config(BASELINES_PATH), read_gbm_config(GBM_PATH)
    intervals_config = read_intervals_config(INTERVALS_PATH)
    file_hashes = {
        "manifest": manifest_sha,
        "cuts": splits.manifest_sha256(cuts_path),
        "calibration_cuts": splits.manifest_sha256(calibration_path),
        "baselines_config": sha256_file(BASELINES_PATH),
        "gbm_config": sha256_file(GBM_PATH),
    }
    refuse_if(
        fe.check_hashes(
            baselines, gbm, manifest_sha, file_hashes["cuts"], file_hashes["baselines_config"]
        )
        + fe.check_settings(baselines, gbm, sklearn.__version__)
        + lower_bound.check_intervals_config(
            intervals_config, gbm, file_hashes, sklearn.__version__
        )
    )
    config_files = [BASELINES_PATH, GBM_PATH, INTERVALS_PATH]
    recorded, interval_runs = lower_bound.recorded_intervals(
        config_hashes(config_files), intervals_config.cqr_q
    )

    # 3. Training file only: refit and reproduce everything that was logged.
    train = load_cmapss("FD001", "train", CMAPSS_RAW_DIR)
    lifetimes = {int(u): int(v) for u, v in engine_lifetimes(train).items()}
    cuts_doc = cuts_module.load_cuts(cuts_path, manifest, lifetimes, manifest_sha)
    calibration_doc = cuts_module.load_cuts(calibration_path, manifest, lifetimes, manifest_sha)
    refuse_if(conformal.check_calibration_cuts(calibration_doc))
    fit_units = splits.split_ids(manifest, "fit")
    validation_units = splits.split_ids(manifest, "validation")
    # The models are fitted without the calibration engines.
    frame = select_engines(train, fit_units, validation_units)
    spec = fit_feature_spec(frame, fit_units)
    models = fe.refit_models(frame, fit_units, spec, baselines, gbm)
    refuse_if(fe.check_features(spec, baselines, gbm, models.constant))
    s = models.settings

    val_points = fe.cut_points_of(cuts_module.cut_points(cuts_doc), lifetimes)
    validation_frame = frame[frame["unit"].isin(validation_units)]
    val_point = fe.predict_models(models, validation_frame, val_points)[fe.GBM]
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
    rmse = fe.score_models({fe.GBM: val_point}, val_points.true_rul)[fe.GBM].rmse
    refuse_if(fe.check_reproduction(fe.GBM, rmse, selection_time))

    quantile_models = conformal.fit_quantile_models(frame, fit_units, spec, s)

    def quantiles(source, points):
        return conformal.predict_quantiles(quantile_models, spec, s.k, source, points)

    calibration_cuts = cuts_module.cut_points(calibration_doc)
    cal_points = fe.cut_points_of(calibration_cuts, lifetimes)
    split_q = conformal.conformal_quantile(
        conformal.calibration_scores(models, train, calibration_cuts, lifetimes)
    )
    cal_low, cal_high = quantiles(train, cal_points)
    cqr = conformal.calibrate_cqr(
        cal_low, cal_high, cal_points.true_rul, *quantiles(frame, val_points)
    )
    refuse_if(
        coverage_eval.check_quantiles(split_q, cqr.q, intervals_config)
        + lower_bound.check_interval_reproduction(
            intervals_report.method_metrics(cqr.lower, cqr.upper, val_points.true_rul), recorded
        )
    )
    checks = [
        "frozen files and config hashes match; scikit-learn and model arguments match",
        f"rul_intervals.json matches the hash logged by runs "
        f"{', '.join(r[:8] for r in interval_runs)}",
        f"point model validation RMSE equals the selection-time value (run {gbm_run[:8]})",
        "split_q and cqr_q reproduced on the calibration cuts",
        "CQR validation coverage, width and interval score reproduced",
    ]

    # 4. Only now are the scored engines loaded: the test set, or the validation cuts.
    if rehearse:
        scored, points = validation_frame, val_points
    else:
        scored = load_final_test()
        points = fe.last_cycle_points(scored)
    point = np.asarray(fe.predict_models(models, scored, points)[fe.GBM], dtype=float)
    low, high, _ = conformal.sort_quantiles(*quantiles(scored, points))
    lower, upper, _ = conformal.cqr_intervals(low, high, intervals_config.cqr_q)
    intervals = {
        conformal.CQR: (lower, upper),
        conformal.SPLIT: conformal.split_intervals(point, intervals_config.split_q),
    }
    estimates = {lower_bound.POINT: point, lower_bound.BOUND: lower}

    what = (
        "REHEARSAL on validation cuts: not a result"
        if rehearse
        else f"the official test set, last cycle of each of {len(points)} engines"
    )
    header = [
        f"- scored: **{what}**",
        f"- **{coverage_eval.SECOND_USE.capitalize()}**: its point metrics were reported in "
        "Stage 2. Rule A and the split conformal row were already implied by the Stage 2 report "
        "(the point model's error on every engine); only CQR and rule B are new.",
        f"- date: {datetime.date.today().isoformat()}; git commit: {git.commit}",
        f"- scikit-learn {sklearn.__version__}; points scored: {len(points)}",
        f"- configs/rul_intervals.json SHA-256: `{sha256_file(INTERVALS_PATH)}`",
        f"- configs/rul_gbm.json SHA-256: `{file_hashes['gbm_config']}`",
        f"- split q {intervals_config.split_q:.2f} cycles; CQR Q "
        f"{intervals_config.cqr_q:+.2f} cycles",
        "- nothing was chosen or changed in this run.",
        "",
        "## Checks passed before scoring",
        *(f"- {line}" for line in checks),
    ]
    title = "Stage 3: FD001 interval coverage"
    if rehearse:
        title = f"REHEARSAL, not a result. {title}"
    text = coverage_eval.format_report(
        title, header, intervals, estimates, points.true_rul, points.observed
    )
    print(text)
    if rehearse:
        print("\n*** REHEARSAL on validation cuts: nothing logged, nothing written ***")
        return

    # 5. MLflow, then the report, written last and never overwritten.
    common = {
        "git_commit_scored": git.commit,
        "sklearn_version": sklearn.__version__,
        "n_test_engines": len(points),
        "cqr_q": intervals_config.cqr_q,
        "split_q": intervals_config.split_q,
        "test_set_use": 2,
    }
    coverage_eval.log_run(
        intervals, estimates, points.true_rul, points.observed, common, config_files
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
    print(f"\nWrote {REPORT_PATH}. Commit it; do not rerun.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rehearse", action="store_true", help="score validation cuts; no report")
    args = parser.parse_args(argv)
    try:
        run(args.rehearse)
    except (Refused, fe.SelectionRecordError, lower_bound.IntervalRecordError) as refusal:
        print(f"REFUSED. No test file was read. Problems:\n{refusal}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
