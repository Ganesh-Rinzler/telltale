"""Validation-only report of the two FD001 interval methods, recomputed from the committed configs.

The report puts coverage, width and interval score of split conformal and CQR at the 100 frozen
validation cuts next to the one-time test report. Nothing is chosen and no config is written: the
conformal quantiles are read from configs/rul_intervals.json, and the run refuses unless
recomputing them on the 20 calibration cuts gives the same values (which also proves the refit
models are the ones that were configured). Data read: FD001 training files only. There is no code
path to a test file here, and tests/test_validation_intervals.py checks that.

Every number in the report is computed in this run. MLflow is an optional cross-check: if the
local store exists, the result is compared and printed and the report says that the check ran; a
missing store does not stop the run, and no figure ever comes from it.
"""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sklearn
from numpy.typing import ArrayLike

from telltale.config import CMAPSS_RAW_DIR, CONFIGS_DIR, MLRUNS_DIR, PROJECT_ROOT, SPLITS_DIR
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.data.skab_source import sha256_file
from telltale.eval.tracking import config_hashes, git_state, tracked_run, verified_hashes
from telltale.rul import conformal, coverage_eval, intervals_report, lower_bound
from telltale.rul import final_eval as fe
from telltale.rul.baseline_config import read_baselines_config
from telltale.rul.baselines import cap_label, select_engines
from telltale.rul.features import fit_feature_spec
from telltale.rul.gbm_config import read_gbm_config
from telltale.rul.interval_config import read_intervals_config

EXPERIMENT = "fd001-validation-intervals"
BASELINES_PATH = CONFIGS_DIR / "rul_baselines.json"
GBM_PATH = CONFIGS_DIR / "rul_gbm.json"
INTERVALS_PATH = CONFIGS_DIR / "rul_intervals.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "stage3_validation_intervals.md"
STORE_FILE = "mlflow.db"


class Refused(RuntimeError):
    """A check failed; nothing was scored, logged or written."""


def refuse_if(problems: list[str]) -> None:
    if problems:
        raise Refused("\n".join(f"  - {p}" for p in problems))


# --- optional MLflow cross-check ---


@dataclass(frozen=True)
class CrossCheck:
    """Whether the optional MLflow comparison ran, and what it found (one line per comparison)."""

    ran: bool
    lines: tuple[str, ...]

    @property
    def agrees(self) -> bool:
        return self.ran and all(line.startswith("agrees") for line in self.lines)


def mlflow_cross_check(
    point_rmse: float,
    cqr_metrics: Mapping[str, float],
    gbm_params: Mapping[str, object],
    selection_files: Sequence[Path],
    interval_files: Sequence[Path],
    cqr_q: float,
    store_dir: Path = MLRUNS_DIR,
) -> CrossCheck:
    """Compare this run with what was logged at selection time. Never raises, never creates a store.

    Two comparisons: the point model's validation RMSE with the selection-time run, and CQR's
    coverage, width and interval score with the logged CQR validation runs.
    """
    if not (Path(store_dir) / STORE_FILE).is_file():
        return CrossCheck(False, (f"not run: no MLflow store at {Path(store_dir).name}/",))
    lines = []
    try:
        selection_time, run_id = fe.selection_rmse(
            "fd001-gbm",
            gbm_params,
            config_hashes(selection_files),
            tuple(p.name for p in selection_files),
            store_dir,
        )
        problems = fe.check_reproduction(fe.GBM, point_rmse, selection_time)
        lines.append(
            f"agrees: point model validation RMSE equals the selection-time value (run "
            f"{run_id[:8]})"
            if not problems
            else f"DIFFERS: {problems[0].strip()}"
        )
    except fe.SelectionRecordError as error:
        lines.append(f"no usable record of the point model selection: {error}")
    try:
        recorded, run_ids = lower_bound.recorded_intervals(
            config_hashes(interval_files), cqr_q, store_dir
        )
        problems = lower_bound.check_interval_reproduction(cqr_metrics, recorded)
        lines.append(
            "agrees: CQR coverage, width and interval score equal the logged validation runs "
            f"({', '.join(r[:8] for r in run_ids)})"
            if not problems
            else f"DIFFERS: {'; '.join(p.strip() for p in problems)}"
        )
    except lower_bound.IntervalRecordError as error:
        lines.append(f"no usable record of the CQR validation runs: {error}")
    return CrossCheck(True, tuple(lines))


# --- report ---


def format_report(
    header: Sequence[str],
    intervals: Mapping[str, tuple[ArrayLike, ArrayLike]],
    true: ArrayLike,
    observed: ArrayLike,
) -> str:
    """The report as Markdown: the header, then one table per method (the test report's columns)."""
    out = ["# Stage 3: FD001 interval coverage, VALIDATION ONLY", "", *header, ""]
    for method, (lower, upper) in intervals.items():
        out += [f"## Intervals: {coverage_eval.METHOD_NAMES[method]}", ""]
        out += [*coverage_eval.interval_rows(lower, upper, true, observed), ""]
    out += [
        "Target coverage 90%. Late miss: truth below the lower bound; early miss: truth above the "
        "upper bound. Interval score: lower is better. Scored against the uncapped true RUL.",
        "",
        "These validation cuts chose the point model and the interval method, and the 100 points "
        "come from 20 engines and are correlated, so coverage here is probably flattered and is "
        "not a held-out result. The held-out counterpart is `reports/stage3_test_coverage.md` "
        "(second use of the test set); the two are not combined.",
    ]
    return "\n".join(out)


def save_report_exclusive(text: str, path: Path) -> None:
    """Write the report; raise FileExistsError if it exists (never overwritten)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")


def log_runs(
    intervals: Mapping[str, tuple[ArrayLike, ArrayLike]],
    true: ArrayLike,
    params: Mapping[str, object],
    config_files: Sequence[Path],
) -> None:
    """One validation run per method."""
    for method, (lower, upper) in intervals.items():
        with tracked_run(
            EXPERIMENT, "validation", {**params, "method": method}, config_files=config_files
        ) as run:
            run.log_metrics(intervals_report.method_metrics(lower, upper, true))


# --- the run ---


def run(
    print_only: bool,
    report_path: Path = REPORT_PATH,
    store_dir: Path = MLRUNS_DIR,
) -> str:
    """Check, refit, score at the validation cuts, and return the report text.

    Unless print_only: refuses on a dirty git tree or an existing report before anything is read,
    then logs one MLflow run per method and writes the report (exclusive create) last.
    """
    git = git_state()
    if not print_only:
        if git.dirty:
            refuse_if(["git tree is not clean: commit the code first."])
        if report_path.exists():
            refuse_if([f"{report_path.name} already exists and is never overwritten."])

    verified_hashes()  # raises if a frozen file differs from manifest_hashes.json
    manifest_path = SPLITS_DIR / splits.manifest_filename(splits.FD001)
    cuts_path = SPLITS_DIR / cuts_module.CUTS_FILENAME
    calibration_path = SPLITS_DIR / cuts_module.CALIBRATION_CUTS_FILENAME
    manifest = splits.load_manifest(manifest_path, None)
    baselines, gbm = read_baselines_config(BASELINES_PATH), read_gbm_config(GBM_PATH)
    config = read_intervals_config(INTERVALS_PATH)
    file_hashes = {
        "manifest": splits.manifest_sha256(manifest_path),
        "cuts": splits.manifest_sha256(cuts_path),
        "calibration_cuts": splits.manifest_sha256(calibration_path),
        "baselines_config": sha256_file(BASELINES_PATH),
        "gbm_config": sha256_file(GBM_PATH),
    }
    refuse_if(
        fe.check_hashes(
            baselines,
            gbm,
            file_hashes["manifest"],
            file_hashes["cuts"],
            file_hashes["baselines_config"],
        )
        + fe.check_settings(baselines, gbm, sklearn.__version__)
        + lower_bound.check_intervals_config(config, gbm, file_hashes, sklearn.__version__)
    )

    # Training file only. The models see fit engines; calibration engines are used only below.
    train = load_cmapss("FD001", "train", CMAPSS_RAW_DIR)
    lifetimes = {int(u): int(v) for u, v in engine_lifetimes(train).items()}
    cuts_doc = cuts_module.load_cuts(cuts_path, manifest, lifetimes, file_hashes["manifest"])
    calibration_doc = cuts_module.load_cuts(
        calibration_path, manifest, lifetimes, file_hashes["manifest"]
    )
    refuse_if(conformal.check_calibration_cuts(calibration_doc))
    fit_units = splits.split_ids(manifest, "fit")
    validation_units = splits.split_ids(manifest, "validation")
    frame = select_engines(train, fit_units, validation_units)
    spec = fit_feature_spec(frame, fit_units)
    models = fe.refit_models(frame, fit_units, spec, baselines, gbm)
    refuse_if(fe.check_features(spec, baselines, gbm, models.constant))
    s = models.settings

    # Recompute both conformal quantiles on the calibration cuts; they must equal the config.
    calibration_cuts = cuts_module.cut_points(calibration_doc)
    cal_points = fe.cut_points_of(calibration_cuts, lifetimes)
    split_q = conformal.conformal_quantile(
        conformal.calibration_scores(models, train, calibration_cuts, lifetimes)
    )
    quantile_models = conformal.fit_quantile_models(frame, fit_units, spec, s)
    cal_low, cal_high = conformal.predict_quantiles(quantile_models, spec, s.k, train, cal_points)
    points = fe.cut_points_of(cuts_module.cut_points(cuts_doc), lifetimes)
    val_low, val_high = conformal.predict_quantiles(quantile_models, spec, s.k, frame, points)
    cqr = conformal.calibrate_cqr(cal_low, cal_high, cal_points.true_rul, val_low, val_high)
    refuse_if(coverage_eval.check_quantiles(split_q, cqr.q, config))
    print(
        "Checks passed: hashes, settings and features match; split_q and cqr_q recomputed on the "
        "calibration cuts equal the config."
    )

    # Score the validation cuts with the configured quantiles.
    validation_frame = frame[frame["unit"].isin(validation_units)]
    point = np.asarray(fe.predict_models(models, validation_frame, points)[fe.GBM], dtype=float)
    low, high, _ = conformal.sort_quantiles(val_low, val_high)
    lower, upper, _ = conformal.cqr_intervals(low, high, config.cqr_q)
    intervals = {
        conformal.CQR: (lower, upper),
        conformal.SPLIT: conformal.split_intervals(point, config.split_q),
    }

    selection_files = [BASELINES_PATH, GBM_PATH]
    config_files = [*selection_files, INTERVALS_PATH]
    cross = mlflow_cross_check(
        fe.score_models({fe.GBM: point}, points.true_rul)[fe.GBM].rmse,
        intervals_report.method_metrics(lower, upper, points.true_rul),
        {
            "cap": cap_label(s.cap),
            "k": s.k,
            "learning_rate": s.learning_rate,
            "max_leaf_nodes": s.max_leaf_nodes,
        },
        selection_files,
        config_files,
        config.cqr_q,
        store_dir,
    )
    for line in cross.lines:
        print(f"MLflow cross-check: {line}")
    if cross.ran and not cross.agrees:
        print("WARNING: the MLflow cross-check did not agree; read the lines above.")

    header = [
        f"- **validation only**: {len(points)} frozen cuts of {len(validation_units)} validation "
        "engines; the official test set and the calibration engines' scores are not used here "
        "(calibration cuts only recompute the conformal quantiles, which must equal the config)",
        f"- date: {datetime.date.today().isoformat()}; git commit: {git.commit}; "
        f"git_dirty: {str(git.dirty).lower()}",
        f"- scikit-learn {sklearn.__version__}; points scored: {len(points)}",
        f"- configs/rul_intervals.json SHA-256: `{sha256_file(INTERVALS_PATH)}`",
        f"- configs/rul_gbm.json SHA-256: `{file_hashes['gbm_config']}`",
        f"- configs/rul_baselines.json SHA-256: `{file_hashes['baselines_config']}`",
        f"- FD001 manifest SHA-256: `{file_hashes['manifest']}`; validation cuts: "
        f"`{file_hashes['cuts']}`; calibration cuts: `{file_hashes['calibration_cuts']}`",
        f"- split q {config.split_q:.2f} cycles; CQR Q {config.cqr_q:+.2f} cycles "
        "(from the config; recomputed in this run and equal)",
        f"- interval method chosen on validation, per the config: {config.chosen_method}",
        "- nothing was chosen or changed in this run.",
        "- every number below is computed in this run; none is read from MLflow",
        "- MLflow cross-check (optional): " + ("ran" if cross.ran else cross.lines[0]),
        *(f"    - {line}" for line in cross.lines if cross.ran),
    ]
    text = format_report(header, intervals, points.true_rul, points.observed)
    print(text)

    if print_only:
        print("\nPRINT ONLY: nothing was logged or written.")
        return text
    log_runs(
        intervals,
        points.true_rul,
        {
            "cap": cap_label(s.cap),
            "k": s.k,
            "learning_rate": s.learning_rate,
            "max_leaf_nodes": s.max_leaf_nodes,
            "alpha": config.alpha,
            "split_q": config.split_q,
            "cqr_q": config.cqr_q,
            "n_validation_points": len(points),
            "sklearn_version": sklearn.__version__,
            "mlflow_cross_check": "ran" if cross.ran else "not run",
        },
        config_files,
    )
    save_report_exclusive(text, report_path)
    print(
        f"\nWrote {report_path}. Validation only, not a held-out result. Unreproduced until you "
        "rerun it."
    )
    return text
