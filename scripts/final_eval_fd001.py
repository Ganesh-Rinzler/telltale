"""Final evaluation of the frozen FD001 RUL models on the official test set. Run it once.

Usage:
    uv run python scripts/final_eval_fd001.py --rehearse    # validation cuts, any number of times
    uv run python scripts/final_eval_fd001.py               # the one test run

Refits the constant, linear regression and gradient boosting from the fit engines exactly as
configs/rul_baselines.json and configs/rul_gbm.json say, proves the refits reproduce their
selection-time validation RMSE (from the local MLflow store), and only then loads the 100 official
test engines through telltale.data.final_test.load_final_test. Each engine is scored at its last
recorded cycle against the official, uncapped true RUL. Writes reports/stage2_test_results.md
(never overwritten) and logs three runs to the MLflow experiment fd001-final-test.

Refuses, before any test file is read, on: a dirty git tree, an existing report, a changed frozen
file or config hash, a scikit-learn version or model-argument mismatch, kept columns or constant
that differ, or a validation RMSE that differs from its selection-time value. Nothing is chosen
or changed here. --rehearse uses the same code path on the frozen validation cuts: no test file,
no report, no MLflow runs, no clean-tree requirement.
"""

from __future__ import annotations

import argparse
import datetime
import sys

import sklearn

from telltale.config import CMAPSS_RAW_DIR, CONFIGS_DIR, PROJECT_ROOT, SPLITS_DIR
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.data.final_test import load_final_test
from telltale.data.skab_source import sha256_file
from telltale.eval.tracking import config_hashes, git_state, verified_hashes
from telltale.rul import final_eval as fe
from telltale.rul.baseline_config import read_baselines_config
from telltale.rul.baselines import cap_label, select_engines
from telltale.rul.features import fit_feature_spec
from telltale.rul.gbm_config import read_gbm_config

REPORT_PATH = PROJECT_ROOT / "reports" / "stage2_test_results.md"
BASELINES_PATH = CONFIGS_DIR / "rul_baselines.json"
GBM_PATH = CONFIGS_DIR / "rul_gbm.json"


def fail(problems: list[str]) -> int:
    print("REFUSED. Nothing was scored on test files. Problems:")
    for problem in problems:
        print(f"  - {problem}")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rehearse", action="store_true", help="score validation cuts; no report")
    rehearse = parser.parse_args(argv).rehearse
    checks: list[str] = []

    # 1. Repository state and the once-only guard.
    git = git_state()
    if not rehearse:
        if git.dirty:
            return fail(["git tree is not clean: commit the code first."])
        if REPORT_PATH.exists():
            return fail([f"{REPORT_PATH.name} already exists: the test run happens once."])
    checks.append("git tree clean" if not git.dirty else "git tree NOT clean (rehearsal only)")
    recorded = verified_hashes()  # raises if a frozen file differs from manifest_hashes.json
    checks.append("frozen files in data/splits/ match manifest_hashes.json")

    # 2. Configs against the frozen files, the library and the code.
    manifest_path = SPLITS_DIR / splits.manifest_filename(splits.FD001)
    cuts_path = SPLITS_DIR / cuts_module.CUTS_FILENAME
    manifest = splits.load_manifest(manifest_path, None)
    manifest_sha, cuts_sha = (
        splits.manifest_sha256(manifest_path),
        splits.manifest_sha256(cuts_path),
    )
    baselines, gbm = read_baselines_config(BASELINES_PATH), read_gbm_config(GBM_PATH)
    problems = fe.check_hashes(baselines, gbm, manifest_sha, cuts_sha, sha256_file(BASELINES_PATH))
    problems += fe.check_settings(baselines, gbm, sklearn.__version__)
    if problems:
        return fail(problems)
    checks.append("config hashes match the frozen files and the baselines config as it stands")
    checks.append(f"scikit-learn {sklearn.__version__}, model arguments and feature settings match")

    # 3. Training file only: refit, then the reproduction check on the validation cuts.
    fit_units = splits.split_ids(manifest, "fit")
    validation_units = splits.split_ids(manifest, "validation")
    train = select_engines(
        load_cmapss("FD001", "train", CMAPSS_RAW_DIR), fit_units, validation_units
    )
    lifetimes = {int(u): int(v) for u, v in engine_lifetimes(train).items()}
    cuts_doc = cuts_module.load_cuts(cuts_path, manifest, lifetimes, manifest_sha256=manifest_sha)
    spec = fit_feature_spec(train, fit_units)
    models = fe.refit_models(train, fit_units, spec, baselines, gbm)
    problems = fe.check_features(spec, baselines, gbm, models.constant)
    if problems:
        return fail(problems)
    checks.append("kept columns re-derived on the fit engines and the constant refit match")

    validation_frame = train[train["unit"].isin(validation_units)]
    val_points = fe.cut_points_of(cuts_module.cut_points(cuts_doc), lifetimes)
    val_scores = fe.score_models(
        fe.predict_models(models, validation_frame, val_points), val_points.true_rul
    )
    now = config_hashes([BASELINES_PATH, GBM_PATH])
    lookups = {
        fe.CONSTANT: (
            "fd001-baselines",
            {"baseline": "constant", "cap": cap_label(models.constant.cap)},
            (),
        ),
        fe.LINEAR: (
            "fd001-baselines",
            {"baseline": "linear_regression", "cap": cap_label(models.linear.cap)},
            (),
        ),
        fe.GBM: (
            "fd001-gbm",
            {
                "cap": cap_label(models.settings.cap),
                "k": models.settings.k,
                "learning_rate": models.settings.learning_rate,
                "max_leaf_nodes": models.settings.max_leaf_nodes,
            },
            (BASELINES_PATH.name, GBM_PATH.name),
        ),
    }
    problems = []
    for name, (experiment, params, required) in lookups.items():
        try:
            selection_time, run_id = fe.selection_rmse(experiment, params, now, required)
        except fe.SelectionRecordError as error:
            problems.append(str(error))
            continue
        problems += fe.check_reproduction(name, val_scores[name].rmse, selection_time)
        checks.append(
            f"{name}: validation RMSE of the refit {val_scores[name].rmse:.6f} equals the "
            f"selection-time {selection_time:.6f} (MLflow run {run_id[:8]})"
        )
    if problems:
        return fail(problems)

    # 4. Only now are the scored engines loaded: the official test set, or validation cuts.
    if rehearse:
        frame, points, split = validation_frame, val_points, "validation cuts"
    else:
        frame = load_final_test()
        points, split = fe.last_cycle_points(frame), "official test set, last cycle of each engine"
    predictions = fe.predict_models(models, frame, points)
    scores = fe.score_models(predictions, points.true_rul)
    verdict = fe.exit_verdict(scores)
    names = fe.model_names(models)

    header = [
        f"- scored: **{split}**" + (" (REHEARSAL: not a result)" if rehearse else ""),
        f"- date: {datetime.date.today().isoformat()}; git commit: {git.commit}",
        f"- scikit-learn {sklearn.__version__}; manifest sha256 {recorded[manifest_path.name]}",
        f"- configs: {BASELINES_PATH.name}, {GBM_PATH.name}; points scored: {len(points)}",
        "- chosen settings: " + "; ".join(names[m] for m in fe.MODEL_ORDER),
        "- nothing was chosen or changed in this run.",
    ]
    text = fe.format_report(
        header, checks, names, models.constant.value, points, predictions, verdict
    )
    print(("\n*** REHEARSAL on validation cuts: not a result ***\n\n" if rehearse else "") + text)
    if rehearse:
        print("\n*** REHEARSAL: nothing logged, nothing written ***")
        return 0

    # 5. MLflow (one run per model), then the report, written last and never overwritten.
    common = {
        "git_commit_scored": git.commit,
        "sklearn_version": sklearn.__version__,
        "n_test_engines": len(points),
    }
    fe.log_final(
        models, names, points, predictions, scores, verdict, common, [BASELINES_PATH, GBM_PATH]
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
    print(f"\nWrote {REPORT_PATH}. Commit it; do not rerun.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
