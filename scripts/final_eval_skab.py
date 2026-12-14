"""The one-time final evaluation on the SKAB test files (TAT-37).

Usage:
    uv run python scripts/final_eval_skab.py              # the one test run
    uv run python scripts/final_eval_skab.py --rehearse   # same code path on validation files

Loads configs/zscore.json, zscore_fixed.json and iforest.json as they are, refits the Isolation
Forest from the training files, scores the 7 test files with the three detectors (thresholds from
the configs, never recomputed) and the flag-every-row reference, prints the results and the
PASS/FAIL line for the Stage 1 exit criterion, logs MLflow runs (experiment skab-final-test) and
writes reports/stage1_test_results.md. Nothing is chosen or changed here.

Refuses, before any test file is read, if: the git tree is dirty; a frozen file changed; a config's
manifest hash differs from the recorded one; the report already exists (the "only once" guard); a
std floor, sklearn version, seed or fit setting differs from its config; or the thresholds that
selection gives on the validation files do not reproduce the configs' thresholds.

--rehearse scores the validation files instead of the test files, prints only, writes no report,
logs nothing and does not need a clean tree. Its numbers are not a result.
"""

from __future__ import annotations

import argparse
import datetime
import sys

import sklearn

from telltale.anomaly.detector_eval import evaluate_at_threshold, evaluate_scores
from telltale.anomaly.final_eval import (
    check_floor,
    check_manifest_hashes,
    check_threshold,
    check_value,
    exit_verdict,
    fixed_model_from_config,
    format_report,
    log_final,
    score_detectors,
)
from telltale.anomaly.fixed_zscore import fixed_zscore_scores
from telltale.anomaly.iforest import IForestSettings, fit_iforest, iforest_scores
from telltale.anomaly.iforest_config import read_iforest_config
from telltale.anomaly.prepare import load_frames, prepare_files, sensors_only
from telltale.anomaly.preprocess import FLOOR_FRACTION, fit_std_floor, protocol_window
from telltale.anomaly.zscore import rolling_zscore_scores
from telltale.anomaly.zscore_config import FixedZscoreConfig, read_config, read_zscore_config
from telltale.config import CONFIGS_DIR, PROJECT_ROOT, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data.splits import SKAB, load_manifest, manifest_filename, manifest_sha256, split_ids
from telltale.eval.tracking import git_state, verified_hashes

REPORT_PATH = PROJECT_ROOT / "reports" / "stage1_test_results.md"
ROLLING, FIXED, FOREST = "rolling z-score", "fixed z-score", "isolation forest"


def fail(problems: list[str]) -> int:
    print("REFUSED. Nothing was scored on test files. Problems:")
    for problem in problems:
        print(f"  - {problem}")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rehearse", action="store_true", help="score validation files; no report")
    rehearse = parser.parse_args(argv).rehearse
    checks: list[str] = []

    # 1. Repository state, frozen files, and the once-only guard.
    git = git_state()
    if not rehearse:
        if git.dirty:
            return fail(["git tree is not clean: commit the code first."])
        if REPORT_PATH.exists():
            return fail([f"{REPORT_PATH.name} already exists: the test run happens once."])
    checks.append("git tree clean" if not git.dirty else "git tree NOT clean (rehearsal only)")
    recorded = verified_hashes()  # raises if a frozen file differs from manifest_hashes.json
    checks.append("frozen files in data/splits/ match manifest_hashes.json")

    manifest_path = SPLITS_DIR / manifest_filename(SKAB)
    if manifest_sha256(manifest_path) != recorded[manifest_path.name]:
        return fail(["skab.json differs from manifest_hashes.json."])
    manifest = load_manifest(manifest_path, None)
    window_rows = protocol_window(manifest)

    # 2. Frozen configs, as they are.
    rolling_cfg = read_zscore_config(CONFIGS_DIR / "zscore.json")
    fixed_cfg = read_config(CONFIGS_DIR / "zscore_fixed.json", FixedZscoreConfig)
    forest_cfg = read_iforest_config(CONFIGS_DIR / "iforest.json")
    problems = check_manifest_hashes(
        recorded[manifest_path.name],
        {
            "zscore.json": rolling_cfg.manifest_sha256,
            "zscore_fixed.json": fixed_cfg.manifest_sha256,
            "iforest.json": forest_cfg.manifest_sha256,
        },
    )
    for name, cfg in (
        ("zscore", rolling_cfg),
        ("zscore_fixed", fixed_cfg),
        ("iforest", forest_cfg),
    ):
        problems += check_value(name, "window_rows", window_rows, cfg.window_rows)
        problems += check_value(name, "floor_fraction", FLOOR_FRACTION, cfg.floor_fraction)
    problems += check_value(
        "iforest", "sklearn_version", sklearn.__version__, forest_cfg.sklearn_version
    )
    problems += check_value(
        "iforest",
        "sampling_seed == random_state",
        forest_cfg.sampling_seed,
        forest_cfg.random_state,
    )
    problems += check_value("iforest", "contamination", "auto", forest_cfg.contamination)
    problems += check_value("iforest", "max_features", 1.0, forest_cfg.max_features)
    problems += check_value("iforest", "bootstrap", False, forest_cfg.bootstrap)
    if problems:
        return fail(problems)
    checks.append("all three configs carry the recorded manifest hash, window and floor fraction")

    # 3. Training files: std floor and the forest refit. Validation files: reproduction check.
    train_frames = load_frames(split_ids(manifest, "train"), SKAB_RAW_DIR)
    std_floor = fit_std_floor((sensors_only(f) for f in train_frames.values()), window_rows)
    fitted_floor = {sensor: float(value) for sensor, value in std_floor.items()}
    problems = check_floor("zscore_fixed", fitted_floor, fixed_cfg.std_floor)
    problems += check_floor("iforest", fitted_floor, forest_cfg.std_floor)
    if problems:
        return fail(problems)
    checks.append("std floor refit from the training files equals the configs'")

    train = prepare_files(train_frames, window_rows, std_floor)
    settings = IForestSettings(forest_cfg.k, forest_cfg.n_estimators, forest_cfg.max_samples)
    forest = fit_iforest(train, settings, seed=forest_cfg.random_state)
    problems = check_value(
        "iforest", "rows_per_file", forest.rows_per_file, forest_cfg.rows_per_file
    )

    fixed_model = fixed_model_from_config(fixed_cfg)
    scorers = {
        ROLLING: lambda s, m: rolling_zscore_scores(
            s, m, rolling_cfg.window, rolling_cfg.zscore_floor
        ),
        FIXED: lambda s, m: fixed_zscore_scores(fixed_model, s, m),
        FOREST: lambda s, m: iforest_scores(forest, s, m),
    }
    saved = {
        ROLLING: rolling_cfg.threshold,
        FIXED: fixed_cfg.threshold,
        FOREST: forest_cfg.threshold,
    }
    validation = prepare_files(
        load_frames(split_ids(manifest, "validation"), SKAB_RAW_DIR), window_rows, std_floor
    )
    val_scores, val_labels = score_detectors(validation, scorers)
    for name, threshold in saved.items():
        reproduced = evaluate_scores(val_scores[name], val_labels).threshold
        problems += check_threshold(name, reproduced, threshold)
    if problems:
        return fail(problems)
    checks.append("selection on the 7 validation files reproduces all three stored thresholds")
    checks.append(f"isolation forest refit: {forest.n_files} files x {forest.rows_per_file} rows")

    # 4. Only now are the scored files loaded: the test split, or validation for a rehearsal.
    split = "validation" if rehearse else "test"
    ids = split_ids(manifest, split)
    files = prepare_files(load_frames(ids, SKAB_RAW_DIR), window_rows, std_floor)
    scores, labels = score_detectors(files, scorers)
    results = {name: evaluate_at_threshold(scores[name], labels, saved[name]) for name in scorers}
    verdict = exit_verdict(results[FOREST], results[ROLLING])

    n_rows = sum(len(v) for v in labels.values())
    n_anomalous = int(sum(int(v.sum()) for v in labels.values()))
    header = [
        f"- split scored: **{split}**" + (" (REHEARSAL: not a result)" if rehearse else ""),
        f"- date: {datetime.date.today().isoformat()}; git commit: {git.commit}",
        f"- scikit-learn {sklearn.__version__}; manifest sha256 {recorded[manifest_path.name]}",
        f"- files ({len(ids)}): {', '.join(ids)}",
        f"- scored rows: {n_rows}; anomalous: {n_anomalous}",
        "- thresholds from the configs: "
        + "; ".join(f"{name} {value:.6f}" for name, value in saved.items()),
        "- nothing was chosen or changed in this run; plain F1 first, point-adjusted beside it.",
    ]
    text = format_report(header, checks, results, verdict)
    print(("\n*** REHEARSAL on validation files: not a result ***\n\n" if rehearse else "") + text)
    if rehearse:
        print("\n*** REHEARSAL: nothing logged, nothing written ***")
        return 0

    # 5. MLflow (one run per detector), then the report, written last and never overwritten.
    common = {
        "git_commit_scored": git.commit,
        "sklearn_version": sklearn.__version__,
        "test_files": ",".join(ids),
        "n_scored_rows": n_rows,
        "n_anomalous_rows": n_anomalous,
    }
    for name, result in results.items():
        log_final(name, result, {**common, "threshold": saved[name]})
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
    print(f"\nWrote {REPORT_PATH}. Commit it; do not rerun.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
