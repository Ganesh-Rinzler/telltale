"""Choose the rolling z-score window and threshold on the validation files.

Usage:
    uv run python scripts/select_zscore.py [--force]

For each window in WINDOWS: score the validation files, pick the threshold with the best pooled
plain F1, log one MLflow run (split="validation"), and print the results. The window with the
best pooled plain F1 wins (ties: the shorter one). The choice goes to configs/zscore.json, which
is not overwritten without --force. Only training files (std floor) and validation files are
loaded; there is no code path for the test split. Every number printed is unreproduced until
you rerun this script yourself.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from telltale.anomaly.preprocess import (
    FLOOR_FRACTION,
    fit_std_floor,
    protocol_window,
    standardize_file,
)
from telltale.anomaly.zscore import ZSCORE_FLOOR
from telltale.anomaly.zscore_config import ZscoreConfig, write_zscore_config
from telltale.anomaly.zscore_select import (
    PreparedFile,
    WindowResult,
    choose_window,
    evaluate_window,
)
from telltale.config import CONFIGS_DIR, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data.skab import LABEL_COLUMNS, load_skab_file
from telltale.data.splits import SKAB, load_manifest, manifest_filename, manifest_sha256, split_ids
from telltale.eval.tracking import tracked_run

WINDOWS = (10, 30, 60, 100)
EXPERIMENT = "skab-zscore"
CONFIG_PATH = CONFIGS_DIR / "zscore.json"


def log_window(result: WindowResult, params: dict[str, object], std_floor: pd.Series) -> None:
    """One MLflow run for one window, split=validation."""
    run_params = {
        **params,
        "window": result.window,
        "threshold": result.threshold,
        **{f"std_floor.{sensor}": value for sensor, value in std_floor.items()},
    }
    with tracked_run(EXPERIMENT, "validation", run_params) as run:
        metrics: dict[str, float] = {}
        for kind, report in (("plain", result.plain), ("adjusted", result.adjusted)):
            scores = report.pooled
            metrics |= {
                f"pooled_precision_{kind}": scores.precision,
                f"pooled_recall_{kind}": scores.recall,
                f"pooled_f1_{kind}": scores.f1,
            }
            metrics |= {
                f"f1_{kind}.{file_id}": per_file.f1
                for file_id, per_file in report.per_file.items()
                if per_file is not None
            }
        run.log_metrics(metrics)


def format_result(result: WindowResult) -> list[str]:
    """Lines for one window: pooled plain and adjusted scores, then the per-file F1 table."""
    lines = [
        f"w={result.window:<4} threshold={result.threshold:.4f}",
        f"  {'':<10}{'precision':>10}{'recall':>10}{'f1':>10}",
    ]
    for kind, report in (("plain", result.plain), ("adjusted", result.adjusted)):
        p = report.pooled
        lines.append(f"  {kind:<10}{p.precision:>10.3f}{p.recall:>10.3f}{p.f1:>10.3f}")
    lines.append("  per-file F1 (diagnostic only):")
    for file_id, plain in result.plain.per_file.items():
        adjusted = result.adjusted.per_file[file_id]
        if plain is not None and adjusted is not None:
            lines.append(f"    {file_id:<18} plain {plain.f1:.3f}   adjusted {adjusted.f1:.3f}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite configs/zscore.json")
    args = parser.parse_args(argv)

    if CONFIG_PATH.exists() and not args.force:
        print(f"ERROR: {CONFIG_PATH} exists; use --force to replace it.", file=sys.stderr)
        return 1

    manifest_path = SPLITS_DIR / manifest_filename(SKAB)
    manifest = load_manifest(manifest_path, None)
    window_rows = protocol_window(manifest)

    # Training files: only the std floor. Validation files: everything else. No test split.
    train = {
        file_id: load_skab_file(file_id, SKAB_RAW_DIR).drop(columns=list(LABEL_COLUMNS))
        for file_id in split_ids(manifest, "train")
    }
    std_floor = fit_std_floor(train.values(), window_rows)

    validation: dict[str, PreparedFile] = {}
    for file_id in split_ids(manifest, "validation"):
        frame = load_skab_file(file_id, SKAB_RAW_DIR)
        sensors = frame.drop(columns=list(LABEL_COLUMNS))
        standardized, scored = standardize_file(sensors, window_rows, std_floor)
        validation[file_id] = (standardized, scored, frame["anomaly"].to_numpy())

    params = {
        "floor_fraction": FLOOR_FRACTION,
        "zscore_floor": ZSCORE_FLOOR,
        "window_rows": window_rows,
        "n_train_files": len(train),
        "n_validation_files": len(validation),
        "deterministic": "true (no random seed involved)",
    }
    results = []
    for window in WINDOWS:
        result = evaluate_window(validation, window)
        log_window(result, params, std_floor)
        results.append(result)
        print("\n".join(format_result(result)), end="\n\n")

    best = choose_window(results)
    config = ZscoreConfig(
        window=best.window,
        threshold=best.threshold,
        zscore_floor=ZSCORE_FLOOR,
        floor_fraction=FLOOR_FRACTION,
        window_rows=window_rows,
        objective="pooled plain F1",
        selected_on="validation",
        manifest_sha256=manifest_sha256(manifest_path),
    )
    write_zscore_config(config, CONFIG_PATH, force=args.force)
    print(f"Chosen: w={best.window}, threshold={best.threshold:.4f} -> {Path(CONFIG_PATH)}")
    print("All numbers above are UNREPRODUCED until you rerun this script yourself.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
