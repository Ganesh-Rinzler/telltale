"""Choose the rolling z-score window and threshold on the validation files.

Usage:
    uv run python scripts/select_zscore.py [--force]

For each window in WINDOWS: score the validation files, pick the threshold with the best pooled
plain F1, log one MLflow run (split="validation", eval_version=2), and print the results next to
the flag-every-row reference, with pooled average precision. The window with the best pooled
plain F1 wins (ties: the shorter one). If configs/zscore.json does not exist it is written; if it
exists, nothing is written and the script says whether the chosen settings match it. --force is
the only way to rewrite it. Only training files (std floor) and validation files are loaded;
there is no code path for the test split. Every number printed is unreproduced until you rerun
this script yourself.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from telltale.anomaly.prepare import load_frames, prepare_files, sensors_only
from telltale.anomaly.preprocess import FLOOR_FRACTION, fit_std_floor, protocol_window
from telltale.anomaly.report import format_result, log_result
from telltale.anomaly.zscore import ZSCORE_FLOOR
from telltale.anomaly.zscore_config import (
    ZscoreConfig,
    config_differences,
    read_zscore_config,
    write_zscore_config,
)
from telltale.anomaly.zscore_select import WindowResult, choose_window, evaluate_window
from telltale.config import CONFIGS_DIR, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data.splits import SKAB, load_manifest, manifest_filename, manifest_sha256, split_ids

WINDOWS = (10, 30, 60, 100)
EXPERIMENT = "skab-zscore"
CONFIG_PATH = CONFIGS_DIR / "zscore.json"


def log_window(result: WindowResult, params: dict[str, object], std_floor: pd.Series) -> None:
    """One MLflow run for one window, split=validation; logs the hash of the config if it exists."""
    run_params = {
        **params,
        "window": result.window,
        "threshold": result.threshold,
        **{f"std_floor.{sensor}": value for sensor, value in std_floor.items()},
    }
    log_result(EXPERIMENT, result, run_params, [CONFIG_PATH] if CONFIG_PATH.exists() else [])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite configs/zscore.json")
    args = parser.parse_args(argv)

    manifest_path = SPLITS_DIR / manifest_filename(SKAB)
    manifest = load_manifest(manifest_path, None)
    window_rows = protocol_window(manifest)

    # Training files: only the std floor. Validation files: everything else. No test split.
    train = load_frames(split_ids(manifest, "train"), SKAB_RAW_DIR)
    std_floor = fit_std_floor((sensors_only(frame) for frame in train.values()), window_rows)
    validation = prepare_files(
        load_frames(split_ids(manifest, "validation"), SKAB_RAW_DIR), window_rows, std_floor
    )

    params = {
        "floor_fraction": FLOOR_FRACTION,
        "zscore_floor": ZSCORE_FLOOR,
        "window_rows": window_rows,
        "n_train_files": len(train),
        "n_validation_files": len(validation),
        "deterministic": "true (no random seed involved)",
        "eval_version": 2,  # 2: adds flag-all reference and average precision (TAT-39)
    }
    results = []
    for window in WINDOWS:
        result = evaluate_window(validation, window)
        log_window(result, params, std_floor)
        results.append(result)
        print("\n".join(format_result(result, f"w={window:<4}")), end="\n\n")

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
    print(f"Chosen: w={best.window}, threshold={best.threshold:.4f}")
    if CONFIG_PATH.exists() and not args.force:
        differences = config_differences(config, read_zscore_config(CONFIG_PATH))
        if differences:
            print(
                f"{CONFIG_PATH} NOT rewritten. The chosen settings DIFFER from it in: {differences}"
            )
        else:
            print(f"{CONFIG_PATH} NOT rewritten. The chosen settings match it exactly.")
    else:
        write_zscore_config(config, CONFIG_PATH, force=args.force)
        print(f"Wrote {Path(CONFIG_PATH)}")
    print("All numbers above are UNREPRODUCED until you rerun this script yourself.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
