"""Fit the fixed z-score on training files and choose its threshold on the validation files.

Usage:
    uv run python scripts/select_zscore_fixed.py [--force]

Fit: per-sensor mean and std from the normal rows (after the unscored first window) of the
training files, equal weight per file. Threshold: best pooled plain F1 on the validation files.
Reports like select_zscore.py: pooled plain and point-adjusted P/R/F1 next to the flag-every-row
reference, pooled average precision, alarm rate and the per-file table. One MLflow run
(experiment skab-zscore-fixed, split="validation", variant=fixed). If configs/zscore_fixed.json
does not exist it is written; if it exists, nothing is written and the script says whether the
chosen settings match it. --force is the only way to rewrite it. Training files: fitting only;
validation files: threshold and reporting only; there is no code path for the test split. Every
number printed is unreproduced until you rerun this script yourself.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from telltale.anomaly.fixed_zscore import FixedZscore, evaluate_fixed_zscore, fit_fixed_zscore
from telltale.anomaly.prepare import load_frames, prepare_files, sensors_only
from telltale.anomaly.preprocess import FLOOR_FRACTION, fit_std_floor, protocol_window
from telltale.anomaly.report import format_result, log_result
from telltale.anomaly.zscore import ZSCORE_FLOOR
from telltale.anomaly.zscore_config import (
    FixedZscoreConfig,
    config_differences,
    read_config,
    write_zscore_config,
)
from telltale.config import CONFIGS_DIR, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data.splits import SKAB, load_manifest, manifest_filename, manifest_sha256, split_ids

EXPERIMENT = "skab-zscore-fixed"
CONFIG_PATH = CONFIGS_DIR / "zscore_fixed.json"


def format_fit(model: FixedZscore) -> list[str]:
    """The fitted statistics per sensor; a * marks a std below the floor (the floor is used)."""
    lines = [
        f"fixed z-score fit: {model.n_files} training files, {model.n_rows} normal scored rows",
        f"  {'sensor':<26}{'mean':>10}{'std':>10}",
    ]
    for sensor in model.mean.index:
        flag = "*" if model.std[sensor] < model.floor else ""
        lines.append(f"  {sensor:<26}{model.mean[sensor]:>10.3f}{model.std[sensor]:>10.3f}{flag}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite configs/zscore_fixed.json")
    args = parser.parse_args(argv)

    manifest_path = SPLITS_DIR / manifest_filename(SKAB)
    manifest = load_manifest(manifest_path, None)
    window_rows = protocol_window(manifest)

    # Training files: the std floor and the fit. Validation files: threshold and reporting only.
    train_frames = load_frames(split_ids(manifest, "train"), SKAB_RAW_DIR)
    std_floor = fit_std_floor((sensors_only(frame) for frame in train_frames.values()), window_rows)
    model = fit_fixed_zscore(prepare_files(train_frames, window_rows, std_floor), ZSCORE_FLOOR)
    validation = prepare_files(
        load_frames(split_ids(manifest, "validation"), SKAB_RAW_DIR), window_rows, std_floor
    )

    result = evaluate_fixed_zscore(model, validation)
    params = {
        "variant": "fixed",
        "eval_version": 2,
        "floor_fraction": FLOOR_FRACTION,
        "zscore_floor": ZSCORE_FLOOR,
        "window_rows": window_rows,
        "n_train_files": model.n_files,
        "n_fit_rows": model.n_rows,
        "n_validation_files": len(validation),
        "threshold": result.threshold,
        "deterministic": "true (no random seed involved)",
        **{f"fit_mean.{sensor}": value for sensor, value in model.mean.items()},
        **{f"fit_std.{sensor}": value for sensor, value in model.std.items()},
        **{f"std_floor.{sensor}": value for sensor, value in std_floor.items()},
    }
    log_result(EXPERIMENT, result, params, [CONFIG_PATH] if CONFIG_PATH.exists() else [])
    print("\n".join(format_fit(model)), end="\n\n")
    print("\n".join(format_result(result, "fixed")), end="\n\n")

    config = FixedZscoreConfig(
        mean={sensor: float(value) for sensor, value in model.mean.items()},
        std={sensor: float(value) for sensor, value in model.std.items()},
        zscore_floor=ZSCORE_FLOOR,
        std_floor={sensor: float(value) for sensor, value in std_floor.items()},
        floor_fraction=FLOOR_FRACTION,
        threshold=result.threshold,
        window_rows=window_rows,
        objective="pooled plain F1",
        selected_on="validation",
        manifest_sha256=manifest_sha256(manifest_path),
    )
    print(f"Chosen: threshold={result.threshold:.4f}")
    if CONFIG_PATH.exists() and not args.force:
        differences = config_differences(config, read_config(CONFIG_PATH, FixedZscoreConfig))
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
