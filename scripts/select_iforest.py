"""Choose the Isolation Forest settings and threshold on the validation files.

Usage:
    uv run python scripts/select_iforest.py [--force]

For each of the 12 settings in GRID: fit on the normal rows of the training files (equal rows per
file), score the validation files, pick the threshold with the best pooled plain F1, and log one
MLflow run (experiment skab-iforest, split="validation", eval_version=2). The setting with the
best pooled plain F1 wins (ties: smaller k, fewer trees, smaller max_samples). Prints a one-line
summary per setting, the full table for the chosen one, and a comparison with the rolling and the
fixed z-score (their frozen configs) and the flag-every-row reference on the same validation
files. If configs/iforest.json does not exist it is written; if it exists, nothing is written and
the script says whether the chosen settings match it. --force is the only way to rewrite it.
Only training and validation files are loaded; there is no code path for the test split. Every
number printed is unreproduced until you rerun this script yourself.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd
import sklearn

from telltale.anomaly.detector_eval import alarm_rate
from telltale.anomaly.features import FEATURE_SET
from telltale.anomaly.fixed_zscore import FixedZscore, evaluate_fixed_zscore
from telltale.anomaly.iforest import (
    GRID,
    SEED,
    IForestResult,
    choose_setting,
    evaluate_iforest,
    fit_iforest,
)
from telltale.anomaly.iforest_config import (
    IForestConfig,
    iforest_config_differences,
    read_iforest_config,
    write_iforest_config,
)
from telltale.anomaly.prepare import load_frames, prepare_files, sensors_only
from telltale.anomaly.preprocess import FLOOR_FRACTION, fit_std_floor, protocol_window
from telltale.anomaly.report import format_comparison, format_result, log_result
from telltale.anomaly.zscore_config import (
    FixedZscoreConfig,
    read_config,
    read_zscore_config,
)
from telltale.anomaly.zscore_select import evaluate_window
from telltale.config import CONFIGS_DIR, SKAB_RAW_DIR, SPLITS_DIR
from telltale.data.splits import SKAB, load_manifest, manifest_filename, manifest_sha256, split_ids

EXPERIMENT = "skab-iforest"
CONFIG_PATH = CONFIGS_DIR / "iforest.json"
# Hashed in every run: this config if it exists, and the two z-score configs it is compared with.
COMPARED_CONFIGS = [
    *([CONFIG_PATH] if CONFIG_PATH.exists() else []),
    CONFIGS_DIR / "zscore.json",
    CONFIGS_DIR / "zscore_fixed.json",
]
FIT_RULE = (
    "training files; rows with anomaly == 0 among scored rows (row window_rows onward); "
    "rows_per_file rows per file drawn without replacement with sampling_seed, files in sorted "
    "id order; features computed on the whole file before sampling"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite configs/iforest.json")
    args = parser.parse_args(argv)

    manifest_path = SPLITS_DIR / manifest_filename(SKAB)
    manifest = load_manifest(manifest_path, None)
    window_rows = protocol_window(manifest)

    # Training files: std floor and the fit. Validation files: settings, threshold, reporting.
    train_frames = load_frames(split_ids(manifest, "train"), SKAB_RAW_DIR)
    std_floor = fit_std_floor((sensors_only(f) for f in train_frames.values()), window_rows)
    train = prepare_files(train_frames, window_rows, std_floor)
    validation = prepare_files(
        load_frames(split_ids(manifest, "validation"), SKAB_RAW_DIR), window_rows, std_floor
    )

    base_params = {
        "feature_set": FEATURE_SET,
        "eval_version": 2,
        "random_state": SEED,
        "sampling_seed": SEED,
        "floor_fraction": FLOOR_FRACTION,
        "window_rows": window_rows,
        "n_train_files": len(train),
        "n_validation_files": len(validation),
        "sklearn_version": sklearn.__version__,
        **{f"std_floor.{sensor}": value for sensor, value in std_floor.items()},
    }
    results: list[IForestResult] = []
    fits = {}
    print(f"{'setting':<28}{'plain F1':>9}{'AP':>8}{'alarm':>8}{'vs flag-all':>13}")
    for settings in GRID:
        fitted = fit_iforest(train, settings)
        result = evaluate_iforest(fitted, validation)
        log_result(
            EXPERIMENT,
            result,
            {
                **base_params,
                "k": settings.k,
                "n_estimators": settings.n_estimators,
                "max_samples": settings.max_samples,
                "rows_per_file": fitted.rows_per_file,
                "n_fit_rows": fitted.n_rows,
                "threshold": result.threshold,
            },
            COMPARED_CONFIGS,
        )
        results.append(result)
        fits[settings] = fitted
        name = f"k={settings.k} trees={settings.n_estimators} ms={settings.max_samples}"
        gap = result.plain.pooled.f1 - result.flag_all.pooled.f1
        print(
            f"{name:<28}{result.plain.pooled.f1:>9.3f}{result.ranking.pooled:>8.3f}"
            f"{alarm_rate(result.plain.counts):>8.3f}{gap:>+13.4f}"
        )

    best = choose_setting(results)
    s = best.settings
    chosen = fits[s]
    title = f"CHOSEN k={s.k} trees={s.n_estimators} max_samples={s.max_samples}"
    print(f"\n{chr(10).join(format_result(best, title))}\n")
    print(f"fit: {chosen.n_files} files x {chosen.rows_per_file} rows = {chosen.n_rows} rows\n")

    # Comparison on the same validation files, using the frozen z-score configs.
    rolling_config = read_zscore_config(CONFIGS_DIR / "zscore.json")
    rolling = evaluate_window(validation, rolling_config.window)
    fixed_config = read_config(CONFIGS_DIR / "zscore_fixed.json", FixedZscoreConfig)
    fixed_model = FixedZscore(
        mean=pd.Series(fixed_config.mean),
        std=pd.Series(fixed_config.std),
        floor=fixed_config.zscore_floor,
        n_files=0,
        n_rows=0,
    )
    fixed = evaluate_fixed_zscore(fixed_model, validation)
    print("Comparison on the same validation files:")
    print(
        "\n".join(
            format_comparison(
                {
                    "isolation forest": best,
                    f"rolling z w={rolling_config.window}": rolling,
                    "fixed z-score": fixed,
                }
            )
        ),
        end="\n\n",
    )
    for name, result, saved in (
        ("rolling", rolling, rolling_config.threshold),
        ("fixed", fixed, fixed_config.threshold),
    ):
        if not math.isclose(result.threshold, saved, rel_tol=1e-9):
            print(f"WARNING: {name} z-score threshold differs from its config ({saved}).")

    config = IForestConfig(
        k=s.k,
        n_estimators=s.n_estimators,
        max_samples=s.max_samples,
        random_state=SEED,
        sampling_seed=SEED,
        rows_per_file=chosen.rows_per_file,
        contamination="auto",
        max_features=1.0,
        bootstrap=False,
        threshold=best.threshold,
        sklearn_version=sklearn.__version__,
        std_floor={sensor: float(value) for sensor, value in std_floor.items()},
        floor_fraction=FLOOR_FRACTION,
        window_rows=window_rows,
        feature_set=FEATURE_SET,
        fit_rule=FIT_RULE,
        objective="pooled plain F1",
        selected_on="validation",
        manifest_sha256=manifest_sha256(manifest_path),
    )
    print(
        f"Chosen: k={s.k}, trees={s.n_estimators}, max_samples={s.max_samples}, "
        f"threshold={best.threshold:.4f}"
    )
    if CONFIG_PATH.exists() and not args.force:
        differences = iforest_config_differences(config, read_iforest_config(CONFIG_PATH))
        if differences:
            print(
                f"{CONFIG_PATH} NOT rewritten. The chosen settings DIFFER from it in: {differences}"
            )
        else:
            print(f"{CONFIG_PATH} NOT rewritten. The chosen settings match it exactly.")
    else:
        write_iforest_config(config, CONFIG_PATH, force=args.force)
        print(f"Wrote {Path(CONFIG_PATH)}")
    print("All numbers above are UNREPRODUCED until you rerun this script yourself.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
