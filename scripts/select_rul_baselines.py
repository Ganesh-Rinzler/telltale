"""Choose the RUL cap of the two FD001 baselines on the validation engines.

Usage:
    uv run python scripts/select_rul_baselines.py [--force]

Fits the constant baseline (mean capped target over fit-engine rows) and linear regression
(latest-cycle standardized sensors, plain least squares on the capped target) for every cap in
CAP_GRID, scores both at the 100 frozen validation cut points against the uncapped true RUL, and
logs one MLflow run per baseline and cap (experiment fd001-baselines, split="validation"). Each
baseline's cap is the one with the lowest pooled validation RMSE; NASA is reported, never used.
If a chosen cap is the lowest number in the grid, nothing is written: widen the grid and rerun.
If configs/rul_baselines.json does not exist it is written; if it exists, nothing is written and
the script says whether the chosen settings match it. --force is the only way to rewrite it.
Only fit and validation engines are used (calibration engines are dropped right after loading),
and there is no code path for the test split. Every number printed is unreproduced until you
rerun this script yourself.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from telltale.config import CMAPSS_RAW_DIR, CONFIGS_DIR, SPLITS_DIR
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.eval.rul_metrics import rul_results_table
from telltale.rul import baseline_report as report
from telltale.rul.baseline_config import (
    RulBaselinesConfig,
    baselines_config_differences,
    read_baselines_config,
    write_baselines_config,
)
from telltale.rul.baselines import (
    CAP_GRID,
    at_lower_edge,
    cap_label,
    choose_cap,
    fit_matrix,
    run_cap,
    select_engines,
    validation_points,
)
from telltale.rul.features import DROP_MODAL_SHARE, fit_feature_spec, standardize

CONFIG_PATH = CONFIGS_DIR / "rul_baselines.json"
OBJECTIVE = "validation RMSE, pooled over the frozen cut points, against uncapped true RUL"
TIE_BREAK = "smaller cap; no cap last; relative tolerance 1e-9"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite configs/rul_baselines.json")
    args = parser.parse_args(argv)

    manifest_path = SPLITS_DIR / splits.manifest_filename(splits.FD001)
    cuts_path = SPLITS_DIR / cuts_module.CUTS_FILENAME
    manifest = splits.load_manifest(manifest_path, None)
    fit_units = splits.split_ids(manifest, "fit")
    validation_units = splits.split_ids(manifest, "validation")

    # Training file only; calibration engines are dropped here and never seen again.
    frame = select_engines(
        load_cmapss("FD001", "train", CMAPSS_RAW_DIR), fit_units, validation_units
    )
    lifetimes = {int(u): int(v) for u, v in engine_lifetimes(frame).items()}
    cuts_doc = cuts_module.load_cuts(
        cuts_path, manifest, lifetimes, manifest_sha256=splits.manifest_sha256(manifest_path)
    )

    spec = fit_feature_spec(frame, fit_units)
    x_fit, fit_rul = fit_matrix(frame, spec, fit_units)
    validation_rows = frame[frame["unit"].isin(validation_units)]
    points = validation_points(
        standardize(validation_rows, spec),
        cuts_module.cut_points(cuts_doc),
        lifetimes,
        spec.columns,
    )
    print(
        f"fit: {len(fit_units)} engines, {len(fit_rul)} rows; validation: "
        f"{len(validation_units)} engines, {len(points)} cut points"
    )
    print(f"kept columns ({len(spec.columns)}): {', '.join(spec.columns)}")
    print(f"dropped: {', '.join(f'{c} ({why})' for c, why in spec.dropped.items())}\n")

    compared = [CONFIG_PATH] if CONFIG_PATH.exists() else []
    base_params = {
        "eval_version": 1,
        "deterministic": "true",
        "n_fit_engines": len(fit_units),
        "n_fit_rows": len(fit_rul),
        "n_validation_points": len(points),
        "kept_columns": ",".join(spec.columns),
        "dropped_columns": ",".join(spec.dropped),
        "drop_modal_share": DROP_MODAL_SHARE,
        "cut_seed": cuts_doc["seed"],
    }

    results, constants = {}, {}
    for cap in CAP_GRID:
        cap_results, constant, _ = run_cap(x_fit, fit_rul, points, cap)
        results[cap], constants[cap] = cap_results, constant
        for result in cap_results.values():
            report.log_result(
                result,
                cap_results["constant"],
                {**base_params, "constant_value": constant.value},
                compared,
            )
        print(f"cap {cap_label(cap)}")
        print(
            report.format_cap_table(cap, constant.value, cap_results["linear_regression"], points)
        )
        print()

    print("Summary across caps (pooled RMSE first; eng-RMSE is the mean over engines):")
    print(report.format_summary(CAP_GRID, results), end="\n\n")

    chosen, by_engine = {}, {}
    for name in ("constant", "linear_regression"):
        per_cap = {cap: results[cap][name] for cap in CAP_GRID}
        chosen[name] = choose_cap(per_cap)
        by_engine[name] = choose_cap(per_cap, "engine_mean_rmse")
        print(f"chosen cap, {name}: {cap_label(chosen[name])} (lowest pooled validation RMSE)")
        if by_engine[name] != chosen[name]:
            print(
                f"  NOTE: mean-over-engines RMSE would choose cap {cap_label(by_engine[name])}: "
                "the two disagree on the winner."
            )
        if chosen[name] is None:
            print("  FINDING: no cap is best here; the cap does not help this baseline.")

    chosen_constant = constants[chosen["constant"]]
    linear_result = results[chosen["linear_regression"]]["linear_regression"]
    constant_result = results[chosen["constant"]]["constant"]
    print("\nComparison at the chosen caps (constant at its own cap is the reference row):")
    linear_name = f"linear regression (cap {cap_label(chosen['linear_regression'])})"
    print(
        rul_results_table(
            points.true_rul,
            {linear_name: linear_result.predictions},
            chosen_constant.value,
            reference_name=f"constant (cap {cap_label(chosen['constant'])})",
        ),
        end="\n\n",
    )
    print("\n".join(report.format_per_engine(constant_result, "constant")), end="\n\n")
    print("\n".join(report.format_per_engine(linear_result, "linear regression")), end="\n\n")

    edges = [name for name, cap in chosen.items() if at_lower_edge(cap)]
    if edges:
        print(
            f"EDGE: the chosen cap is the lowest in the grid for {edges}. Nothing written. "
            "Widen CAP_GRID downward in src/telltale/rul/baselines.py (record it in the plan) "
            "and rerun on validation before anything else."
        )
        print("All numbers above are UNREPRODUCED until you rerun this script yourself.")
        return 2

    config = RulBaselinesConfig(
        cap_grid=list(CAP_GRID),
        chosen_cap=chosen,
        constant_value=chosen_constant.value,
        kept_columns=list(spec.columns),
        drop_modal_share=DROP_MODAL_SHARE,
        objective=OBJECTIVE,
        selected_on="validation",
        tie_break=TIE_BREAK,
        manifest_sha256=splits.manifest_sha256(manifest_path),
        cuts_sha256=splits.manifest_sha256(cuts_path),
        cut_protocol={**cuts_doc["protocol"], "seed": cuts_doc["seed"]},
    )
    if CONFIG_PATH.exists() and not args.force:
        differences = baselines_config_differences(config, read_baselines_config(CONFIG_PATH))
        if differences:
            print(
                f"{CONFIG_PATH} NOT rewritten. The chosen settings DIFFER from it in: {differences}"
            )
        else:
            print(f"{CONFIG_PATH} NOT rewritten. The chosen settings match it exactly.")
    else:
        write_baselines_config(config, CONFIG_PATH, force=args.force)
        print(f"Wrote {Path(CONFIG_PATH)}")
    print("All numbers above are UNREPRODUCED until you rerun this script yourself.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
