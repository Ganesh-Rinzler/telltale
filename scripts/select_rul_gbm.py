"""Choose the gradient-boosting settings for FD001 RUL on the validation engines.

Usage:
    uv run python scripts/select_rul_gbm.py [--force]

Step 1: cap x window k (default learning rate and leaves). Step 2: learning rate x max_leaf_nodes
at the step-1 winner. HistGradientBoostingRegressor, fixed random_state 2026, early_stopping False,
max_iter 200 for every setting. Each setting is fitted on every fit-engine row (capped target,
window features) and scored at the 100 frozen validation cut points against the uncapped true RUL.
The lowest pooled RMSE wins; NASA is reported, never used. A winner on the edge of an ordered grid
dimension stops the script before anything is written: widen that grid and rerun. One MLflow run
per fitted setting (experiment fd001-gbm, split="validation"). The constant and linear regression
from configs/rul_baselines.json are refit and shown on the same cuts. If configs/rul_gbm.json does
not exist it is written; if it exists, nothing is written and the script says whether the chosen
settings match it. --force is the only way to rewrite it. Only fit and validation engines are used
(calibration engines are dropped right after loading) and there is no code path for the test split.
Every number printed is unreproduced until you rerun this script yourself.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import sklearn

from telltale.config import CMAPSS_RAW_DIR, CONFIGS_DIR, SPLITS_DIR
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.data.cmapss import load_cmapss
from telltale.data.cmapss_profile import engine_lifetimes
from telltale.data.skab_source import sha256_file
from telltale.eval.rul_metrics import rul_results_table
from telltale.rul import baseline_report
from telltale.rul import gbm as gbm_module
from telltale.rul.baseline_config import read_baselines_config
from telltale.rul.baselines import (
    BaselineResult,
    cap_label,
    evaluate_predictions,
    fit_matrix,
    select_engines,
    validation_points,
)
from telltale.rul.features import DROP_MODAL_SHARE, fit_feature_spec, standardize
from telltale.rul.gbm import (
    CAP_GRID,
    FEATURE_SET,
    FIT_RULE,
    FIXED_PARAMS,
    K_GRID,
    LEARNING_RATE_GRID,
    MAX_LEAF_NODES_GRID,
    GbmSettings,
    KData,
    build_kdata,
    check_against_baselines,
    choose_setting,
    edge_dimensions,
    fit_gbm,
    predict_gbm,
    runner_up_margin,
)
from telltale.rul.gbm_config import (
    RulGbmConfig,
    gbm_config_differences,
    read_gbm_config,
    write_gbm_config,
)
from telltale.rul.gbm_report import format_step, format_winner, log_result

CONFIG_PATH = CONFIGS_DIR / "rul_gbm.json"
BASELINES_PATH = CONFIGS_DIR / "rul_baselines.json"
OBJECTIVE = "validation RMSE, pooled over the frozen cut points, against uncapped true RUL"
TIE_BREAK = "smaller cap, then smaller k, then fewer leaves, then lower learning rate; 1e-9"
NAME = "gradient_boosting"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite configs/rul_gbm.json")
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
    manifest_sha, cuts_sha = (
        splits.manifest_sha256(manifest_path),
        splits.manifest_sha256(cuts_path),
    )
    cuts_doc = cuts_module.load_cuts(cuts_path, manifest, lifetimes, manifest_sha256=manifest_sha)
    cuts = cuts_module.cut_points(cuts_doc)

    spec = fit_feature_spec(frame, fit_units)
    x_last, fit_rul = fit_matrix(frame, spec, fit_units)
    points = validation_points(
        standardize(frame[frame["unit"].isin(validation_units)], spec),
        cuts,
        lifetimes,
        spec.columns,
    )

    # The two baselines, refit at their chosen caps with the TAT-49 code, and the consistency check.
    baselines = read_baselines_config(BASELINES_PATH)
    constant_model, constant_pred, linear_model, linear_pred = gbm_module.baseline_references(
        x_last, fit_rul, points, baselines
    )
    problems = check_against_baselines(
        spec, baselines, manifest_sha, cuts_sha, constant_model.value
    )
    if problems:
        print("The fit engines no longer reproduce configs/rul_baselines.json. Nothing was fitted:")
        print("\n".join(f"  - {p}" for p in problems))
        return 1
    constant_result = evaluate_predictions("constant", constant_model.cap, constant_pred, points)
    linear_result = evaluate_predictions("linear_regression", linear_model.cap, linear_pred, points)
    print(
        f"consistency with {BASELINES_PATH.name}: kept columns, hashes and the constant match\n"
        f"fit: {len(fit_units)} engines, {len(fit_rul)} rows; validation: "
        f"{len(validation_units)} engines, {len(points)} cut points; sklearn {sklearn.__version__}"
    )
    print(f"kept columns ({len(spec.columns)}): {', '.join(spec.columns)}\n")

    compared = [BASELINES_PATH, *([CONFIG_PATH] if CONFIG_PATH.exists() else [])]
    base_params = {
        "eval_version": 1,
        "sklearn_version": sklearn.__version__,
        "n_fit_engines": len(fit_units),
        "n_fit_rows": len(fit_rul),
        "n_validation_points": len(points),
        "kept_columns": ",".join(spec.columns),
        "dropped_columns": ",".join(spec.dropped),
        "drop_modal_share": DROP_MODAL_SHARE,
        "cut_seed": cuts_doc["seed"],
    }
    kdata: dict[int, KData] = {}

    def fit_and_score(step: int, settings: GbmSettings) -> BaselineResult:
        if settings.k not in kdata:
            kdata[settings.k] = build_kdata(
                frame, spec, fit_units, validation_units, cuts, points, settings.k
            )
        data = kdata[settings.k]
        model = fit_gbm(data, settings)
        result = evaluate_predictions(NAME, settings.cap, predict_gbm(model, data.x_val), points)
        log_result(
            step, settings, result, points.true_rul, constant_result, linear_result,
            base_params, int(model.n_iter_), compared,
        )  # fmt: skip
        return result

    def report_step(title: str, results: dict[GbmSettings, BaselineResult]) -> GbmSettings:
        winner = choose_setting(results)
        ordered = dict(sorted(results.items(), key=lambda item: gbm_module.simplicity_key(item[0])))
        print(
            "\n".join(
                format_step(
                    title, ordered, winner, runner_up_margin(results, winner), points.true_rul
                )
            )
        )
        by_engine = choose_setting(results, "engine_mean_rmse")
        if by_engine != winner:
            print(
                f"  NOTE: mean-over-engines RMSE would choose {by_engine.label()}: they disagree."
            )
        return winner

    # Step 1: cap x k at the default learning rate and leaf count.
    step1 = {
        GbmSettings(cap, k): fit_and_score(1, GbmSettings(cap, k))
        for k in K_GRID
        for cap in CAP_GRID
    }
    winner1 = report_step("Step 1: cap x k (learning rate 0.1, 31 leaves)", step1)
    edges = edge_dimensions(winner1, caps=CAP_GRID, ks=K_GRID)
    if winner1.cap is None:
        print("  FINDING: no cap is best here; the cap does not help this model.")
    if winner1.k >= gbm_module.K_LIMIT:
        print(
            f"  FINDING: k={winner1.k} is at the limit where widening stops; reported, not widened."
        )
    if edges:
        print(f"\nEDGE after step 1: {edges}. Nothing written. Widen those grids in gbm.py, record")
        print("it in the plan, and rerun on validation before anything else.")
        print("All numbers above are UNREPRODUCED until you rerun this script yourself.")
        return 2

    # Step 2: learning rate x leaves at the step-1 winner (that setting is reused, not refit).
    step2: dict[GbmSettings, BaselineResult] = {}
    for rate in LEARNING_RATE_GRID:
        for leaves in MAX_LEAF_NODES_GRID:
            settings = GbmSettings(winner1.cap, winner1.k, rate, leaves)
            step2[settings] = step1[settings] if settings == winner1 else fit_and_score(2, settings)
    print()
    final = report_step(
        f"Step 2: learning rate x leaves at cap={winner1.cap}, k={winner1.k} "
        "(greedy: step 1 is not revisited)",
        step2,
    )
    edges = edge_dimensions(final, learning_rates=LEARNING_RATE_GRID, leaves=MAX_LEAF_NODES_GRID)
    if edges:
        print(f"\nEDGE after step 2: {edges}. Nothing written. Widen those grids in gbm.py, record")
        print("it in the plan, and rerun on validation before anything else.")
        print("All numbers above are UNREPRODUCED until you rerun this script yourself.")
        return 2

    chosen = step2[final]
    print(f"\nCHOSEN {final.label()}")
    print("\n".join(format_winner(chosen, points.true_rul)), end="\n\n")
    print("Comparison on the same validation cuts (constant at its own cap is the reference row):")
    print(
        rul_results_table(
            points.true_rul,
            {
                f"linear regression (cap {cap_label(linear_model.cap)})": linear_result.predictions,
                f"gradient boosting ({final.label()})": chosen.predictions,
            },
            constant_model.value,
            reference_name=f"constant (cap {cap_label(constant_model.cap)})",
        ),
        end="\n\n",
    )
    print("\n".join(baseline_report.format_per_engine(chosen, "gradient boosting")), end="\n\n")

    config = RulGbmConfig(
        cap=final.cap,
        k=final.k,
        learning_rate=final.learning_rate,
        max_leaf_nodes=final.max_leaf_nodes,
        model_params=dict(FIXED_PARAMS),
        sklearn_version=sklearn.__version__,
        feature_set=FEATURE_SET,
        kept_columns=list(spec.columns),
        drop_modal_share=DROP_MODAL_SHARE,
        fit_rule=FIT_RULE,
        grids_searched={
            "step1_caps": list(CAP_GRID),
            "step1_ks": list(K_GRID),
            "step2_learning_rates": list(LEARNING_RATE_GRID),
            "step2_max_leaf_nodes": list(MAX_LEAF_NODES_GRID),
        },
        objective=OBJECTIVE,
        selected_on="validation",
        tie_break=TIE_BREAK,
        manifest_sha256=manifest_sha,
        cuts_sha256=cuts_sha,
        baselines_config_sha256=sha256_file(BASELINES_PATH),
        cut_protocol={**cuts_doc["protocol"], "seed": cuts_doc["seed"]},
    )
    if CONFIG_PATH.exists() and not args.force:
        differences = gbm_config_differences(config, read_gbm_config(CONFIG_PATH))
        if differences:
            print(
                f"{CONFIG_PATH} NOT rewritten. The chosen settings DIFFER from it in: {differences}"
            )
        else:
            print(f"{CONFIG_PATH} NOT rewritten. The chosen settings match it exactly.")
    else:
        write_gbm_config(config, CONFIG_PATH, force=args.force)
        print(f"Wrote {Path(CONFIG_PATH)}")
    print("All numbers above are UNREPRODUCED until you rerun this script yourself.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
