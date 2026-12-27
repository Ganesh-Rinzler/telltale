"""The validation-only faithfulness report for the RUL and anomaly explanations (TAT-77).

Runs the rule in faithfulness.py on the 100 FD001 validation cuts and on the selected SKAB
validation alarms, and writes reports/stage4_validation_faithfulness.md (exclusive create, last).
Nothing is chosen here. No test file of either dataset is loaded; tests check that.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import shap
import sklearn

from telltale.config import (
    CMAPSS_RAW_DIR,
    CONFIGS_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    SKAB_RAW_DIR,
    SPLITS_DIR,
)
from telltale.data import cuts as cuts_module
from telltale.data import splits
from telltale.data.skab_source import sha256_file
from telltale.eval.tracking import git_state, tracked_run, verified_hashes
from telltale.explain import faithfulness as fa
from telltale.explain.deviation import deviation, ranked_outside
from telltale.explain.faithfulness_inputs import (
    SENSORS,
    AnomalyFaithfulnessInput,
    FaithfulnessInput,
    load_anomaly_input,
    load_rul_input,
)

EXPERIMENT = "stage4-faithfulness"
REPORT_PATH = PROJECT_ROOT / "reports" / "stage4_validation_faithfulness.md"

RULE_TEXT = f"""\
- Data: validation only. Test sets are not loaded. Validation data chose the point model, the forest settings and the threshold, so this measures how the models behave, not how they generalise.
- Output explained: RUL, the point model's raw prediction (capped target, unclipped), contributions in cycles; anomaly, our score (higher = more anomalous), contributions in score units (a proportional rescaling of path-length SHAP values, not exact SHAP on the score). tree_path_dependent TreeSHAP for both.
- Replacement value: the training median of each model input column (RUL: window features at k 50 of every cycle of the 60 fit engines; anomaly: window features of the equal-weight normal fit rows of the 21 training files). Unit of replacement: one model input column.
- delta(S) = f(x) - f(x with the columns of S replaced by their medians). T = the top {fa.K} columns by absolute contribution (ties by column order). D_1..D_{fa.DRAWS} = random sets of {fa.K} columns drawn uniformly without replacement from all columns, one numpy generator, seed {fa.SEED}, points in order, draws in order.
- ratio = median over points of |delta(T)| / mean_j |delta(D_j)|. If the denominator is 0 and the numerator is above 0 the point's ratio is +infinity; if both are 0 the point is left out of the ratio and counted.
- win share = fraction of points where |delta(T)| is strictly greater than the median over j of |delta(D_j)|.
- direction agreement = fraction of points where sign(delta(T)) equals the sign of the summed top-{fa.K} contributions; delta(T) = 0 or a zero sum counts as not agreeing.
- H4.1 (RUL) passes if ratio >= {fa.RATIO_MIN} and win share >= {fa.WIN_MIN}. Stage 4 exit, faithfulness half: H4.1 and direction agreement >= {fa.DIRECTION_MIN}. The anomaly model uses the same numbers and is labelled anomaly faithfulness, not H4.1. Computed unrounded.
- Reported only, in no pass condition: the bottom-{fa.K} columns as a control; k = {fa.DESCRIPTIVE_K[0]} and {fa.DESCRIPTIVE_K[1]}; a {fa.BOOTSTRAP_RESAMPLES}-resample bootstrap over engines (RUL) or files (anomaly), seed {fa.SEED}; sensor-level replacement (all columns of a sensor together, top-{fa.K} sensors by summed absolute contribution against {fa.K} random sensors).
- Anomaly points: the scored rows with score >= the config threshold in each validation file; a file with more than 25 alarms contributes 25 drawn without replacement (seed {fa.SEED}, files in sorted order). Selected before any SHAP value was computed."""  # noqa: E501

LIMITATIONS = """\
- Replacing one window feature and leaving the others untouched (for example `last` but not `mean` of one sensor) gives an input no real window could produce, so the models are queried off the data they were fitted on.
- Faithfulness shows that the model's output depends on the features SHAP ranks; it does not show that the model is right, nor that those features are causes in the engine or the machine.
- The explanations are of the RUL point model and of the Isolation Forest score; the CQR interval is not explained.
- Points inside an engine or file are correlated; the bootstrap resamples whole engines or files, and with 20 engines and 7 files the intervals are wide.
- This is validation data that chose the models. Nothing here is a held-out result."""  # noqa: E501


def _pct(value: float) -> str:
    return "n/a" if value != value else f"{value:.4f}"


def _row(label: str, r: fa.Faithfulness) -> str:
    return (
        f"| {label} | {r.k} | {r.n_points} | {_pct(r.mean_top_effect)} | "
        f"{_pct(r.mean_random_effect)} | {_pct(r.ratio)} | {_pct(r.win_share)} | "
        f"{_pct(r.direction)} | {r.n_ratio_excluded} / {r.n_ratio_infinite} / "
        f"{r.n_direction_zero} |"
    )


TABLE_HEAD = [
    "| Units | k | Points | Mean abs effect, top | Mean abs effect, random | Ratio (median) | "
    "Win share | Direction | Ratio left out / infinite / direction zero |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
]


def model_section(
    title: str, unit: str, inp: FaithfulnessInput, results: dict[str, object]
) -> list[str]:
    primary: fa.Faithfulness = results["primary"]  # type: ignore[assignment]
    verdict: fa.Verdict = results["verdict"]  # type: ignore[assignment]
    boot = results["bootstrap"]
    name = "H4.1" if "RUL" in title else "anomaly faithfulness"
    ci = lambda key: "({:.4f}, {:.4f})".format(*boot[key])  # noqa: E731
    out = [
        f"## {title}",
        "",
        f"- points: {primary.n_points}; effects in {unit}",
        f"- **ratio {_pct(primary.ratio)}** (needs >= {fa.RATIO_MIN}); "
        f"**win share {_pct(primary.win_share)}** (needs >= {fa.WIN_MIN}); "
        f"**direction agreement {_pct(primary.direction)}** (needs >= {fa.DIRECTION_MIN})",
        f"- ratio and win share condition ({name}): "
        f"**{'PASS' if verdict.h41 else 'FAIL'}**; with direction agreement (faithfulness half of "
        f"the Stage 4 exit): **{'PASS' if verdict.exit_faithfulness else 'FAIL'}**",
        f"- bootstrap 95% intervals (reported only): ratio {ci('ratio')}, win share "
        f"{ci('win_share')}, direction {ci('direction')}",
        f"- control, bottom-{fa.K} columns: ratio {_pct(primary.control_ratio)}, "
        f"win share {_pct(primary.control_win_share)}",
        "",
        *TABLE_HEAD,
        _row("columns (primary)", primary),
    ]
    for k in fa.DESCRIPTIVE_K:
        out.append(_row(f"columns, k={k} (descriptive)", results[f"k{k}"]))  # type: ignore[arg-type]
    out.append(_row("sensors (secondary, not in the rule)", results["sensor"]))  # type: ignore[arg-type]
    out.append("")
    return out


def evaluate_input(inp: FaithfulnessInput) -> dict[str, object]:
    """Primary, descriptive-k, sensor-level and bootstrap results for one model."""
    names = list(inp.x.columns)
    columns = fa.column_units(names)
    x, c, ref = inp.x.to_numpy(dtype=float), inp.contributions, inp.reference
    primary = fa.evaluate(inp.predict, x, c, ref, columns)
    results: dict[str, object] = {
        "primary": primary,
        "verdict": fa.verdict(primary.ratio, primary.win_share, primary.direction),
        "bootstrap": fa.bootstrap(primary, inp.groups),
        "sensor": fa.evaluate(inp.predict, x, c, ref, fa.group_units(names, inp.sensor_of_column)),
    }
    for k in fa.DESCRIPTIVE_K:
        results[f"k{k}"] = fa.evaluate(inp.predict, x, c, ref, columns, k=k)
    return results


def sensor_overlap(inp: AnomalyFaithfulnessInput) -> dict[str, float]:
    """Descriptive: top-3 SHAP sensors (summed |contribution|) against the deviation view."""
    names = list(inp.x.columns)
    units = fa.group_units(names, inp.sensor_of_column)
    importance = np.stack(
        [np.abs(inp.contributions[:, cols]).sum(axis=1) for cols in units.columns], 1
    )
    dev = deviation(inp.x[SENSORS], inp.ranges)
    overlaps, none_outside = [], 0
    for i in range(len(inp.x)):
        shap_top = {units.names[u] for u in np.argsort(-importance[i], kind="stable")[: fa.K]}
        outside = {name for name, _ in ranked_outside(dev.iloc[i], fa.K)}
        none_outside += not outside
        overlaps.append(len(shap_top & outside))
    overlaps = np.asarray(overlaps)
    return {
        "mean_overlap": float(overlaps.mean()),
        "share_with_overlap": float((overlaps > 0).mean()),
        "n_none_outside": int(none_outside),
        "n_points": len(overlaps),
    }


def anomaly_extras(inp: AnomalyFaithfulnessInput) -> list[str]:
    out = ["### Points selected (before any SHAP value was computed)", ""]
    out += [
        "| File | Alarms | Explained | True anomalies among explained |",
        "| --- | ---: | ---: | ---: |",
    ]
    for file_id, positions in inp.selection.items():
        in_file = inp.groups == file_id
        out.append(
            f"| {file_id} | {inp.n_alarms[file_id]} | {len(positions)} | "
            f"{int(inp.labels[in_file].sum())} |"
        )
    out += ["", "Positions of the explained rows within each file's scored rows:", ""]
    for file_id, positions in inp.selection.items():
        out.append(f"- {file_id}: {positions.tolist()}")
    ov = sensor_overlap(inp)
    out += [
        "",
        "### Top-3 SHAP sensors against the deviation view (descriptive, in no pass condition)",
        "",
        f"- mean number of sensors in both top-3 lists: {ov['mean_overlap']:.3f}; share of points "
        f"with at least one in both: {ov['share_with_overlap']:.4f}; points with no sensor "
        f"outside its normal range (0.5th to 99.5th percentile): {ov['n_none_outside']} of "
        f"{ov['n_points']}",
        "",
    ]
    return out


def mlflow_metrics(results: dict[str, object]) -> dict[str, float]:
    p: fa.Faithfulness = results["primary"]  # type: ignore[assignment]
    v: fa.Verdict = results["verdict"]  # type: ignore[assignment]
    return {
        "mean_top_effect": p.mean_top_effect,
        "mean_random_effect": p.mean_random_effect,
        "ratio": p.ratio,
        "win_share": p.win_share,
        "direction": p.direction,
        "h41_or_condition_pass": float(v.h41),
        "exit_faithfulness_pass": float(v.exit_faithfulness),
    }


def save_report_exclusive(text: str, path: Path) -> None:
    """Write the report; raise FileExistsError if it exists (never overwritten)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")


def run(
    print_only: bool,
    report_path: Path = REPORT_PATH,
    models_dir: Path = MODELS_DIR,
    configs_dir: Path = CONFIGS_DIR,
    splits_dir: Path = SPLITS_DIR,
    cmapss_dir: Path = CMAPSS_RAW_DIR,
    skab_dir: Path = SKAB_RAW_DIR,
) -> str:
    """Evaluate both models, return the report text; unless print_only, log and write it last."""
    git = git_state()
    if not print_only:
        if git.dirty:
            raise RuntimeError("git tree is not clean: commit the code first.")
        if report_path.exists():
            raise FileExistsError(f"{report_path.name} already exists and is never overwritten.")
    verified_hashes(splits_dir)

    rul_input = load_rul_input(models_dir, configs_dir, splits_dir, cmapss_dir)
    rul_results = evaluate_input(rul_input)

    def show_selection(selection: dict[str, np.ndarray], n_alarms: dict[str, int]) -> None:
        print("Anomaly points selected before any SHAP value is computed:")
        for file_id, positions in selection.items():
            print(f"  {file_id}: {n_alarms[file_id]} alarms, {len(positions)} explained")

    anomaly_input = load_anomaly_input(
        models_dir, configs_dir, splits_dir, skab_dir, show_selection
    )
    anomaly_results = evaluate_input(anomaly_input)

    hashes = {
        "rul_gbm.json": sha256_file(configs_dir / "rul_gbm.json"),
        "iforest.json": sha256_file(configs_dir / "iforest.json"),
        "FD001 manifest": splits.manifest_sha256(
            splits_dir / splits.manifest_filename(splits.FD001)
        ),
        "FD001 validation cuts": splits.manifest_sha256(splits_dir / cuts_module.CUTS_FILENAME),
        "SKAB manifest": splits.manifest_sha256(splits_dir / splits.manifest_filename(splits.SKAB)),
    }
    header = [
        "# Stage 4 faithfulness of the explanations (validation only)",
        "",
        "- **validation only; not a held-out result.** The FD001 and SKAB test sets are not "
        "loaded.",
        f"- date: {datetime.date.today().isoformat()}; git commit: {git.commit}; "
        f"git_dirty: {str(git.dirty).lower()}",
        f"- scikit-learn {sklearn.__version__}; shap {shap.__version__}; points: "
        f"{len(rul_input.x)} RUL cuts, {len(anomaly_input.x)} SKAB alarms",
        *(f"- {name} SHA-256: `{digest}`" for name, digest in hashes.items()),
        "- nothing was chosen or changed in this run; every number below is computed in this run",
        "",
        "## The rule (fixed before the run)",
        "",
        RULE_TEXT,
        "",
    ]
    body = [
        *model_section("RUL (H4.1)", "cycles", rul_input, rul_results),
        *model_section("Anomaly faithfulness", "score units", anomaly_input, anomaly_results),
        *anomaly_extras(anomaly_input),
        "## Limitations",
        "",
        LIMITATIONS,
    ]
    text = "\n".join([*header, *body])
    if print_only:
        return text

    params = {"k": fa.K, "draws": fa.DRAWS, "seed": fa.SEED, "shap_mode": "tree_path_dependent"}
    for model, config, inp, results in (
        ("rul", "rul_gbm.json", rul_input, rul_results),
        ("anomaly", "iforest.json", anomaly_input, anomaly_results),
    ):
        with tracked_run(
            EXPERIMENT,
            "validation",
            {**params, "model": model, "n_points": len(inp.x), "shap_version": shap.__version__},
            config_files=[configs_dir / config],
        ) as mlflow_run:
            mlflow_run.log_metrics(mlflow_metrics(results))
    save_report_exclusive(text, report_path)
    return text
