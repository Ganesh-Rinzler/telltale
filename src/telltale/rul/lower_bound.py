"""Acting on the point prediction against acting on the CQR lower bound, on validation.

A rule turns a model into one estimate of remaining life per point. Two fixed rules are compared,
with no tuning and no other quantile: the gradient boosting point prediction, unclipped as scored
in Stage 2, and the CQR lower bound exactly as configs/rul_intervals.json says.

With e the estimate and t the uncapped true RUL: a point is late if e > t (size e - t), early if
e < t (wasted life t - e), and neither if they are equal. Wasted life is averaged over the early
points only, which differ between rules, so the count is always shown beside it.

Calibration engines are not used: Q is the 19th smallest of their 20 scores, so at most one of
them can lie below the lower bound whatever the models are worth.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from mlflow.tracking import MlflowClient
from numpy.typing import ArrayLike

from telltale.config import MLRUNS_DIR
from telltale.eval.bands import OBSERVED_BANDS, TRUE_BANDS, band_label, in_band
from telltale.eval.interval_metrics import ALPHA
from telltale.eval.rul_metrics import score_rul
from telltale.eval.tracking import store_uri, tracked_run
from telltale.rul.conformal import CQR, QUANTILES, quantile_model_params
from telltale.rul.gbm import top_cut_nasa_share
from telltale.rul.gbm_config import RulGbmConfig
from telltale.rul.interval_config import RulIntervalsConfig

EXPERIMENT = "fd001-lower-bound"
INTERVALS_EXPERIMENT = "fd001-intervals"
POINT, BOUND = "point", "cqr_lower_bound"
RULE_NAMES = {POINT: "A: point prediction", BOUND: "B: CQR lower bound"}
RTOL = 1e-9
REPRODUCED: tuple[str, ...] = ("coverage", "mean_width", "interval_score")


@dataclass(frozen=True)
class DecisionMetrics:
    """One rule on one set of points. A mean or maximum of no points is None."""

    n: int
    rmse: float
    nasa_total: float
    nasa_mean: float
    top_point_share: float
    n_late: int
    late_mean: float | None
    late_max: float | None
    n_early: int
    wasted_mean: float | None


def decision_metrics(estimate: ArrayLike, true: ArrayLike) -> DecisionMetrics:
    """All metrics of one rule; raises on empty or mismatched input."""
    e, t = np.asarray(estimate, dtype=float), np.asarray(true, dtype=float)
    scores = score_rul(e, t)
    d = e - t
    late, early = d[d > 0], -d[d < 0]
    return DecisionMetrics(
        n=t.size,
        rmse=scores.rmse,
        nasa_total=scores.nasa.total,
        nasa_mean=scores.nasa.mean,
        top_point_share=top_cut_nasa_share(e, t),
        n_late=late.size,
        late_mean=float(late.mean()) if late.size else None,
        late_max=float(late.max()) if late.size else None,
        n_early=early.size,
        wasted_mean=float(early.mean()) if early.size else None,
    )


def breakdown(
    estimate: ArrayLike, true: ArrayLike, observed: ArrayLike
) -> list[tuple[str, DecisionMetrics | None]]:
    """(label, metrics) for all points, then each true-RUL and history band; None if empty."""
    e, t = np.asarray(estimate, dtype=float), np.asarray(true, dtype=float)
    rows: list[tuple[str, DecisionMetrics | None]] = [("all", decision_metrics(e, t))]
    for title, values, bands in (
        ("true RUL", t, TRUE_BANDS),
        ("cycles observed", np.asarray(observed, dtype=float), OBSERVED_BANDS),
    ):
        if values.shape != t.shape:
            raise ValueError("observed and true differ in shape.")
        masks = [np.array([in_band(v, band) for v in values], dtype=bool) for band in bands]
        if not (np.sum(masks, axis=0) == 1).all():
            raise ValueError("Every point must fall in exactly one band.")
        for band, mask in zip(bands, masks, strict=True):
            metrics = decision_metrics(e[mask], t[mask]) if mask.any() else None
            rows.append((f"{title} {band_label(band)}", metrics))
    return rows


# --- report ---


def _number(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def format_tables(
    estimates: Mapping[str, ArrayLike], true: ArrayLike, observed: ArrayLike
) -> list[str]:
    """The two rules' tables and definitions, as Markdown lines (no title)."""
    tables = {rule: breakdown(e, true, observed) for rule, e in estimates.items()}
    errors = [
        "| points | rule | n | RMSE | NASA total | NASA mean | top point share of NASA total |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    timing = [
        "| points | rule | late | mean late by | largest late by | early | mean wasted life |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rows in zip(*tables.values(), strict=True):
        for rule, (label, m) in zip(tables, rows, strict=True):
            start = f"| {label} | {RULE_NAMES[rule]} |"
            if m is None:
                errors.append(f"{start} 0 | - | - | - | - |")
                timing.append(f"{start} 0 | - | - | 0 | - |")
                continue
            errors.append(
                f"{start} {m.n} | {m.rmse:.2f} | {m.nasa_total:,.1f} | {m.nasa_mean:,.2f} "
                f"| {m.top_point_share:.1%} |"
            )
            timing.append(
                f"{start} {m.n_late} | {_number(m.late_mean, '.1f')} "
                f"| {_number(m.late_max, '.1f')} | {m.n_early} | {_number(m.wasted_mean, '.1f')} |"
            )
    above = int((np.asarray(estimates[BOUND], float) > np.asarray(estimates[POINT], float)).sum())
    return [
        "## Errors",
        "",
        *errors,
        "",
        "## Late and early",
        "",
        *timing,
        "",
        f"Points where the lower bound is above the point prediction: {above}.",
        "",
        "Late: estimate above the true RUL. Early: estimate below it; wasted life is truth "
        "minus estimate, averaged over the early points only. Sizes are in cycles. Scored "
        "against the uncapped true RUL.",
        "",
    ]


def format_report(
    header: Sequence[str],
    estimates: Mapping[str, ArrayLike],
    true: ArrayLike,
    observed: ArrayLike,
) -> str:
    """The validation report as Markdown. No date or commit, so a rerun gives the same text."""
    return "\n".join(
        [
            "# Stage 3: lower-bound decision rule, VALIDATION cuts",
            "",
            *header,
            "",
            *format_tables(estimates, true, observed),
        ]
    )


def save_report(text: str, path: Path, force: bool = False) -> str:
    """Write if missing or forced; otherwise compare. Returns what happened."""
    path = Path(path)
    if path.exists() and not force:
        same = path.read_text(encoding="utf-8") == text
        verdict = "matches it" if same else "DIFFERS from it"
        return f"{path.name} NOT rewritten. This run {verdict}."
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return f"Wrote {path}"


# --- checks ---


def check_intervals_config(
    intervals: RulIntervalsConfig,
    gbm: RulGbmConfig,
    file_hashes: Mapping[str, str],
    sklearn_version: str,
) -> list[str]:
    """The intervals config against the files and code as they stand.

    file_hashes holds the SHA-256 now of: manifest, cuts, calibration_cuts, baselines_config,
    gbm_config (the keys are the config's field names without _sha256).
    """
    problems = [
        f"rul_intervals.json: {name}_sha256 differs from the file"
        for name in ("manifest", "cuts", "calibration_cuts", "baselines_config", "gbm_config")
        if getattr(intervals, f"{name}_sha256") != file_hashes[name]
    ]
    shared = quantile_model_params(QUANTILES[0])
    del shared["quantile"]
    expected = {
        "chosen_method": CQR,
        "alpha": ALPHA,
        "quantiles": list(QUANTILES),
        "quantile_model_params": shared,
        "sklearn_version": sklearn_version,
        "cap": gbm.cap,
        "k": gbm.k,
        "learning_rate": gbm.learning_rate,
        "max_leaf_nodes": gbm.max_leaf_nodes,
        "kept_columns": gbm.kept_columns,
    }
    problems += [
        f"rul_intervals.json: {name} differs from what this run would use"
        for name, value in expected.items()
        if getattr(intervals, name) != value
    ]
    return problems


class IntervalRecordError(RuntimeError):
    """The intervals config is not proven by any validation run, or the runs disagree."""


def recorded_intervals(
    config_hashes_now: Mapping[str, str], cqr_q: float, store_dir: Path = MLRUNS_DIR
) -> tuple[dict[str, float], list[str]]:
    """Validation metrics of CQR as logged with these exact configs, and the run ids.

    A run counts if it FINISHED on validation for method cqr and recorded every hash in
    config_hashes_now (config_sha256.<file>). There must be at least one, and all of them must
    agree on the metrics and on a conformal_q equal to the config's.
    """
    client = MlflowClient(tracking_uri=store_uri(store_dir))
    found = client.get_experiment_by_name(INTERVALS_EXPERIMENT)
    if found is None:
        raise IntervalRecordError(f"experiment {INTERVALS_EXPERIMENT!r} is not in the store")
    matches = {}
    for run in client.search_runs([found.experiment_id], max_results=50000):
        data = run.data
        if run.info.status != "FINISHED" or data.tags.get("split") != "validation":
            continue
        if data.params.get("method") != CQR:
            continue
        if any(data.params.get(key) != value for key, value in config_hashes_now.items()):
            continue
        matches[run.info.run_id] = data.metrics
    if not matches:
        raise IntervalRecordError(
            "no finished CQR validation run recorded the current hashes of the three configs"
        )
    names = (*REPRODUCED, "conformal_q")
    first = next(iter(matches.values()))
    for run_id, metrics in matches.items():
        for name in names:
            if name not in metrics or not math.isclose(metrics[name], first[name], rel_tol=RTOL):
                raise IntervalRecordError(f"run {run_id[:8]} disagrees or lacks {name}")
    if not math.isclose(first["conformal_q"], cqr_q, rel_tol=RTOL):
        raise IntervalRecordError("the logged conformal_q differs from cqr_q in the config")
    return {name: float(first[name]) for name in REPRODUCED}, sorted(matches)


def check_interval_reproduction(
    reproduced: Mapping[str, float], recorded: Mapping[str, float]
) -> list[str]:
    """Coverage, width and score of the refit intervals against the logged values."""
    return [
        f"CQR {name} of the refit {reproduced[name]!r} differs from the logged {recorded[name]!r}"
        for name in REPRODUCED
        if not math.isclose(reproduced[name], recorded[name], rel_tol=RTOL)
    ]


# --- MLflow ---


def run_metrics(estimate: ArrayLike, true: ArrayLike, observed: ArrayLike) -> dict[str, float]:
    """Pooled metrics under their own names, band metrics prefixed; undefined ones left out."""
    out: dict[str, float] = {}
    for label, m in breakdown(estimate, true, observed):
        if m is None:
            continue
        prefix = "" if label == "all" else f"{label.replace(' ', '_')}."
        out.update({f"{prefix}{k}": float(v) for k, v in asdict(m).items() if v is not None})
    return out


def log_rule(
    rule: str,
    metrics: Mapping[str, float],
    params: Mapping[str, Any],
    config_files: Sequence[Path],
) -> None:
    """One validation run for one rule."""
    with tracked_run(
        EXPERIMENT, "validation", {**params, "rule": rule}, config_files=config_files
    ) as run:
        run.log_metrics(metrics)
