"""Printing and MLflow logging for the baseline selection (no selection logic here)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from telltale.eval.rul_metrics import rul_results_table
from telltale.eval.tracking import tracked_run
from telltale.rul.baselines import (
    BaselineResult,
    Cap,
    ValidationPoints,
    cap_label,
)

EXPERIMENT = "fd001-baselines"


def result_metrics(result: BaselineResult, constant: BaselineResult) -> dict[str, float]:
    """Metrics of one run; differences are to the constant at the same cap (model minus it)."""
    s, c = result.scores, constant.scores
    return {
        "rmse": s.rmse,
        "nasa_total": s.nasa.total,
        "nasa_mean": s.nasa.mean,
        "engine_mean_rmse": result.engine_mean_rmse,
        "rmse_vs_constant": s.rmse - c.rmse,
        "nasa_total_vs_constant": s.nasa.total - c.nasa.total,
        "nasa_mean_vs_constant": s.nasa.mean - c.nasa.mean,
        "n_pred_below_zero": float(result.n_below_zero),
        "n_pred_above_cap": float(result.n_above_cap),
    }


def log_result(
    result: BaselineResult,
    constant: BaselineResult,
    params: Mapping[str, Any],
    config_files: Sequence[Path] = (),
) -> None:
    """One validation run for one baseline at one cap."""
    run_params = {**params, "baseline": result.baseline, "cap": cap_label(result.cap)}
    with tracked_run(EXPERIMENT, "validation", run_params, config_files=config_files) as run:
        run.log_metrics(result_metrics(result, constant))


def format_cap_table(
    cap: Cap, constant_value: float, linear: BaselineResult, points: ValidationPoints
) -> str:
    """Reference row (constant at this cap) first, linear regression below with differences."""
    return rul_results_table(
        points.true_rul,
        {"linear regression": linear.predictions},
        constant_value,
        reference_name=f"constant (cap {cap_label(cap)})",
    )


def format_summary(grid: Sequence[Cap], results: Mapping[Cap, Mapping[str, BaselineResult]]) -> str:
    """One row per cap: both baselines' RMSE, mean-over-engines RMSE and NASA total and mean."""
    head = (
        "| cap | const RMSE | const eng-RMSE | const NASA tot | const NASA mean "
        "| LR RMSE | LR eng-RMSE | LR NASA tot | LR NASA mean |"
    )
    lines = [head, "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for cap in grid:
        c, lr = results[cap]["constant"], results[cap]["linear_regression"]
        lines.append(
            f"| {cap_label(cap)} | {c.scores.rmse:.2f} | {c.engine_mean_rmse:.2f} "
            f"| {c.scores.nasa.total:,.1f} | {c.scores.nasa.mean:,.2f} "
            f"| {lr.scores.rmse:.2f} | {lr.engine_mean_rmse:.2f} "
            f"| {lr.scores.nasa.total:,.1f} | {lr.scores.nasa.mean:,.2f} |"
        )
    return "\n".join(lines)


def format_per_engine(result: BaselineResult, title: str) -> list[str]:
    """Per-engine error table of one configuration (diagnostic only)."""
    lines = [
        f"{title}: per-engine error (diagnostic only)",
        f"  {'unit':>5}{'life':>6}{'mean err':>10}{'RMSE':>9}   (err = predicted - true)",
    ]
    for e in result.per_engine:
        lines.append(f"  {e.unit:>5}{e.lifetime:>6}{e.mean_error:>+10.1f}{e.rmse:>9.1f}")
    lines.append(
        f"  mean over engines of RMSE {result.engine_mean_rmse:.2f}; "
        f"pooled RMSE {result.scores.rmse:.2f}; predictions below 0: {result.n_below_zero}; "
        f"above cap: {result.n_above_cap}"
    )
    return lines
