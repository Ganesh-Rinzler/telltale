"""Printing and MLflow logging for the gradient-boosting selection (no selection logic)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from telltale.eval.tracking import tracked_run
from telltale.rul.baselines import BaselineResult, cap_label
from telltale.rul.gbm import FIXED_PARAMS, GbmSettings, Margin, top_cut_nasa_share

EXPERIMENT = "fd001-gbm"


def result_metrics(
    result: BaselineResult,
    true_rul,
    constant: BaselineResult,
    linear: BaselineResult,
) -> dict[str, float]:
    """Metrics of one run; differences are model minus the baseline (negative is better)."""
    s = result.scores
    metrics = {
        "rmse": s.rmse,
        "nasa_total": s.nasa.total,
        "nasa_mean": s.nasa.mean,
        "engine_mean_rmse": result.engine_mean_rmse,
        "top_cut_nasa_share": top_cut_nasa_share(result.predictions, true_rul),
        "n_pred_below_zero": float(result.n_below_zero),
        "n_pred_above_cap": float(result.n_above_cap),
    }
    for name, base in (("constant", constant), ("linear", linear)):
        metrics[f"rmse_vs_{name}"] = s.rmse - base.scores.rmse
        metrics[f"nasa_total_vs_{name}"] = s.nasa.total - base.scores.nasa.total
        metrics[f"nasa_mean_vs_{name}"] = s.nasa.mean - base.scores.nasa.mean
    return metrics


def log_result(
    step: int,
    settings: GbmSettings,
    result: BaselineResult,
    true_rul,
    constant: BaselineResult,
    linear: BaselineResult,
    params: Mapping[str, Any],
    n_iter: int,
    config_files: Sequence[Path] = (),
) -> None:
    """One validation run for one fitted setting."""
    run_params = {
        **params,
        **{f"model.{key}": value for key, value in FIXED_PARAMS.items()},
        "step": step,
        "cap": cap_label(settings.cap),
        "k": settings.k,
        "learning_rate": settings.learning_rate,
        "max_leaf_nodes": settings.max_leaf_nodes,
        "n_iter_run": n_iter,
    }
    with tracked_run(EXPERIMENT, "validation", run_params, config_files=config_files) as run:
        run.log_metrics(result_metrics(result, true_rul, constant, linear))


def format_step(
    title: str,
    results: Mapping[GbmSettings, BaselineResult],
    winner: GbmSettings,
    margin: Margin | None,
    true_rul,
) -> list[str]:
    """One row per setting (pooled RMSE first), the winner marked, then runner-up and margin."""
    lines = [
        title,
        f"  {'setting':<38}{'RMSE':>8}{'eng-RMSE':>10}{'NASA total':>16}{'NASA mean':>14}",
    ]
    for settings, r in results.items():
        mark = "  <- chosen" if settings == winner else ""
        lines.append(
            f"  {settings.label():<38}{r.scores.rmse:>8.2f}{r.engine_mean_rmse:>10.2f}"
            f"{r.scores.nasa.total:>16,.1f}{r.scores.nasa.mean:>14,.2f}{mark}"
        )
    if margin is not None:
        lines.append(
            f"  runner-up: {margin.runner_up.label()}, RMSE +{margin.absolute:.3f} "
            f"({margin.relative:.2%}) behind the winner"
        )
        if margin.near_tie:
            lines.append("  NOTE: the margin is under 1%: within noise of the winner.")
    return lines


def format_winner(result: BaselineResult, true_rul) -> list[str]:
    """RMSE, NASA, and how concentrated the NASA total is, for the chosen setting."""
    s = result.scores
    return [
        f"  RMSE {s.rmse:.2f}; mean-over-engines RMSE {result.engine_mean_rmse:.2f}",
        f"  NASA total {s.nasa.total:,.1f}; NASA mean {s.nasa.mean:,.2f}",
        f"  share of the NASA total from the single most costly cut: "
        f"{top_cut_nasa_share(result.predictions, true_rul):.1%}",
        f"  predictions below 0: {result.n_below_zero}; above the cap: {result.n_above_cap}",
    ]
