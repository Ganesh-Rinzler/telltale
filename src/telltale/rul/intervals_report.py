"""Printing and MLflow logging of interval results on validation (no choice logic here)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from telltale.eval.interval_metrics import ALPHA, interval_metrics, interval_table
from telltale.eval.tracking import tracked_run
from telltale.rul.conformal import COVERAGE_THRESHOLD, LATE_SHARE_FLAG

EXPERIMENT = "fd001-intervals"


def late_summary(lower: ArrayLike, true: ArrayLike) -> tuple[float, float]:
    """(late misses as a share of all points, largest late miss in cycles; 0 if none)."""
    below = np.asarray(lower, dtype=float) - np.asarray(true, dtype=float)
    return float((below > 0).mean()), float(max(below.max(), 0.0))


def method_metrics(lower: ArrayLike, upper: ArrayLike, true: ArrayLike) -> dict[str, float]:
    """The pooled metrics of one method, for MLflow."""
    m = interval_metrics(lower, upper, true, ALPHA)
    share, largest = late_summary(lower, true)
    return {
        "coverage": m.coverage,
        "mean_width": m.mean_width,
        "interval_score": m.interval_score,
        "n_misses": float(m.n_misses),
        "late_share_of_points": share,
        "largest_late_miss": largest,
    }


def format_method(
    title: str, lower: ArrayLike, upper: ArrayLike, true: ArrayLike, observed: ArrayLike
) -> str:
    """The table of one method, then the late-miss check and whether it meets the threshold."""
    coverage = interval_metrics(lower, upper, true, ALPHA).coverage
    share, largest = late_summary(lower, true)
    flag = f"  FLAG: above {LATE_SHARE_FLAG:.2f}" if share > LATE_SHARE_FLAG else ""
    verdict = "meets" if coverage >= COVERAGE_THRESHOLD else "does NOT meet"
    return "\n".join(
        [
            f"## {title}",
            "",
            interval_table(lower, upper, true, observed, ALPHA),
            "",
            f"Late misses: {share:.2f} of all points; largest {largest:.1f} cycles.{flag}",
            f"Pooled coverage {coverage:.2f} {verdict} the threshold {COVERAGE_THRESHOLD:.2f}.",
        ]
    )


def log_method(
    method: str,
    metrics: Mapping[str, float],
    params: Mapping[str, Any],
    config_files: Sequence[Path],
) -> None:
    """One validation run for one interval method."""
    with tracked_run(
        EXPERIMENT, "validation", {**params, "method": method}, config_files=config_files
    ) as run:
        run.log_metrics(metrics)
