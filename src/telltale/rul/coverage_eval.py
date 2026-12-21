"""The Stage 3 exit verdict and report for interval coverage on the scored engines.

Pure functions and MLflow logging. This module loads no data; the script
scripts/final_eval_coverage_fd001.py hands the arrays in. The verdict rule was fixed on
2026-12-21, before any code ran on the official test set (its second use): PASS if the coverage
of the CQR intervals is between LOW and HIGH inclusive, unrounded. Width and interval score are
reported beside it and are not part of the verdict.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from telltale.eval.bands import OBSERVED_BANDS, TRUE_BANDS, band_label, in_band
from telltale.eval.interval_metrics import interval_metrics
from telltale.eval.tracking import tracked_run
from telltale.rul import lower_bound
from telltale.rul.conformal import CQR, SPLIT
from telltale.rul.interval_config import RulIntervalsConfig
from telltale.rul.intervals_report import method_metrics

EXPERIMENT = "fd001-coverage-test"
LOW, HIGH = 0.80, 0.97
RTOL = 1e-9
METHOD_NAMES = {CQR: "CQR (chosen)", SPLIT: "split conformal (reference)"}
SECOND_USE = "second use of the test set"


@dataclass(frozen=True)
class Verdict:
    covered: int
    n: int
    passed: bool

    @property
    def coverage(self) -> float:
        return self.covered / self.n


def exit_verdict(lower: ArrayLike, upper: ArrayLike, true: ArrayLike) -> Verdict:
    """PASS if LOW <= covered / n <= HIGH; a bound equal to the truth covers it."""
    lo, up, t = (np.asarray(a, dtype=float) for a in (lower, upper, true))
    if not (lo.shape == up.shape == t.shape) or t.size == 0:
        raise ValueError("lower, upper and true must be equally long and not empty.")
    covered = int(((lo <= t) & (t <= up)).sum())
    return Verdict(covered, t.size, LOW <= covered / t.size <= HIGH)


def check_quantiles(split_q: float, cqr_q: float, config: RulIntervalsConfig) -> list[str]:
    """The conformal quantiles recomputed on the calibration cuts against the config."""
    return [
        f"{name} recomputed on the calibration cuts {now!r} differs from the config {stored!r}"
        for name, now, stored in (
            ("split_q", split_q, config.split_q),
            ("cqr_q", cqr_q, config.cqr_q),
        )
        if not math.isclose(now, stored, rel_tol=RTOL)
    ]


def interval_rows(lower: ArrayLike, upper: ArrayLike, true: ArrayLike, observed: ArrayLike):
    """Markdown table of one method: all points, then the Stage 2 bands, misses as counts."""
    lo, up, t = (np.asarray(a, dtype=float) for a in (lower, upper, true))
    seen = np.asarray(observed, dtype=float)
    lines = [
        "| points | n | coverage | mean width | interval score | late misses | early misses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    groups = [("all", np.ones(t.size, dtype=bool))]
    for title, values, bands in (
        ("true RUL", t, TRUE_BANDS),
        ("cycles observed", seen, OBSERVED_BANDS),
    ):
        masks = [np.array([in_band(v, band) for v in values], dtype=bool) for band in bands]
        if not (np.sum(masks, axis=0) == 1).all():
            raise ValueError("Every point must fall in exactly one band.")
        groups += [(f"{title} {band_label(b)}", m) for b, m in zip(bands, masks, strict=True)]
    for label, mask in groups:
        if not mask.any():
            lines.append(f"| {label} | 0 | - | - | - | 0 | 0 |")
            continue
        m = interval_metrics(lo[mask], up[mask], t[mask])
        lines.append(
            f"| {label} | {m.n} | {m.coverage:.1%} | {m.mean_width:.2f} | {m.interval_score:.2f} "
            f"| {int((t[mask] < lo[mask]).sum())} | {int((t[mask] > up[mask]).sum())} |"
        )
    return lines


def format_report(
    title: str,
    header: Sequence[str],
    intervals: Mapping[str, tuple[ArrayLike, ArrayLike]],
    estimates: Mapping[str, ArrayLike],
    true: ArrayLike,
    observed: ArrayLike,
) -> str:
    """Both methods, the lower-bound rule and the exit line (from the CQR intervals)."""
    verdict = exit_verdict(*intervals[CQR], true)
    out = [f"# {title} ({SECOND_USE})", "", *header, ""]
    for method, (lower, upper) in intervals.items():
        out += [f"## Intervals: {METHOD_NAMES[method]}", ""]
        out += [*interval_rows(lower, upper, true, observed), ""]
    out += [
        "Target coverage 90%. Late miss: truth below the lower bound; early miss: truth above "
        "the upper bound. Interval score: lower is better. Scored against the uncapped true RUL.",
        "",
        "# Secondary analysis: lower-bound decision rule (report only, no verdict)",
        "",
        *lower_bound.format_tables(estimates, true, observed),
        "## Exit criterion",
        "",
        f"CQR coverage {verdict.covered} of {verdict.n} = {verdict.coverage}; PASS needs "
        f"{LOW:.2f} <= coverage <= {HIGH:.2f}. Fixed before the run.",
        "",
        f"STAGE 3 EXIT: {'PASS' if verdict.passed else 'FAIL'}",
    ]
    return "\n".join(out)


def log_run(
    intervals: Mapping[str, tuple[ArrayLike, ArrayLike]],
    estimates: Mapping[str, ArrayLike],
    true: ArrayLike,
    observed: ArrayLike,
    params: Mapping[str, Any],
    config_files: Sequence[Path],
) -> None:
    """One final-test run per interval method and per rule."""
    verdict = exit_verdict(*intervals[CQR], true)
    params = {**params, "exit_criterion": "PASS" if verdict.passed else "FAIL"}
    runs = [
        ({"method": method}, method_metrics(lower, upper, true))
        for method, (lower, upper) in intervals.items()
    ]
    runs += [
        ({"rule": rule}, lower_bound.run_metrics(estimate, true, observed))
        for rule, estimate in estimates.items()
    ]
    for extra, metrics in runs:
        with tracked_run(
            EXPERIMENT, "test", {**params, **extra}, final_test=True, config_files=config_files
        ) as run:
            run.log_metrics(metrics)
