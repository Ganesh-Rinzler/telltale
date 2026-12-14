"""Print and log one detector result, the same way for every detector.

format_result gives the table lines: pooled plain and point-adjusted scores next to the
flag-every-row reference, pooled average precision, the alarm rate and the F1 gap to the reference,
then the per-file table (diagnostic only). log_result writes one MLflow run with split="validation".
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from telltale.anomaly.detector_eval import (
    DetectorResult,
    alarm_rate,
    equals_flag_all,
    f1_gap_to_flag_all,
)
from telltale.eval.tracking import tracked_run


def result_metrics(result: DetectorResult) -> dict[str, float]:
    """The metrics logged for a result: pooled, flag-all reference, AP and per-file values."""
    metrics: dict[str, float] = {}
    for kind, report in (("plain", result.plain), ("adjusted", result.adjusted)):
        scores = report.pooled
        metrics |= {
            f"pooled_precision_{kind}": scores.precision,
            f"pooled_recall_{kind}": scores.recall,
            f"pooled_f1_{kind}": scores.f1,
        }
        metrics |= {
            f"f1_{kind}.{file_id}": per_file.f1
            for file_id, per_file in report.per_file.items()
            if per_file is not None
        }
    reference = result.flag_all.pooled
    metrics |= {
        "pooled_ap": result.ranking.pooled,
        "flag_all_precision": reference.precision,
        "flag_all_recall": reference.recall,
        "flag_all_f1": reference.f1,
        "alarm_rate": alarm_rate(result.plain.counts),
        "f1_gap_to_flag_all": f1_gap_to_flag_all(result),
    }
    metrics |= {
        f"ap.{file_id}": value
        for file_id, value in result.ranking.per_file.items()
        if value is not None
    }
    metrics |= {
        f"flag_all_f1.{file_id}": per_file.f1
        for file_id, per_file in result.flag_all.per_file.items()
        if per_file is not None
    }
    return metrics


def log_result(
    experiment: str,
    result: DetectorResult,
    params: Mapping[str, Any],
    config_files: Sequence[Path] = (),
) -> None:
    """One MLflow run on the validation split with the given params and the result's metrics.

    config_files are the configs the run used or compared against; their SHA-256 is logged.
    """
    with tracked_run(experiment, "validation", params, config_files=config_files) as run:
        run.log_metrics(result_metrics(result))


def format_result(result: DetectorResult, title: str) -> list[str]:
    """Lines for one result; title names the setting (for example "w=30  ")."""
    lines = [
        f"{title} threshold={result.threshold:.4f}",
        f"  {'':<12}{'precision':>10}{'recall':>10}{'f1':>10}",
    ]
    rows = (
        ("plain", result.plain.pooled),
        ("adjusted", result.adjusted.pooled),
        ("flag-all", result.flag_all.pooled),
    )
    for name, p in rows:
        lines.append(f"  {name:<12}{p.precision:>10.3f}{p.recall:>10.3f}{p.f1:>10.3f}")
    lines.append(f"  pooled average precision: {result.ranking.pooled:.3f}")
    lines.append(
        f"  alarm rate at the chosen threshold: {alarm_rate(result.plain.counts):.4f}; "
        f"plain F1 minus flag-all F1: {f1_gap_to_flag_all(result):+.4f}"
    )
    if equals_flag_all(result):
        lines.append("  The chosen threshold equals flag-every-row: identical pooled counts.")
    lines.append("  per-file (diagnostic only):")
    lines.append(f"    {'':<18}{'plain F1':>10}{'adj F1':>9}{'AP':>8}{'flag-all F1':>13}")
    for file_id, plain in result.plain.per_file.items():
        adjusted = result.adjusted.per_file[file_id]
        average = result.ranking.per_file[file_id]
        reference = result.flag_all.per_file[file_id]
        if plain is not None and adjusted is not None and average is not None and reference:
            lines.append(
                f"    {file_id:<18}{plain.f1:>10.3f}{adjusted.f1:>9.3f}"
                f"{average:>8.3f}{reference.f1:>13.3f}"
            )
    return lines


def format_comparison(results: Mapping[str, DetectorResult]) -> list[str]:
    """One table of several detectors on the same files, with the flag-every-row reference.

    All results must come from the same scored rows (the reference is taken from the first).
    """
    if not results:
        raise ValueError("No results to compare.")
    header = (
        f"  {'':<16}{'precision':>10}{'recall':>8}{'plain F1':>10}"
        f"{'adj F1':>8}{'AP':>8}{'alarm rate':>12}"
    )
    lines = [header]
    for name, result in results.items():
        plain = result.plain.pooled
        lines.append(
            f"  {name:<16}{plain.precision:>10.3f}{plain.recall:>8.3f}{plain.f1:>10.3f}"
            f"{result.adjusted.pooled.f1:>8.3f}{result.ranking.pooled:>8.3f}"
            f"{alarm_rate(result.plain.counts):>12.4f}"
        )
    first = next(iter(results.values()))
    reference = first.flag_all.pooled
    lines.append(
        f"  {'flag-all':<16}{reference.precision:>10.3f}{reference.recall:>8.3f}"
        f"{reference.f1:>10.3f}{'':>8}{'':>8}{1.0:>12.4f}"
    )
    return lines
