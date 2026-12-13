"""Pieces of the one-time final evaluation: checks, scoring, verdict, report, MLflow logging.

Nothing here loads files or knows split names; scripts/final_eval_skab.py is the only place that
reads the test split. Thresholds come from the frozen configs and are never recomputed here.
Check helpers return a list of problems (empty means fine) so the script can print all of them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from telltale.anomaly.detector_eval import DetectorResult, alarm_rate, f1_gap_to_flag_all
from telltale.anomaly.fixed_zscore import FixedZscore
from telltale.anomaly.prepare import PreparedFile
from telltale.anomaly.report import result_metrics
from telltale.anomaly.zscore_config import FixedZscoreConfig
from telltale.eval.metrics import Scores
from telltale.eval.tracking import tracked_run

EXPERIMENT = "skab-final-test"
REL_TOL = 1e-9
Scorer = Callable[[pd.DataFrame, np.ndarray], np.ndarray]


def check_manifest_hashes(recorded: str, configs: Mapping[str, str]) -> list[str]:
    """Each config's manifest_sha256 must equal the recorded hash of skab.json."""
    return [
        f"{name}: manifest_sha256 {digest[:12]}... differs from the recorded {recorded[:12]}..."
        for name, digest in configs.items()
        if digest != recorded
    ]


def check_floor(name: str, fitted: Mapping[str, float], saved: Mapping[str, float]) -> list[str]:
    """The std floor fitted from the training files must equal the config's, sensor by sensor."""
    if set(fitted) != set(saved):
        return [f"{name}: std_floor sensors differ: {sorted(set(fitted) ^ set(saved))}"]
    return [
        f"{name}: std_floor[{sensor}] is {saved[sensor]!r}, refit gives {fitted[sensor]!r}"
        for sensor in sorted(saved)
        if not math.isclose(fitted[sensor], saved[sensor], rel_tol=REL_TOL)
    ]


def check_value(name: str, field: str, found: Any, saved: Any) -> list[str]:
    """One setting must equal its saved value (exact equality; floats within REL_TOL)."""
    if isinstance(saved, float) and isinstance(found, int | float):
        same = math.isclose(found, saved, rel_tol=REL_TOL)
    else:
        same = found == saved
    return [] if same else [f"{name}: {field} is {saved!r} in the config, found {found!r}"]


def check_threshold(name: str, reproduced: float, saved: float) -> list[str]:
    """The threshold selection gives on validation must reproduce the config's threshold."""
    return check_value(f"{name} (validation)", "threshold", float(reproduced), float(saved))


def fixed_model_from_config(config: FixedZscoreConfig) -> FixedZscore:
    """The fixed z-score model exactly as saved; nothing is refit."""
    return FixedZscore(
        mean=pd.Series(config.mean),
        std=pd.Series(config.std),
        floor=config.zscore_floor,
        n_files=0,
        n_rows=0,
    )


def score_detectors(
    files: Mapping[str, PreparedFile], scorers: Mapping[str, Scorer]
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Scores per detector per file (scored rows only) and the labels of the same rows."""
    scores: dict[str, dict[str, np.ndarray]] = {name: {} for name in scorers}
    labels: dict[str, np.ndarray] = {}
    for file_id, (standardized, scored, all_labels) in files.items():
        labels[file_id] = np.asarray(all_labels)[scored]  # unscored rows never enter metrics
        for name, scorer in scorers.items():
            scores[name][file_id] = scorer(standardized, scored)
            if len(scores[name][file_id]) != len(labels[file_id]):
                raise ValueError(f"{name}/{file_id}: scores and labels differ in length.")
    return scores, labels


@dataclass(frozen=True)
class Verdict:
    """Stage 1 exit criterion: Isolation Forest beats the rolling z-score and flag-every-row."""

    passed: bool
    margin_rolling: float  # IF plain F1 minus rolling z-score plain F1, unrounded
    margin_flag_all: float  # IF plain F1 minus flag-every-row plain F1, unrounded


def exit_verdict(iforest: DetectorResult, rolling: DetectorResult) -> Verdict:
    """PASS only if the forest's pooled plain F1 is strictly greater than both references."""
    if iforest.flag_all.counts != rolling.flag_all.counts:
        raise ValueError("Results come from different rows: flag-all counts differ.")
    margin_rolling = iforest.plain.pooled.f1 - rolling.plain.pooled.f1
    margin_flag_all = iforest.plain.pooled.f1 - iforest.flag_all.pooled.f1
    return Verdict(margin_rolling > 0 and margin_flag_all > 0, margin_rolling, margin_flag_all)


def verdict_line(verdict: Verdict) -> str:
    """The explicit PASS/FAIL line with both margins."""
    return (
        f"EXIT CRITERION: {'PASS' if verdict.passed else 'FAIL'} "
        f"(Isolation Forest pooled plain F1 minus rolling z-score {verdict.margin_rolling:+.4f}; "
        f"minus flag-every-row {verdict.margin_flag_all:+.4f}; strictly greater than both needed)"
    )


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _prf(scores: Scores) -> str:
    return f"{scores.precision:.3f} | {scores.recall:.3f} | {scores.f1:.3f}"


def format_report(
    header: Sequence[str],
    checks: Sequence[str],
    results: Mapping[str, DetectorResult],
    verdict: Verdict,
) -> str:
    """The results as markdown: verdict, headline table (plain before adjusted), counts, per file.

    results maps detector name to its result; all must come from the same scored rows.
    """
    if not results:
        raise ValueError("No results to report.")
    first = next(iter(results.values()))
    reference = first.flag_all
    share = (reference.counts.tp + reference.counts.fn) / sum(reference.counts)
    lines = ["# Stage 1 test results", "", *header, "", "## Exit criterion", ""]
    lines += [f"**{verdict_line(verdict)}**", "", "## Headline: pooled over the scored files", ""]
    lines += [
        "| detector | plain P | plain R | plain F1 | adj P | adj R | adj F1 | AP | alarm rate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, result in results.items():
        lines.append(
            f"| {name} | {_prf(result.plain.pooled)} | {_prf(result.adjusted.pooled)} | "
            f"{result.ranking.pooled:.3f} | {alarm_rate(result.plain.counts):.4f} |"
        )
    flag = reference.pooled  # every row is an alarm, so point adjustment changes nothing
    lines.append(f"| flag-every-row | {_prf(flag)} | {_prf(flag)} | {share:.3f} | {1.0:.4f} |")
    lines += [
        "",
        "AP of flag-every-row is the AP of a constant score: the anomaly share of the scored rows.",
        "",
        "F1 minus flag-every-row F1 (plain, pooled): "
        + "; ".join(f"{name} {f1_gap_to_flag_all(r):+.4f}" for name, r in results.items()),
        "",
        "## Pooled counts",
        "",
        "| detector | TP | FP | FN | TN |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, result in results.items():
        c = result.plain.counts
        lines.append(f"| {name} | {c.tp} | {c.fp} | {c.fn} | {c.tn} |")
    c = reference.counts
    lines.append(f"| flag-every-row | {c.tp} | {c.fp} | {c.fn} | {c.tn} |")

    lines += ["", "## Per file (diagnostic)", ""]
    detectors = list(results)
    columns = ["file", "flag-all F1"]
    for name in detectors:
        columns += [f"{name} plain F1", f"{name} adj F1", f"{name} AP"]
    lines += ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for file_id, per_file in reference.per_file.items():
        row = [file_id, _num(None if per_file is None else per_file.f1)]
        for result in results.values():
            plain, adjusted = result.plain.per_file[file_id], result.adjusted.per_file[file_id]
            row += [
                _num(None if plain is None else plain.f1),
                _num(None if adjusted is None else adjusted.f1),
                _num(result.ranking.per_file[file_id]),
            ]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Checks passed before scoring", "", *[f"- {item}" for item in checks], ""]
    return "\n".join(lines)


def log_final(detector: str, result: DetectorResult, params: Mapping[str, Any]) -> None:
    """One MLflow run on the test split (final_test=True) for one detector."""
    with tracked_run(EXPERIMENT, "test", {"detector": detector, **params}, final_test=True) as run:
        run.log_metrics(result_metrics(result))
