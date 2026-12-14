"""Tests for the final-evaluation helpers, on hand-made arrays and frames (no raw data)."""

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.detector_eval import evaluate_at_threshold
from telltale.anomaly.final_eval import (
    check_floor,
    check_manifest_hashes,
    check_threshold,
    check_value,
    exit_verdict,
    format_report,
    score_detectors,
    verdict_line,
)
from telltale.eval.metrics import Scores

LABELS = {"a": np.array([0, 0, 1, 1, 0]), "b": np.array([0, 0, 1, 0, 0])}  # 3 anomalous of 10
GOOD = {"a": np.array([0.1, 0.2, 0.9, 0.8, 0.3]), "b": np.array([0.1, 0.2, 0.7, 0.3, 0.4])}
MEDIOCRE = {"a": np.array([0.1, 0.9, 0.2, 0.8, 0.3]), "b": np.array([0.1, 0.2, 0.7, 0.3, 0.4])}


def result(scores, threshold):
    return evaluate_at_threshold(scores, LABELS, threshold)


def test_verdict_passes_only_when_strictly_above_both():
    # GOOD at 0.7: F1 1.0. MEDIOCRE at 0.7: alarms on a1 (FP), a3 (TP), b2 (TP): TP 2, FP 1, FN 1.
    forest, rolling = result(GOOD, 0.7), result(MEDIOCRE, 0.7)
    verdict = exit_verdict(forest, rolling)
    assert verdict.passed
    assert verdict.margin_rolling == pytest.approx(1.0 - 2 / 3)
    assert verdict.margin_flag_all == pytest.approx(1.0 - 2 * 0.3 / 1.3)
    assert "PASS" in verdict_line(verdict)


def test_a_tie_with_the_rolling_z_score_is_a_fail():
    same = result(GOOD, 0.7)
    verdict = exit_verdict(same, same)
    assert verdict.margin_rolling == 0.0
    assert not verdict.passed
    assert "FAIL" in verdict_line(verdict)


def test_a_tie_with_flag_all_is_a_fail():
    forest = result(GOOD, -1.0)  # alarms on every row: its counts are the flag-all counts
    rolling = result(MEDIOCRE, 0.9)
    verdict = exit_verdict(forest, rolling)
    assert verdict.margin_flag_all == 0.0
    assert not verdict.passed


def test_beating_flag_all_but_not_the_rolling_z_score_is_a_fail():
    forest, rolling = result(MEDIOCRE, 0.7), result(GOOD, 0.7)
    verdict = exit_verdict(forest, rolling)
    assert verdict.margin_flag_all > 0 and verdict.margin_rolling < 0
    assert not verdict.passed


def test_verdict_compares_unrounded_values():
    base = result(GOOD, 0.7)
    barely = replace(base, plain=replace(base.plain, pooled=Scores(1.0, 1.0, 1.0)))
    rolling = replace(base, plain=replace(base.plain, pooled=Scores(1.0, 1.0, 1.0 - 1e-12)))
    assert exit_verdict(barely, rolling).passed  # 1e-12 above is above: nothing is rounded


def test_verdict_needs_the_same_rows():
    other = evaluate_at_threshold({"a": np.array([0.1, 0.9])}, {"a": np.array([0, 1])}, 0.5)
    with pytest.raises(ValueError, match="different rows"):
        exit_verdict(result(GOOD, 0.7), other)


def test_threshold_is_used_as_given():
    # Threshold 0.8 on file a alarms scores >= 0.8: rows 2 and 3 (0.9, 0.8), both anomalous.
    r = evaluate_at_threshold({"a": GOOD["a"]}, {"a": LABELS["a"]}, 0.8)
    assert (r.plain.counts.tp, r.plain.counts.fp, r.plain.counts.fn) == (2, 0, 0)
    assert r.threshold == 0.8
    with pytest.raises(ValueError, match="finite"):
        evaluate_at_threshold({"a": GOOD["a"]}, {"a": LABELS["a"]}, float("nan"))


def test_check_helpers_name_the_difference():
    assert check_manifest_hashes("a" * 64, {"x.json": "a" * 64}) == []
    assert "y.json" in check_manifest_hashes("a" * 64, {"y.json": "b" * 64})[0]
    assert check_floor("c", {"s": 1.0}, {"s": 1.0 + 1e-12}) == []
    assert "std_floor[s]" in check_floor("c", {"s": 1.0}, {"s": 2.0})[0]
    assert "sensors differ" in check_floor("c", {"s": 1.0}, {"t": 1.0})[0]
    assert check_value("c", "k", 100, 100) == []
    assert "sklearn_version" in check_value("c", "sklearn_version", "1.9", "1.10.0")[0]
    assert "rows_per_file" in check_value("c", "rows_per_file", 295, 296)[0]
    assert check_threshold("c", 0.5, 0.5 * (1 + 1e-12)) == []
    assert "threshold" in check_threshold("c", 0.5, 0.6)[0]


def test_score_detectors_masks_unscored_rows_and_aligns_labels():
    frame = pd.DataFrame({"s": [0.0, 1.0, 2.0, 3.0]})
    scored = np.array([False, False, True, True])
    files = {"f": (frame, scored, np.array([1, 1, 0, 1]))}  # prefix labels must not appear
    scores, labels = score_detectors(files, {"neg": lambda s, m: -s["s"].to_numpy()[m]})
    assert labels["f"].tolist() == [0, 1]
    assert scores["neg"]["f"].tolist() == [-2.0, -3.0]
    with pytest.raises(ValueError, match="differ in length"):
        score_detectors(files, {"bad": lambda s, m: np.zeros(3)})


def test_report_has_verdict_plain_before_adjusted_flag_all_and_ap_for_all():
    results = {"rolling z-score": result(MEDIOCRE, 0.7), "isolation forest": result(GOOD, 0.7)}
    verdict = exit_verdict(results["isolation forest"], results["rolling z-score"])
    text = format_report(["- header"], ["a check"], results, verdict)
    assert "EXIT CRITERION: PASS" in text
    head = next(line for line in text.splitlines() if line.startswith("| detector | plain P"))
    assert head.index("plain F1") < head.index("adj F1") < head.index("AP")
    flag_row = next(line for line in text.splitlines() if line.startswith("| flag-every-row | 0.3"))
    cells = [cell.strip() for cell in flag_row.strip("|").split("|")]
    assert cells[7] == "0.300"  # AP of a constant score is the anomaly share
    assert "- a check" in text and "- header" in text
    assert "| a |" in text and "| b |" in text  # per-file rows


def test_no_module_in_src_selects_the_test_split():
    src = Path(__file__).resolve().parents[1] / "src" / "telltale"
    for path in src.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"split_ids\([^)]*[\"']test[\"']", text), path
