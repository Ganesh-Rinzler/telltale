"""Tests for printing and metric names of a detector result."""

import numpy as np

from telltale.anomaly import report
from telltale.anomaly.detector_eval import evaluate_scores
from telltale.anomaly.report import format_result, result_metrics

SCORES = {"a/1": np.array([0.1, 0.2, 0.9, 0.8, 0.3]), "b/2": np.array([0.1, 0.2, 0.7, 0.3, 0.4])}
LABELS = {"a/1": np.array([0, 0, 1, 1, 0]), "b/2": np.array([0, 0, 1, 0, 0])}


def test_table_has_reference_ap_alarm_rate_and_per_file_rows():
    text = "\n".join(format_result(evaluate_scores(SCORES, LABELS), "w=30  "))
    assert text.startswith("w=30   threshold=0.7000")
    for expected in ("plain", "adjusted", "flag-all", "pooled average precision: 1.000"):
        assert expected in text
    assert "alarm rate at the chosen threshold: 0.3000" in text
    assert "plain F1 minus flag-all F1: +0.5385" in text
    assert "a/1" in text and "b/2" in text
    assert "equals flag-every-row" not in text


def test_equals_line_only_on_identical_counts():
    flat = {key: np.zeros(5) for key in SCORES}
    text = "\n".join(format_result(evaluate_scores(flat, LABELS), "x"))
    assert "The chosen threshold equals flag-every-row: identical pooled counts." in text


def test_metric_names():
    metrics = result_metrics(evaluate_scores(SCORES, LABELS))
    expected = {
        "pooled_precision_plain",
        "pooled_recall_adjusted",
        "pooled_f1_plain",
        "pooled_ap",
        "flag_all_precision",
        "flag_all_recall",
        "flag_all_f1",
        "alarm_rate",
        "f1_gap_to_flag_all",
        "f1_plain.a/1",
        "f1_adjusted.b/2",
        "ap.a/1",
        "flag_all_f1.b/2",
    }
    assert expected <= set(metrics)
    assert all(isinstance(value, float) for value in metrics.values())


def test_comparison_table_rows_and_reference():
    from telltale.anomaly.report import format_comparison

    result = evaluate_scores(SCORES, LABELS)
    text = "\n".join(format_comparison({"model": result, "other": result}))
    for expected in ("model", "other", "flag-all", "AP", "alarm rate", "0.3000"):
        assert expected in text
    assert len(text.splitlines()) == 4  # header, two detectors, flag-all
    import pytest

    with pytest.raises(ValueError):
        format_comparison({})


def test_log_result_passes_config_files_to_the_tracked_run(monkeypatch, tmp_path):
    seen = {}

    class FakeRun:
        def log_metrics(self, metrics):
            seen["metrics"] = metrics

    class FakeContext:
        def __enter__(self):
            return FakeRun()

        def __exit__(self, *exc):
            return False

    def fake_tracked_run(experiment, split, params, **kwargs):
        seen.update(experiment=experiment, split=split, params=params, **kwargs)
        return FakeContext()

    monkeypatch.setattr(report, "tracked_run", fake_tracked_run)
    config = tmp_path / "a.json"
    result = evaluate_scores(SCORES, LABELS)
    report.log_result("exp", result, {"k": 1}, [config])
    assert seen["config_files"] == [config]
    assert seen["split"] == "validation" and seen["params"] == {"k": 1}
    assert seen["metrics"] == result_metrics(result)

    report.log_result("exp", result, {"k": 1})
    assert list(seen["config_files"]) == []
