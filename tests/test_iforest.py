"""Tests for the Isolation Forest: fit rows, determinism, scores, selection rule."""

import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.detector_eval import evaluate_scores
from telltale.anomaly.iforest import (
    GRID,
    IForestResult,
    IForestSettings,
    choose_setting,
    evaluate_iforest,
    fit_iforest,
    iforest_scores,
    training_rows,
)

PREFIX = 12
K = 5
SMALL = IForestSettings(k=K, n_estimators=20, max_samples=64)


def make_file(rows: int, seed: int, anomalous=(), value_shift: float = 0.0):
    """A prepared file: 2 sensors of noise, a scored mask, labels (1 on the given rows)."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(rows, 2)) + value_shift, columns=["a", "b"])
    labels = np.zeros(rows, dtype=int)
    labels[list(anomalous)] = 1
    return frame, np.arange(rows) >= PREFIX, labels


def make_files():
    return {
        "x/long": make_file(200, 1),
        "x/mid": make_file(120, 2, anomalous=range(60, 80)),
        "x/short": make_file(50, 3),
    }


def test_each_file_contributes_exactly_m_and_m_is_the_smallest_count():
    files = make_files()
    rows, m = training_rows(files, K)
    # Candidates: long 188, mid 108-20=88, short 38. So m = 38 and 3 files x 38 rows.
    assert m == 38
    assert len(rows) == 3 * 38
    index_blocks = [rows.index[i * m : (i + 1) * m] for i in range(3)]  # sorted id order
    assert all(block.is_monotonic_increasing for block in index_blocks)


def test_anomalous_and_prefix_rows_never_appear():
    files = make_files()
    # Mark rows with a huge raw value; sampled feature rows must never carry it in a raw column.
    for file_id in ("x/mid", "x/long"):
        frame, scored, labels = files[file_id]
        frame = frame.copy()
        frame.loc[labels == 1, "a"] = 1e6
        frame.loc[: PREFIX - 1, "b"] = -1e6
        files[file_id] = (frame, scored, labels)
    rows, _ = training_rows(files, K)
    assert (rows["a"].abs() < 1e5).all()
    assert (rows["b"].abs() < 1e5).all()


def test_same_seed_same_rows_different_seed_different_rows():
    files = make_files()
    first, _ = training_rows(files, K, seed=7)
    again, _ = training_rows(files, K, seed=7)
    other, _ = training_rows(files, K, seed=8)
    pd.testing.assert_frame_equal(first, again)
    assert not first.equals(other)


def test_sample_does_not_depend_on_dict_order():
    files = make_files()
    reordered = {key: files[key] for key in reversed(list(files))}
    a, _ = training_rows(files, K)
    b, _ = training_rows(reordered, K)
    pd.testing.assert_frame_equal(a, b)


def test_file_without_normal_scored_rows_raises():
    files = make_files()
    frame, scored, _ = files["x/short"]
    files["x/short"] = (frame, scored, np.ones(len(frame), dtype=int))
    with pytest.raises(ValueError, match="no normal scored rows"):
        training_rows(files, K)
    with pytest.raises(ValueError, match="No training files"):
        training_rows({}, K)


def test_fit_is_deterministic():
    files = make_files()
    frame, scored, _ = files["x/long"]
    first = iforest_scores(fit_iforest(files, SMALL), frame, scored)
    second = iforest_scores(fit_iforest(files, SMALL), frame, scored)
    np.testing.assert_array_equal(first, second)


def test_far_rows_score_higher_and_scores_align_with_scored_rows():
    files = make_files()
    fitted = fit_iforest(files, SMALL)
    frame, scored, _ = make_file(100, 9)
    frame.loc[60:62, :] = 25.0  # far from normal
    scores = iforest_scores(fitted, frame, scored)
    assert len(scores) == scored.sum()
    position = np.arange(len(frame))[scored]
    far = scores[np.isin(position, [60, 61, 62])]
    near = scores[~np.isin(position, range(60, 68))]
    assert far.min() > np.percentile(near, 95)


def test_evaluate_reports_a_result_with_the_settings():
    files = make_files()
    fitted = fit_iforest(files, SMALL)
    frame, scored, _ = make_file(100, 9)
    frame.loc[60:70, :] = 25.0
    labels = np.zeros(100, dtype=int)
    labels[60:71] = 1
    result = evaluate_iforest(fitted, {"v/1": (frame, scored, labels)})
    assert result.settings == SMALL
    assert result.plain.pooled.f1 > result.flag_all.pooled.f1


def _result(settings: IForestSettings, perfect: bool) -> IForestResult:
    scores = {"f": np.array([0.1, 0.2, 0.9, 0.3])}
    labels = {"f": np.array([0, 0, 1, 0] if perfect else [1, 0, 0, 1])}
    return IForestResult(settings=settings, **vars(evaluate_scores(scores, labels)))


def test_best_f1_beats_a_simpler_setting():
    simple = _result(IForestSettings(10, 100, 256), perfect=False)
    better = _result(IForestSettings(100, 300, 1024), perfect=True)
    assert choose_setting([simple, better]) is better


def test_ties_go_to_smaller_k_then_fewer_trees_then_smaller_max_samples():
    a = _result(IForestSettings(30, 300, 1024), perfect=True)
    b = _result(IForestSettings(30, 100, 1024), perfect=True)
    c = _result(IForestSettings(30, 100, 256), perfect=True)
    d = _result(IForestSettings(100, 100, 256), perfect=True)
    assert choose_setting([a, b, c, d]) is c
    e = _result(IForestSettings(10, 300, 1024), perfect=True)
    assert choose_setting([a, b, c, d, e]) is e
    with pytest.raises(ValueError):
        choose_setting([])


def test_grid_is_the_approved_twelve():
    assert len(GRID) == 12 and len(set(GRID)) == 12
    assert {s.k for s in GRID} == {10, 30, 100}
    assert {s.n_estimators for s in GRID} == {100, 300}
    assert {s.max_samples for s in GRID} == {256, 1024}
