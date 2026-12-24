"""Tests that the anomaly service gives the offline pipeline's scores for one recording."""

import numpy as np
import pandas as pd
import pytest

from telltale.anomaly.iforest import iforest_scores
from telltale.anomaly.prepare import prepare_files
from telltale.serving.anomaly import AnomalyService, load_forest
from telltale.serving.errors import InputError


@pytest.fixture(scope="module")
def service(world):
    return AnomalyService(world.forest, world.iforest)


def offline_scores(world):
    """The offline route: prepare_files with the stored floor, then iforest_scores."""
    frame = world.recording.assign(anomaly=0, changepoint=0)
    stored = pd.Series(world.iforest.std_floor)
    standardized, scored, _ = prepare_files({"f": frame}, world.iforest.window_rows, stored)["f"]
    return iforest_scores(world.forest, standardized, scored), scored


def test_scores_equal_the_offline_path_and_alarms_follow_the_threshold(world, service):
    expected, scored = offline_scores(world)
    result = service.score(world.recording)
    assert np.array_equal(result.scores, expected)
    assert np.array_equal(result.alarms, expected >= world.iforest.threshold)
    assert result.rows_not_scored == world.iforest.window_rows == int((~scored).sum())
    assert len(result.times) == len(world.recording) - world.iforest.window_rows
    assert result.times[0] == world.recording.index[world.iforest.window_rows]


def test_the_burst_scores_higher_than_the_quiet_rows(world, service):
    result = service.score(world.recording)
    burst = (result.times >= world.recording.index[120]) & (
        result.times < world.recording.index[135]
    )
    assert result.scores[burst].mean() > result.scores[~burst].mean()
    assert result.alarms[burst].any()


def test_a_recording_with_exactly_the_window_length_is_refused(world, service):
    with pytest.raises(InputError, match="needs more than"):
        service.score(world.recording.iloc[: world.iforest.window_rows])


def test_a_value_too_large_to_standardize_is_an_input_error(world, service, monkeypatch):
    """With a flat first window the scale is the std floor; 1e308 over a small floor overflows."""
    window = world.iforest.window_rows
    recording = world.recording.copy()
    recording.iloc[:window] = recording.iloc[0].to_numpy()
    recording.iloc[-1, 0] = 1e308
    monkeypatch.setattr(service, "std_floor", service.std_floor * 0 + 1e-3)
    with pytest.raises(InputError, match="too large to be standardized"):
        service.score(recording)


def test_scores_do_not_depend_on_rows_after_them(world, service):
    full = service.score(world.recording)
    cut = service.score(world.recording.iloc[:150])
    assert np.array_equal(full.scores[: len(cut.scores)], cut.scores)


def test_a_loaded_forest_scores_identically(world):
    loaded = AnomalyService(load_forest(world.models_dir), world.iforest)
    expected, _ = offline_scores(world)
    assert np.array_equal(loaded.score(world.recording).scores, expected)
