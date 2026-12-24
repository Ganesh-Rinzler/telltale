"""Tests for the HTTP layer: validation (422), equality with the offline path, startup refusal."""

import json
import logging
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from telltale_api.main import StartupError, create_app

from telltale.data.cmapss import FEATURE_COLUMNS
from telltale.rul.features import transform
from telltale.serving.anomaly import SENSORS


@pytest.fixture(scope="module")
def client(world):
    with TestClient(create_app(world.settings)) as c:
        yield c


def cycles_payload(world, unit=1, upto=50):
    engine = world.frame[(world.frame["unit"] == unit) & (world.frame["cycle"] <= upto)]
    rows = engine[["cycle", *FEATURE_COLUMNS]].to_dict("records")
    return {"cycles": [{**row, "cycle": int(row["cycle"])} for row in rows]}


def rows_payload(world, n=None):
    frame = world.recording if n is None else world.recording.iloc[:n]
    return {
        "rows": [
            {"datetime": t.isoformat(), **{s: float(row[s]) for s in SENSORS}}
            for t, row in frame.iterrows()
        ]
    }


# --- health ---


def test_health_lists_both_families_with_their_hashes(client, world):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert set(body["models"]) == {"rul", "anomaly"}
    assert len(body["models"]["rul"]["version"]) == 16
    assert "rul_point.joblib" in body["models"]["rul"]["artifacts"]
    assert "iforest.json" in body["models"]["anomaly"]["configs"]


# --- /rul/predict ---


def test_a_valid_history_returns_the_documented_fields(client, world):
    response = client.post("/rul/predict", json=cycles_payload(world))
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "id",
        "point",
        "interval",
        "lower_bound",
        "method",
        "cycles_observed",
        "model_version",
        "notes",
    }
    assert body["method"] == "cqr" and body["cycles_observed"] == 50
    assert body["lower_bound"] == body["interval"]["lower"]
    assert body["interval"]["level"] == pytest.approx(0.9)
    assert body["model_version"] == client.get("/health").json()["models"]["rul"]["version"]
    assert body["notes"]  # 50 cycles is a short history


def test_the_api_equals_the_offline_pipeline_on_a_synthetic_engine(client, world):
    body = client.post("/rul/predict", json=cycles_payload(world, unit=3, upto=60)).json()
    b = world.bundle
    x = transform(world.frame, b.spec, world.gbm.k).loc[[(3, 60)]]
    assert body["point"] == pytest.approx(float(b.point.predict(x)[0]), rel=1e-12)


def mutate(payload, change):
    payload = deepcopy(payload)
    change(payload)
    return payload


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(cycles=[]),
        lambda p: p["cycles"][3].pop("sensor_7"),
        lambda p: p["cycles"][3].update(extra=1.0),
        lambda p: p["cycles"][3].update(sensor_7="1.5"),
        lambda p: p["cycles"][3].update(sensor_7=True),
        lambda p: p["cycles"][3].update(sensor_7=None),
        lambda p: p["cycles"][3].update(cycle=3.5),
        lambda p: p["cycles"].pop(2),  # a gap
        lambda p: p["cycles"].reverse(),  # not in order
        lambda p: [row.update(cycle=row["cycle"] + 1) for row in p["cycles"]],  # starts at 2
        lambda p: p.update(unexpected=1),
    ],
)
def test_bad_rul_requests_are_422(client, world, change):
    response = client.post("/rul/predict", json=mutate(cycles_payload(world, upto=10), change))
    assert response.status_code == 422


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_422(client, world, bad):
    text = json.dumps(cycles_payload(world, upto=5))
    first = text.index('"sensor_2": ') + len('"sensor_2": ')
    end = min(i for i in (text.index(",", first), text.index("}", first)))
    response = client.post(
        "/rul/predict",
        content=text[:first] + bad + text[end:],
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422


def test_too_many_cycles_are_422(world):
    small = replace(world.settings, max_cycles=20)
    with TestClient(create_app(small)) as c:
        assert c.post("/rul/predict", json=cycles_payload(world, upto=20)).status_code == 200
        response = c.post("/rul/predict", json=cycles_payload(world, upto=21))
    assert response.status_code == 422 and "at most 20" in response.text


def test_the_422_names_the_bad_row(client, world):
    payload = cycles_payload(world, upto=6)
    del payload["cycles"][2]
    assert "row 3 has cycle 4" in client.post("/rul/predict", json=payload).text


# --- /anomaly/score ---


def test_a_valid_recording_returns_scores_and_alarms(client, world):
    response = client.post("/anomaly/score", json=rows_payload(world))
    assert response.status_code == 200
    body = response.json()
    window = world.iforest.window_rows
    assert body["rows_not_scored"] == window
    assert body["n_rows"] == len(world.recording)
    assert len(body["scores"]) == len(world.recording) - window
    assert body["n_alarms"] == sum(row["alarm"] for row in body["scores"])
    assert body["threshold"] == world.iforest.threshold
    assert body["scores"][0]["datetime"].startswith(world.recording.index[window].isoformat()[:19])
    assert all(row["alarm"] == (row["score"] >= body["threshold"]) for row in body["scores"])


def test_a_recording_of_exactly_the_window_length_says_why_it_is_refused(client, world):
    window = world.iforest.window_rows
    response = client.post("/anomaly/score", json=rows_payload(world, n=window))
    assert response.status_code == 422
    assert f"at least {window + 1} rows" in response.text
    assert "never scored" in response.text and "nothing to score" in response.text


def test_one_more_row_than_the_window_is_scored(client, world):
    window = world.iforest.window_rows
    body = client.post("/anomaly/score", json=rows_payload(world, n=window + 1)).json()
    assert len(body["scores"]) == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p["rows"][5].pop("current"),
        lambda p: p["rows"][5].update(extra=1.0),
        lambda p: p["rows"][5].update(current="1"),
        lambda p: p["rows"][5].update(datetime="yesterday"),
        lambda p: p["rows"].reverse(),
        lambda p: p["rows"][6].update(datetime=p["rows"][5]["datetime"]),  # a repeat
        lambda p: p["rows"][6].update(datetime="2020-03-09T10:00:06+00:00"),  # mixed time zones
    ],
)
def test_bad_anomaly_requests_are_422(client, world, change):
    assert (
        client.post("/anomaly/score", json=mutate(rows_payload(world), change)).status_code == 422
    )


def test_too_many_rows_are_422(world):
    small = replace(world.settings, max_rows=50)
    with TestClient(create_app(small)) as c:
        response = c.post("/anomaly/score", json=rows_payload(world, n=60))
    assert response.status_code == 422 and "at most 50" in response.text


# --- startup refusal ---


def start(w):
    with TestClient(create_app(w.settings)):
        pass


def test_a_changed_config_stops_the_service_from_starting(tampered):
    path = tampered.configs_dir / "rul_intervals.json"
    path.write_bytes(path.read_bytes().replace(b'"cqr_q": 5.0', b'"cqr_q": 5.5'))
    with pytest.raises(StartupError, match="rul_intervals.json differs"):
        start(tampered)


def test_a_changed_artifact_stops_the_service_from_starting(tampered):
    path = tampered.models_dir / "rul_quantile_high.joblib"
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(StartupError, match="rul_quantile_high.joblib differs"):
        start(tampered)


def test_a_missing_manifest_stops_the_service_from_starting(tampered):
    (tampered.models_dir / "manifest.json").unlink()
    with pytest.raises(StartupError, match="build_models.py"):
        start(tampered)


def test_every_problem_is_listed_not_just_the_first(tampered):
    (tampered.models_dir / "iforest.joblib").unlink()
    (tampered.configs_dir / "iforest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(StartupError) as error:
        start(tampered)
    assert "iforest.joblib is missing" in str(error.value)
    assert "iforest.json differs" in str(error.value)


# --- 422 for input problems, 500 without detail for everything else ---


def test_a_value_too_large_to_standardize_is_a_422_with_a_reason(client, world):
    payload = cycles_payload(world, upto=30)
    payload["cycles"][-1]["sensor_2"] = 1e308
    response = client.post("/rul/predict", json=payload)
    assert response.status_code == 422
    assert "too large" in response.text and "Traceback" not in response.text


def huge_reading(world, value, flat_window_for=None):
    """A valid recording with one reading of `value` in the last row of the first sensor."""
    payload = rows_payload(world)
    if flat_window_for:  # a flat first window: the scale is then the std floor
        window = world_window(world)
        for row in payload["rows"][:window]:
            row[flat_window_for] = payload["rows"][0][flat_window_for]
    payload["rows"][-1][SENSORS[0]] = value
    return payload


def world_window(world) -> int:
    return world.iforest.window_rows


def last_row(response):
    return response.json()["scores"][-1]


def test_a_huge_anomaly_reading_over_a_small_scale_is_rejected_as_422(world, monkeypatch):
    """Standardizing 1e308 over a scale below 1 overflows to infinity: an input error."""
    with TestClient(create_app(world.settings)) as c:
        service = c.app.state.anomaly
        monkeypatch.setattr(service, "std_floor", service.std_floor * 0 + 1e-3)
        response = c.post(
            "/anomaly/score", json=huge_reading(world, 1e308, flat_window_for=SENSORS[0])
        )
    assert response.status_code == 422
    assert "too large to be standardized" in response.text and "Traceback" not in response.text


def test_a_huge_anomaly_reading_over_a_scale_of_one_or_more_saturates_and_is_scored(
    world, monkeypatch
):
    """1e308 stays finite when standardized and the forest saturates: it is scored, with the same
    score as any reading beyond what the forest was fitted on. Nothing is rejected and nothing
    fails. Whether that score raises an alarm depends on the forest and the threshold; in this
    toy world it does not, so no alarm is asserted."""
    with TestClient(create_app(world.settings)) as c:
        service = c.app.state.anomaly
        monkeypatch.setattr(service, "std_floor", service.std_floor * 0 + 10.0)
        flat = SENSORS[0]
        responses = {
            value: c.post("/anomaly/score", json=huge_reading(world, value, flat_window_for=flat))
            for value in (1e308, 1e39, 1e3)
        }
    assert {r.status_code for r in responses.values()} == {200}
    scores = {value: last_row(r)["score"] for value, r in responses.items()}
    assert np.isfinite(scores[1e308])
    assert scores[1e308] == scores[1e39] == scores[1e3]  # saturated: beyond the fitted range


@pytest.fixture
def quiet_client(world):
    """A client that returns the 500 instead of re-raising it, as a real server does."""
    with TestClient(create_app(world.settings), raise_server_exceptions=False) as c:
        yield c


@pytest.mark.parametrize("error", [ValueError("secret detail"), RuntimeError("secret detail")])
@pytest.mark.parametrize(
    ("path", "target", "payload"),
    [("/rul/predict", "rul", cycles_payload), ("/anomaly/score", "anomaly", rows_payload)],
)
def test_an_internal_failure_is_a_500_with_a_fixed_body_and_a_log_entry(
    quiet_client, world, monkeypatch, caplog, error, path, target, payload
):
    def broken(*args, **kwargs):
        raise error

    method = "predict" if target == "rul" else "score"
    monkeypatch.setattr(getattr(quiet_client.app.state, target), method, broken)
    with caplog.at_level(logging.ERROR, logger="telltale_api"):
        response = quiet_client.post(path, json=payload(world))
    assert response.status_code == 500
    assert response.json() == {"detail": "internal error"}
    assert "secret detail" not in response.text and "Traceback" not in response.text
    assert "secret detail" in caplog.text and "Traceback" in caplog.text
