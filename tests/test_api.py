"""Tests for the HTTP layer: validation (422), equality with the offline path, startup refusal."""

import json
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient
from telltale_api.main import StartupError, create_app
from telltale_api.settings import Settings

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
    small = Settings(world.models_dir, world.configs_dir, world.splits_dir, max_cycles=20)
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
    small = Settings(world.models_dir, world.configs_dir, world.splits_dir, max_rows=50)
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
