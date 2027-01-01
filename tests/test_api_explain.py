"""The explain endpoints: round trips, the order and text of the conflict checks, no writes."""

import logging
import re
import uuid
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, inspect, select
from telltale_api.main import create_app
from telltale_api.settings import Settings
from telltale_api.tables import AnomalyEvent, AnomalyRun, ModelVersion, RulPrediction
from test_api import cycles_payload, rows_payload

from telltale.serving.anomaly import SENSORS


@pytest.fixture
def app(world):
    return create_app(world.settings)


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c


@pytest.fixture
def quiet_client(app):
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def predicted(client, world, **kwargs):
    body = cycles_payload(world, **kwargs)
    response = client.post("/rul/predict", json=body)
    assert response.status_code == 200
    return response.json(), body


def scored(client, world):
    body = rows_payload(world)
    response = client.post("/anomaly/score", json=body)
    assert response.status_code == 200
    return response.json(), body


def explain_rul(client, prediction, body, **extra):
    return client.post(f"/predictions/{prediction['id']}/explain", json={**body, **extra})


def explain_run(client, run, body, rows, **extra):
    return client.post(
        f"/anomaly/runs/{run['id']}/explain", json={**body, "row_indexes": rows, **extra}
    )


def table_counts(app):
    with app.state.session_factory() as session:
        counts = {
            t.__tablename__: session.scalar(select(func.count()).select_from(t))
            for t in (ModelVersion, RulPrediction, AnomalyRun, AnomalyEvent)
        }
        return counts, sorted(inspect(session.get_bind()).get_table_names())


# --- RUL ---


def test_a_prediction_can_be_explained_and_the_parts_add_up(client, world):
    prediction, body = predicted(client, world)
    response = explain_rul(client, prediction, body)
    assert response.status_code == 200
    out = response.json()
    assert out["prediction_id"] == prediction["id"]
    assert out["model_version"] == prediction["model_version"]
    assert out["point"] == pytest.approx(prediction["point"], abs=1e-9)
    assert out["interval"] == prediction["interval"]
    total = out["base_value"] + sum(f["contribution"] for f in out["features"])
    assert total + out["other_contribution"] == pytest.approx(out["point"], abs=1e-6)
    assert out["base_value"] + sum(s["contribution"] for s in out["sensors"]) == pytest.approx(
        out["point"], abs=1e-6
    )
    assert len(out["features"]) == 10 and out["n_other"] > 0
    assert "point model only" in out["units"] and "tree_path_dependent" in out["method"]


def test_top_n_is_honoured_and_does_not_change_the_hash_check(client, world):
    prediction, body = predicted(client, world)
    for top_n in (1, 64):
        out = explain_rul(client, prediction, body, top_n=top_n).json()
        assert len(out["features"]) == min(top_n, len(out["features"]) + out["n_other"])
    assert len(explain_rul(client, prediction, body, top_n=3).json()["features"]) == 3


def test_the_response_has_only_the_documented_fields_and_no_history(client, world):
    prediction, body = predicted(client, world)
    out = explain_rul(client, prediction, body).json()
    assert set(out) == {
        "prediction_id",
        "model_version",
        "method",
        "units",
        "point",
        "base_value",
        "features",
        "other_contribution",
        "n_other",
        "sensors",
        "interval",
        "notes",
    }
    assert set(out["features"][0]) == {"name", "sensor", "statistic", "value", "contribution"}
    assert len(out["features"]) <= 10 and len(out["sensors"]) < len(body["cycles"])


def test_two_explain_calls_give_identical_bodies_and_write_nothing(app, client, world):
    prediction, body = predicted(client, world)
    before = table_counts(app)
    first = explain_rul(client, prediction, body)
    second = explain_rul(client, prediction, body)
    assert first.json() == second.json()
    assert table_counts(app) == before
    assert "alembic_version" in before[1] and "explanations" not in before[1]


def test_the_notes_name_the_report_and_have_no_decimal_number(client, world):
    prediction, body = predicted(client, world)
    notes = explain_rul(client, prediction, body).json()["notes"]
    assert any("stage4_validation_faithfulness.md" in n for n in notes)
    assert any("not explained" in n for n in notes)
    assert not any(re.search(r"\d\.\d", n) for n in notes)


@pytest.mark.parametrize("top_n", [0, 65, -1, 1.5, "3", True])
def test_a_bad_top_n_is_422(client, world, top_n):
    prediction, body = predicted(client, world)
    assert explain_rul(client, prediction, body, top_n=top_n).status_code == 422


def test_an_unknown_field_is_422(client, world):
    prediction, body = predicted(client, world)
    assert explain_rul(client, prediction, body, extra=1).status_code == 422


def test_a_malformed_id_is_422_and_an_unknown_id_is_404(client, world):
    _, body = predicted(client, world)
    assert client.post("/predictions/not-a-uuid/explain", json=body).status_code == 422
    unknown = client.post(f"/predictions/{uuid.uuid4()}/explain", json=body)
    assert unknown.status_code == 404 and unknown.json() == {"detail": "no such prediction"}


def test_too_many_cycles_is_422(client, world):
    prediction, _ = predicted(client, world)
    small = Settings(
        world.models_dir,
        world.configs_dir,
        world.splits_dir,
        max_cycles=40,
        database_url="sqlite://",
    )
    with TestClient(create_app(small)) as c:
        assert explain_rul(c, prediction, cycles_payload(world, upto=60)).status_code == 422


@pytest.mark.parametrize("change", ["value", "drop"])
def test_another_history_is_409_with_both_hash_prefixes(client, world, change):
    prediction, body = predicted(client, world)
    other = deepcopy(body)
    if change == "value":
        other["cycles"][10]["sensor_2"] += 1e-9
    else:
        other["cycles"].pop()
    response = explain_rul(client, prediction, other)
    assert response.status_code == 409
    detail = response.json()["detail"]
    with client.app.state.session_factory() as session:
        stored = session.get(RulPrediction, uuid.UUID(prediction["id"])).input_sha256
    assert f"recorded hash {stored[:12]}..." in detail and "sent hash" in detail
    assert stored[:13] not in detail  # twelve characters, not more


def test_a_record_of_another_model_version_is_409_and_checked_before_the_hash(app, client, world):
    prediction, body = predicted(client, world)
    with app.state.session_factory() as session:
        row = session.get(RulPrediction, uuid.UUID(prediction["id"]))
        row.model_version.version = "0" * 16
        session.commit()
    wrong_history = deepcopy(body)
    wrong_history["cycles"].pop()
    response = explain_rul(client, prediction, wrong_history)  # both conflicts: version first
    assert response.status_code == 409
    assert "model version " + "0" * 16 in response.json()["detail"]
    assert "cannot be explained here" in response.json()["detail"]


def test_a_recomputed_point_that_differs_is_a_500_with_a_fixed_body(
    app, quiet_client, world, caplog
):
    prediction, body = predicted(quiet_client, world)
    with app.state.session_factory() as session:
        session.get(RulPrediction, uuid.UUID(prediction["id"])).point += 1.0
        session.commit()
    with caplog.at_level(logging.ERROR, logger="telltale_api"):
        response = explain_rul(quiet_client, prediction, body)
    assert response.status_code == 500 and response.json() == {"detail": "internal error"}
    assert "recomputed point" in caplog.text


# --- anomaly ---


def test_a_run_can_be_explained_row_by_row(client, world):
    run, body = scored(client, world)
    window = world.iforest.window_rows
    rows = [window + 3, 125, 130]
    response = explain_run(client, run, body, rows, top_n=4)
    assert response.status_code == 200
    out = response.json()
    assert out["run_id"] == run["id"] and out["model_version"] == run["model_version"]
    assert out["threshold"] == run["threshold"]
    assert [r["row_index"] for r in out["rows"]] == rows
    for row in out["rows"]:
        listed = run["scores"][row["row_index"] - window]
        assert row["score"] == listed["score"] and row["alarm"] == listed["alarm"]
        assert row["datetime"].startswith(listed["datetime"][:19])
        assert len(row["features"]) == 4
        if not row["rescale_flag"]:
            total = out["base_score"] + sum(f["contribution"] for f in row["features"])
            assert total + row["other_contribution"] == pytest.approx(row["score"], abs=1e-9)
        assert {s["sensor"] for s in row["sensors"]} == set(SENSORS)
        assert len(row["deviation"]["outside"]) + row["deviation"]["n_inside"] == len(SENSORS)
    assert "0.5th to 99.5th percentile" in out["deviation_convention"]
    assert "rescaling" in out["units"]
    assert out["rows"][1]["score"] > out["rows"][0]["score"]  # a burst row against a quiet one


def test_the_deviation_view_flags_the_burst_sensors(client, world):
    run, body = scored(client, world)
    out = explain_run(client, run, body, [125]).json()["rows"][0]
    assert out["deviation"]["outside"]
    assert all(o["sensor"] in SENSORS and o["deviation"] != 0 for o in out["deviation"]["outside"])


def test_anomaly_explain_is_repeatable_and_writes_nothing(app, client, world):
    run, body = scored(client, world)
    before = table_counts(app)
    first = explain_run(client, run, body, [125, 126])
    second = explain_run(client, run, body, [125, 126])
    assert first.status_code == 200 and first.json() == second.json()
    assert table_counts(app) == before


def test_the_anomaly_notes_name_the_report_and_have_no_decimal_number(client, world):
    run, body = scored(client, world)
    notes = explain_run(client, run, body, [125]).json()["notes"]
    assert any("stage4_validation_faithfulness.md" in n for n in notes)
    assert not any(re.search(r"\d\.\d", n) for n in notes)


@pytest.mark.parametrize(
    "rows",
    [[], [3, 3], [0], [19], [200], [-1], list(range(20, 41)), [1.5], ["30"], [True]],
)
def test_bad_row_indexes_are_422(client, world, rows):
    run, body = scored(client, world)
    assert explain_run(client, run, body, rows).status_code == 422


def test_row_indexes_are_required_and_top_n_is_limited(client, world):
    run, body = scored(client, world)
    assert client.post(f"/anomaly/runs/{run['id']}/explain", json=body).status_code == 422
    assert explain_run(client, run, body, [30], top_n=0).status_code == 422
    assert explain_run(client, run, body, [30], top_n=41).status_code == 422
    assert explain_run(client, run, body, [30], top_n=40).status_code == 200
    assert explain_run(client, run, body, list(range(20, 40))).status_code == 200  # 20 rows


def test_the_anomaly_errors_have_the_same_order_and_codes(app, client, world):
    run, body = scored(client, world)
    assert client.post(
        f"/anomaly/runs/{uuid.uuid4()}/explain", json={**body, "row_indexes": [30]}
    ).json() == {"detail": "no such run"}
    other = deepcopy(body)
    other["rows"][50][SENSORS[0]] += 1e-9
    response = explain_run(client, run, other, [30])
    assert response.status_code == 409 and "recorded hash" in response.json()["detail"]
    with app.state.session_factory() as session:
        session.get(AnomalyRun, uuid.UUID(run["id"])).model_version.version = "f" * 16
        session.commit()
    response = explain_run(client, run, other, [30])
    assert response.status_code == 409 and "model version " + "f" * 16 in response.json()["detail"]


def test_a_stored_alarm_count_that_differs_is_a_500(app, quiet_client, world):
    run, body = scored(quiet_client, world)
    with app.state.session_factory() as session:
        session.get(AnomalyRun, uuid.UUID(run["id"])).n_alarm_rows += 1
        session.commit()
    assert explain_run(quiet_client, run, body, [125]).status_code == 500


def test_the_explain_paths_are_post_only(client, world):
    prediction, _ = predicted(client, world)
    assert client.get(f"/predictions/{prediction['id']}/explain").status_code == 405
