"""The narrative endpoints: template only, same evidence and error order as explain, no LLM."""

import ast
import http.client
import logging
import os
import socket
import subprocess
import sys
import urllib.request
import uuid
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from telltale_api.main import create_app
from telltale_api.tables import AnomalyRun, RulPrediction
from test_api_explain import explain_rul, explain_run, predicted, scored, table_counts

from telltale.config import PROJECT_ROOT
from telltale.narrative import checker
from telltale.narrative.template import template
from telltale.serving import narrate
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


def narrate_rul(client, prediction, body, **extra):
    return client.post(f"/predictions/{prediction['id']}/narrative", json={**body, **extra})


def narrate_run(client, run, body, rows, **extra):
    return client.post(
        f"/anomaly/runs/{run['id']}/narrative", json={**body, "row_indexes": rows, **extra}
    )


# --- RUL ---


def test_a_prediction_narrative_is_the_template_of_its_evidence(client, world):
    prediction, body = predicted(client, world)
    response = narrate_rul(client, prediction, body)
    assert response.status_code == 200
    out = response.json()
    assert out["source"] == "template"
    assert out["prediction_id"] == prediction["id"]
    assert out["model_version"] == prediction["model_version"]
    assert out["narrative"] == template(out["evidence"])
    assert out["evidence"]["kind"] == "rul"
    assert out["evidence"]["point_cycles"] == pytest.approx(prediction["point"], abs=0.051)
    assert checker.check(out["narrative"], out["evidence"]).accepted


def test_the_response_points_to_both_evaluation_reports(client, world):
    prediction, body = predicted(client, world)
    out = narrate_rul(client, prediction, body).json()
    assert out["evaluation_reports"] == [
        "reports/stage4_validation_narratives.md",
        "reports/stage4_validation_narratives_round2.md",
    ]
    for path in out["evaluation_reports"]:
        assert (PROJECT_ROOT / path).is_file()
    assert "did not pass" in out["note"]
    assert set(out) == {
        "prediction_id",
        "model_version",
        "narrative",
        "evidence",
        "source",
        "evaluation_reports",
        "note",
    }


def test_the_evidence_is_the_top_of_the_explain_response(client, world):
    prediction, body = predicted(client, world)
    explained = explain_rul(client, prediction, body, top_n=10).json()
    evidence = narrate_rul(client, prediction, body).json()["evidence"]
    for listed, feature in zip(evidence["top_features"], explained["features"][:3], strict=True):
        assert (listed["sensor"], listed["statistic"]) == (feature["sensor"], feature["statistic"])
        assert listed["contribution_cycles"] == pytest.approx(feature["contribution"], abs=0.051)
    assert evidence["base_cycles"] == pytest.approx(explained["base_value"], abs=0.051)
    assert evidence["interval"]["lower"] == pytest.approx(explained["interval"]["lower"], abs=0.051)


def test_two_narrative_calls_are_identical_and_write_nothing(app, client, world):
    prediction, body = predicted(client, world)
    before = table_counts(app)
    first = narrate_rul(client, prediction, body)
    second = narrate_rul(client, prediction, body)
    assert first.status_code == 200 and first.json() == second.json()
    assert table_counts(app) == before


# --- anomaly ---


def test_an_anomaly_narrative_per_requested_row_in_the_order_asked(client, world):
    run, body = scored(client, world)
    response = narrate_run(client, run, body, [126, 125])
    assert response.status_code == 200
    out = response.json()
    assert out["source"] == "template" and out["run_id"] == run["id"]
    assert [r["row_index"] for r in out["rows"]] == [126, 125]
    for row in out["rows"]:
        assert row["evidence"]["kind"] == "anomaly"
        assert row["narrative"] == template(row["evidence"])
        assert checker.check(row["narrative"], row["evidence"]).accepted
    assert out["evaluation_reports"] == list(narrate.EVALUATION_REPORTS)


def test_anomaly_evidence_matches_the_explain_response_for_the_same_rows(client, world):
    run, body = scored(client, world)
    explained = explain_run(client, run, body, [125, 126], top_n=5).json()
    narrated = narrate_run(client, run, body, [125, 126]).json()
    for ex, nar in zip(explained["rows"], narrated["rows"], strict=True):
        assert nar["evidence"]["score"] == pytest.approx(ex["score"], abs=0.0006)
        assert nar["evidence"]["threshold"] == pytest.approx(explained["threshold"], abs=0.0006)
        assert nar["evidence"]["alarm"] == ex["alarm"]
        assert (
            nar["evidence"]["top_features"][0]["sensor"].replace("motor_", "")
            == (ex["features"][0]["sensor"])
        )


def test_anomaly_narratives_are_repeatable_and_write_nothing(app, client, world):
    run, body = scored(client, world)
    before = table_counts(app)
    first = narrate_run(client, run, body, [125, 126])
    second = narrate_run(client, run, body, [125, 126])
    assert first.status_code == 200 and first.json() == second.json()
    assert table_counts(app) == before


# --- errors: the same codes, order and text as explain ---


def bad_rul_cases(client, world):
    prediction, body = predicted(client, world)
    other = deepcopy(body)
    other["cycles"].pop()
    return [
        (prediction, other),
        ({"id": str(uuid.uuid4())}, body),
        ({"id": "not-a-uuid"}, body),
    ]


def test_rul_errors_match_explain_status_and_detail(client, world):
    for prediction, body in bad_rul_cases(client, world):
        explained = explain_rul(client, prediction, body)
        narrated = narrate_rul(client, prediction, body)
        assert narrated.status_code == explained.status_code in (404, 409, 422)
        assert narrated.json() == explained.json()


def test_an_unknown_field_is_422_and_top_n_is_not_a_narrative_field(client, world):
    prediction, body = predicted(client, world)
    assert narrate_rul(client, prediction, body, extra=1).status_code == 422
    assert narrate_rul(client, prediction, body, top_n=3).status_code == 422


def test_a_record_of_another_model_version_is_409_and_checked_before_the_hash(app, client, world):
    prediction, body = predicted(client, world)
    with app.state.session_factory() as session:
        session.get(RulPrediction, uuid.UUID(prediction["id"])).model_version.version = "0" * 16
        session.commit()
    wrong_history = deepcopy(body)
    wrong_history["cycles"].pop()
    response = narrate_rul(client, prediction, wrong_history)
    assert response.status_code == 409 and "model version " + "0" * 16 in response.json()["detail"]


def test_a_recomputed_point_that_differs_is_a_500_with_a_fixed_body(
    app, quiet_client, world, caplog
):
    prediction, body = predicted(quiet_client, world)
    with app.state.session_factory() as session:
        session.get(RulPrediction, uuid.UUID(prediction["id"])).point += 1.0
        session.commit()
    with caplog.at_level(logging.ERROR, logger="telltale_api"):
        response = narrate_rul(quiet_client, prediction, body)
    assert response.status_code == 500 and response.json() == {"detail": "internal error"}


@pytest.mark.parametrize("rows", [[], [3, 3], [0], [200], [-1], list(range(20, 41)), [1.5], [True]])
def test_bad_row_indexes_are_422_like_explain(client, world, rows):
    run, body = scored(client, world)
    narrated = narrate_run(client, run, body, rows)
    assert narrated.status_code == 422
    assert narrated.json() == explain_run(client, run, body, rows).json()


def test_anomaly_errors_match_explain_status_and_detail(app, client, world):
    run, body = scored(client, world)
    unknown = {"id": str(uuid.uuid4())}
    other = deepcopy(body)
    other["rows"][50][SENSORS[0]] += 1e-9
    cases = [(unknown, body), (run, other)]
    for record, sent in cases:
        explained = explain_run(client, record, sent, [30])
        narrated = narrate_run(client, record, sent, [30])
        assert narrated.status_code == explained.status_code in (404, 409)
        assert narrated.json() == explained.json()
    with app.state.session_factory() as session:
        session.get(AnomalyRun, uuid.UUID(run["id"])).model_version.version = "f" * 16
        session.commit()
    response = narrate_run(client, run, other, [30])
    assert response.status_code == 409 and "model version " + "f" * 16 in response.json()["detail"]


def test_a_stored_alarm_count_that_differs_is_a_500(app, quiet_client, world):
    run, body = scored(quiet_client, world)
    with app.state.session_factory() as session:
        session.get(AnomalyRun, uuid.UUID(run["id"])).n_alarm_rows += 1
        session.commit()
    assert narrate_run(quiet_client, run, body, [125]).status_code == 500


def test_an_exact_zero_contribution_is_422_for_the_narrative_and_200_for_explain(
    app, client, world
):
    """A listed feature with a contribution of exactly 0 has no "raises" or "lowers"."""
    prediction, body = predicted(client, world)
    service = app.state.rul_explain
    original = service.explain

    def with_a_zero(history, top_n):
        result = original(history, top_n)
        zeroed = [replace(result.features[0], contribution=0.0), *result.features[1:]]
        return replace(result, features=zeroed)

    service.explain = with_a_zero
    narrated = narrate_rul(client, prediction, body)
    assert narrated.status_code == 422
    assert "no narrative can be built" in narrated.json()["detail"]
    assert "exactly zero" in narrated.json()["detail"]
    assert explain_rul(client, prediction, body).status_code == 200


def test_the_narrative_paths_are_post_only(client, world):
    prediction, _ = predicted(client, world)
    assert client.get(f"/predictions/{prediction['id']}/narrative").status_code == 405


# --- no language model, no network ---

FORBIDDEN = {
    "llm",
    "generate",
    "prompt",
    "candidates",
    "narrative_config",
    "selection",
    "checker",
    "cache_check",
    "evaluation",
    "inputs",
    "points",
    "report",
    "round2_points",
}


def narrative_imports(path: Path) -> set[str]:
    """Names of telltale.narrative modules a source file imports, however it spells it."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            if parts[:2] == ["telltale", "narrative"]:
                found.update(parts[2:3] or [a.name for a in node.names])
        elif isinstance(node, ast.Import):
            found.update(a.name.split(".")[2] for a in node.names if a.name.count(".") >= 2)
    return found


def test_the_serving_path_imports_no_llm_module_in_its_source():
    api = PROJECT_ROOT / "services" / "api" / "telltale_api"
    serving = PROJECT_ROOT / "src" / "telltale" / "serving"
    for path in [*api.glob("*.py"), *serving.glob("*.py")]:
        assert not (narrative_imports(path) & FORBIDDEN), path.name
    assert narrative_imports(serving / "narrate.py") == {"evidence", "template"}


def test_importing_the_app_loads_no_llm_module():
    code = (
        "import sys, telltale_api.main;"
        "bad = sorted(m for m in sys.modules if m.startswith('telltale.narrative.')"
        f" and m.split('.')[2] in {sorted(FORBIDDEN)!r});"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "services" / "api")}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=PROJECT_ROOT, env=env
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_both_narrative_endpoints_make_no_network_call(monkeypatch, client, world):
    prediction, body = predicted(client, world)
    run, rows = scored(client, world)

    def refuse(*args, **kwargs):
        raise AssertionError("a network call was attempted")

    # Not socket.socket.connect itself: on Windows the event loop's own socketpair uses it.
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(http.client.HTTPConnection, "connect", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    assert narrate_rul(client, prediction, body).status_code == 200
    assert narrate_run(client, run, rows, [125]).status_code == 200
