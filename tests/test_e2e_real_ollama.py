"""The end-to-end scenarios with the REAL tuned model (final mission). Opt in: COALITION_REAL_OLLAMA=1.

Nothing is simulated here: the API talks to the real Ollama server and the real fine-tuned model, so the
assertions are about the invariants of the system, not about a particular extraction of the model:

* the model that answered is the one asked for (``served == requested``), verified by the adapter;
* what the model got wrong or left open ends in a question, never in a silent guess;
* the simulation of a validated request is deterministic business code and its sums always hold.

Scenarios 6 and 7 use the real server too: a port where nothing listens (a real connection failure) and
a model name Ollama does not have (a real HTTP 404). A failing test here is information about the model
or the machine, not something to adjust away.
"""

import os

import pytest
from coalition_travel.api.app import create_app
from coalition_travel.api.wiring import build_service
from coalition_travel.config import load_settings
from e2e_support import TEXT
from fastapi.testclient import TestClient

pytestmark = pytest.mark.real_ollama


@pytest.fixture
def real_client(tmp_path, real_ollama):
    def make(**environment):
        settings = load_settings(
            {**os.environ, "COALITION_DB_PATH": str(tmp_path / "real.sqlite3"), **environment}
        )
        service = build_service(settings)
        return TestClient(
            create_app(service, build_rag_service=False), raise_server_exceptions=False
        )

    return make


def answer_for(fields):
    if "budget_per_person" in fields:
        return "320 € par personne"
    if "trip_type" in fields:
        return "aller-retour"
    if "travellers" in fields:
        return "3"
    if "origin" in fields:
        return "Lyon"
    return "départ le 15 février 2027, retour le 25 février 2027"


def finish(client, view, *, limit=4):
    """Answer the questions like a person would, until the request is ready (or the system stops)."""
    for _ in range(limit):
        if view["status"] == "ready":
            return view
        assert view["status"] == "question", view
        question = view["question"]
        reply = "o" if question["kind"] == "confirm_travellers" else answer_for(question["fields"])
        view = client.post(f"/sessions/{view['session_id']}/answer", json={"text": reply}).json()
    return view


def served_by_the_requested_model(client, view):
    run = client.get(f"/runs/{view['run_id']}").json()
    calls = [c for e in run["events"] for c in e["payload"].get("llm_calls", [])]
    assert calls, "no model call was recorded"
    assert all(c["status"] == "ok" and c["model_verified"] for c in calls)
    assert {c["served_model"] for c in calls} == {run["model_requested"]}
    return calls


def test_1_a_clear_request_reaches_a_coalition(real_client):
    client = real_client()
    view = client.post("/sessions", json={"text": TEXT}).json()
    served_by_the_requested_model(client, view)
    view = finish(client, view)
    assert view["status"] == "ready", view
    result = client.post(f"/sessions/{view['session_id']}/simulate", json={"confirm": True}).json()
    assert result["status"] == "ok" and result["allocation"]["all_checks_hold"] is True
    assert result["summary"]["request_outcome"] in (
        "served_in_coalition",
        "alone_no_beneficial_coalition",
    )
    if result["summary"]["request_outcome"] == "served_in_coalition":
        assert result["proposal"]["allocation"]["saving_cents"] > 0


def test_2_missing_information_leads_to_questions_never_to_inventions(real_client):
    client = real_client()
    view = client.post(
        "/sessions", json={"text": "Nous sommes trois amis et nous voulons aller de Lyon à Alger."}
    ).json()
    served_by_the_requested_model(client, view)
    assert view["status"] == "question", "dates and budget are missing: the system must ask"
    asked = []
    for _ in range(4):
        if view["status"] != "question":
            break
        asked.append(view["question"]["fields"])
        reply = (
            "o"
            if view["question"]["kind"] == "confirm_travellers"
            else answer_for(view["question"]["fields"])
        )
        view = client.post(f"/sessions/{view['session_id']}/answer", json={"text": reply}).json()
    assert view["status"] in ("ready", "needs_clarification")
    assert any("budget_per_person" in fields for fields in asked)


def test_3_and_5_a_hedged_or_uncertain_head_count_is_asked_back(real_client):
    client = real_client()
    for text in (
        TEXT + " Mon frère pourrait venir.",
        TEXT.replace("Nous sommes 3 amis", "Nous serons 3 ou 4 amis"),
    ):
        view = client.post("/sessions", json={"text": text}).json()
        served_by_the_requested_model(client, view)
        assert view["status"] == "question", text
        assert view["question"]["kind"] in ("confirm_travellers", "missing_fields")


def test_4_the_person_corrects_the_head_count(real_client):
    client = real_client()
    text = "De Lyon à Alger, départ le 15 février 2027, retour le 25 février 2027, 320 € chacun."
    view = client.post("/sessions", json={"text": text}).json()
    served_by_the_requested_model(client, view)
    # The tuned model leaves an unstated head count empty (it was trained not to invent one), so the
    # question is about `travellers`; a model that proposed a number would get the confirmation question.
    # Either way the person answers "non, 4" and the head count becomes 4.
    assert view["status"] == "question", view
    question = view["question"]
    assert question["kind"] == "confirm_travellers" or "travellers" in question["fields"]
    reply = client.post(f"/sessions/{view['session_id']}/answer", json={"text": "non, 4"}).json()
    final = finish(client, reply)  # anything else still open is answered like a person would
    assert final["status"] == "ready", final
    assert final["request"]["travellers"] == 4


def test_6_an_unreachable_ollama_is_a_real_connection_failure(real_client):
    client = real_client(OLLAMA_BASE_URL="http://127.0.0.1:9")
    response = client.post("/sessions", json={"text": TEXT})
    assert response.status_code == 502 and response.json()["code"] == "LLMProviderError"
    health = client.get("/health").json()
    assert health["status"] == "error" and health["model"]["reachable"] is False


def test_7_a_model_the_server_does_not_have_is_a_real_404_with_no_fallback(real_client):
    client = real_client(OLLAMA_MODEL="qwen2.5-7b-coalition-absent")
    response = client.post("/sessions", json={"text": TEXT})
    assert response.status_code == 502 and response.json()["code"] == "ModelNotFoundError"
    assert "ollama" in response.json()["remedy"].lower() or "ollama" in response.json()["detail"]
    (run,) = client.get("/runs").json()
    assert run["status"] == "error" and run["model_served"] is None
    test = client.post("/llm/test", json={"text": TEXT}).json()
    assert test["status"] == "error" and test["call"]["status"] == "model_not_found"


def test_9_a_request_outside_the_catalogue_is_planned_and_says_so(real_client):
    client = real_client()
    text = TEXT.replace("15 février", "20 janvier").replace("25 février", "27 janvier")
    view = finish(client, client.post("/sessions", json={"text": text}).json())
    assert view["status"] == "ready", view
    result = client.post(f"/sessions/{view['session_id']}/simulate", json={"confirm": True}).json()
    assert result["summary"]["request_outcome"] == "no_admissible_offer"
    assert all("user" not in b["unit_ids"] for b in result["coalitions"]["blocks"])
