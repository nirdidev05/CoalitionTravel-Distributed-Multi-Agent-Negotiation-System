"""The ten end-to-end scenarios of the final mission, through the HTTP API (SIMULATED model).

Each scenario goes from a sentence to the stored history. The model is a **fake Ollama answer**: these
tests prove the wiring, the clarification, the planning and the error handling; they do not measure
the model. ``test_e2e_real_ollama.py`` replays the model-dependent scenarios with the real tuned
model (skipped unless ``COALITION_REAL_OLLAMA=1``).
"""

import io
import json
from urllib.error import HTTPError, URLError

from e2e_support import LYON_ALGER, TEXT, FakeOllama, make_client


def simulate(client, session_id):
    response = client.post(f"/sessions/{session_id}/simulate", json={"confirm": True})
    assert response.status_code == 200, response.text
    return response.json()


def test_1_a_clear_complete_request_goes_straight_to_a_coalition(tmp_path, monkeypatch):
    fake = FakeOllama(monkeypatch, LYON_ALGER)
    client = make_client(tmp_path)
    started = client.post("/sessions", json={"text": TEXT}).json()
    assert started["status"] == "ready" and started["rounds"] == 0 and started["question"] is None
    result = simulate(client, started["session_id"])
    assert (
        result["status"] == "ok" and result["summary"]["request_outcome"] == "served_in_coalition"
    )
    assert len(fake.requests) == 1 and fake.requests[0]["model"] == "qwen2.5-7b-coalition-s0"
    assert {s["id"]: s["status"] for s in result["steps"]}["clarification"] == "skipped"


def answer_for(fields):
    """What a person would reply to the question about these fields."""
    if "budget_per_person" in fields:
        return "320 € par personne"
    if "trip_type" in fields:
        return "aller-retour"
    return "départ le 15 février 2027, retour le 25 février 2027"


def test_2_missing_information_is_asked_for_then_the_request_completes(tmp_path, monkeypatch):
    incomplete = {
        **LYON_ALGER, "budget_per_person": None, "trip_type": None, "departure_after": None,
        "departure_before": None, "return_after": None, "return_before": None,
    }  # fmt: skip
    FakeOllama(monkeypatch, incomplete)
    client = make_client(tmp_path)
    text = "Nous sommes 3. Nous voulons aller de Lyon à Alger."
    view = client.post("/sessions", json={"text": text}).json()
    assert view["status"] == "question" and view["question"]["kind"] == "missing_fields"
    asked = []
    while view["status"] == "question":
        asked.append(view["question"]["fields"])
        reply = answer_for(view["question"]["fields"])
        view = client.post(f"/sessions/{view['session_id']}/answer", json={"text": reply}).json()
    assert view["status"] == "ready", view
    assert view["request"]["budget_per_person"] == "320"
    assert view["request"]["trip_type"] == "round_trip"
    assert len(asked) == view["rounds"] <= 3 and "budget_per_person" in asked[0]
    run = client.get(f"/runs/{view['run_id']}").json()
    assert [e["step"] for e in run["events"]].count("question") == len(asked)
    assert simulate(client, view["session_id"])["status"] == "ok"


def test_3_an_ambiguous_head_count_is_asked_not_guessed(tmp_path, monkeypatch):
    FakeOllama(monkeypatch, LYON_ALGER)
    client = make_client(tmp_path)
    text = TEXT.replace("Nous sommes 3 amis", "Nous sommes 3 amis, mon frère pourrait venir")
    view = client.post("/sessions", json={"text": text}).json()
    assert view["status"] == "question" and view["question"]["kind"] == "confirm_travellers"
    assert "proposition : 3" in view["question"]["text"]
    final = client.post(f"/sessions/{view['session_id']}/answer", json={"text": "4"}).json()
    assert final["status"] == "ready" and final["request"]["travellers"] == 4


def test_4_the_person_corrects_the_proposed_head_count(tmp_path, monkeypatch):
    FakeOllama(monkeypatch, LYON_ALGER)  # the model proposes 3; the text says nothing about it
    client = make_client(tmp_path)
    text = "De Lyon à Alger, départ le 15 février 2027, retour le 25 février 2027, 320 € chacun."
    view = client.post("/sessions", json={"text": text}).json()
    assert view["status"] == "question" and view["question"]["kind"] == "confirm_travellers"
    corrected = client.post(
        f"/sessions/{view['session_id']}/answer", json={"text": "non, 4"}
    ).json()
    assert corrected["status"] == "ready" and corrected["request"]["travellers"] == 4
    result = simulate(client, corrected["session_id"])
    assert result["request"]["travellers"] == 4
    assert next(u for u in result["units"] if u["kind"] == "focus")["seats"] == 4


def test_5_an_uncertain_head_count_range_is_never_picked(tmp_path, monkeypatch):
    FakeOllama(monkeypatch, LYON_ALGER)
    client = make_client(tmp_path)
    text = TEXT.replace("Nous sommes 3 amis", "Nous serons 3 ou 4")
    view = client.post("/sessions", json={"text": text}).json()
    assert view["status"] == "question" and view["question"]["kind"] == "confirm_travellers"
    confirmed = client.post(f"/sessions/{view['session_id']}/answer", json={"text": "o"}).json()
    assert confirmed["status"] == "ready" and confirmed["request"]["travellers"] == 3
    run = client.get(f"/runs/{confirmed['run_id']}").json()
    assert [e["step"] for e in run["events"]].count("question") == 1


def test_6_ollama_unavailable_is_explicit_everywhere_and_the_run_is_kept(tmp_path, monkeypatch):
    FakeOllama(monkeypatch, URLError(ConnectionRefusedError(61, "Connection refused")))
    down = {"model": "qwen2.5-7b-coalition-s0", "status": "error", "ready": False, "reachable": False,
            "installed": False, "identity": "unverifiable", "claims_tuned_model": False,
            "message": "Ollama est injoignable à l'adresse http://localhost:11434.",
            "remedy": "Démarrez Ollama (application Ollama ou « ollama serve »).",
            "installed_models": [], "server_version": None}  # fmt: skip
    client = make_client(tmp_path, check=down)
    health = client.get("/health").json()
    assert health["status"] == "error" and health["model"]["claims_tuned_model"] is False
    test = client.post("/llm/test", json={"text": TEXT}).json()
    assert test["status"] == "error" and test["call"]["status"] == "unreachable"
    assert "Démarrez Ollama" in test["error"]["remedy"]
    response = client.post("/sessions", json={"text": TEXT})
    assert response.status_code == 502 and response.json()["code"] == "LLMProviderError"
    runs = client.get("/runs").json()
    assert {r["status"] for r in runs} == {"error"} and len(runs) == 2


def test_7_the_tuned_model_absent_is_an_error_never_a_silent_fallback(tmp_path, monkeypatch):
    def missing():  # one error per call, each with its own body, as a server sends them
        message = {"error": "model 'qwen2.5-7b-coalition-s0' not found"}
        return HTTPError("http://x", 404, "nf", {}, io.BytesIO(json.dumps(message).encode()))

    fake = FakeOllama(monkeypatch, missing(), missing())
    absent = {"model": "qwen2.5-7b-coalition-s0", "status": "error", "ready": True, "reachable": True,
              "installed": False, "identity": "unverifiable", "claims_tuned_model": False,
              "message": "Le modèle « qwen2.5-7b-coalition-s0 » n'est pas installé dans Ollama.",
              "remedy": "enregistrer le modèle affiné avec « ollama create qwen2.5-7b-coalition-s0 »",
              "installed_models": ["qwen2.5:7b"], "server_version": "0.40.16"}  # fmt: skip
    client = make_client(tmp_path, check=absent)
    response = client.post("/sessions", json={"text": TEXT})
    assert response.status_code == 502 and response.json()["code"] == "ModelNotFoundError"
    assert "ollama create qwen2.5-7b-coalition-s0" in response.json()["detail"]
    test = client.post("/llm/test", json={"text": TEXT}).json()
    assert test["error"]["title"] == "Modèle introuvable dans Ollama" and test["fields"] == []
    assert [r["model"] for r in fake.requests] == ["qwen2.5-7b-coalition-s0"] * 2  # never the base
    assert client.get("/models").json()["claims_tuned_model"] is False


def test_8_several_requests_form_a_coalition_and_the_savings_are_shared(tmp_path, monkeypatch):
    FakeOllama(monkeypatch, LYON_ALGER)
    client = make_client(tmp_path)
    started = client.post("/sessions", json={"text": TEXT}).json()
    result = simulate(client, started["session_id"])
    mine = next(b for b in result["coalitions"]["blocks"] if "user" in b["unit_ids"])
    assert len(mine["unit_ids"]) >= 3 and mine["saving_cents"] > 0
    block = next(b for b in result["allocation"]["blocks"] if "user" in b["unit_ids"])
    assert sum(m["saving_cents"] for m in block["members"]) == mine["saving_cents"]
    assert sum(m["payment_cents"] for m in block["members"]) == mine["cost_cents"]
    assert result["allocation"]["all_checks_hold"] is True
    assert result["proposal"]["allocation"]["saving_cents"] > 0


def test_9_no_advantageous_coalition_leaves_the_request_alone_or_unplaced(tmp_path, monkeypatch):
    # outside the catalogue dates: nothing to negotiate for this request
    january = {**LYON_ALGER, "departure_after": "2027-01-20", "departure_before": "2027-01-20",
               "return_after": "2027-01-27", "return_before": "2027-01-27"}  # fmt: skip
    FakeOllama(monkeypatch, january)
    client = make_client(tmp_path)
    started = client.post(
        "/sessions", json={"text": TEXT.replace("15 février", "20 janvier")}
    ).json()
    result = simulate(client, started["session_id"])
    assert result["summary"]["request_outcome"] == "no_admissible_offer"
    assert all("user" not in b["unit_ids"] for b in result["coalitions"]["blocks"])
    steps = {s["id"]: s for s in result["steps"]}
    assert steps["proposal"]["status"] == "warning" and result["status"] == "ok"
    # on a covered route, a lone request with no price break stays alone
    marseille = {**LYON_ALGER, "origin": "Marseille", "travellers": 1}
    FakeOllama(monkeypatch, marseille)
    text = "Je voyage seul de Marseille à Alger, départ le 15 février 2027, retour le 25 février 2027, 320 € chacun."
    started = client.post("/sessions", json={"text": text}).json()
    alone = simulate(client, started["session_id"])
    assert alone["summary"]["request_outcome"] == "alone_no_beneficial_coalition"
    assert all(
        "user" not in b["unit_ids"] or len(b["unit_ids"]) == 1
        for b in alone["coalitions"]["blocks"]
    )
    assert alone["allocation"]["all_checks_hold"] is True


def test_10_an_error_during_a_negotiation_is_a_recorded_failure_with_no_partial_result(
    tmp_path, monkeypatch
):
    FakeOllama(monkeypatch, LYON_ALGER)

    def broken_market(path, reference_date):
        from coalition_travel.infrastructure.negotiation.market import open_simulated_market

        market = open_simulated_market(path, reference_date)
        real_open = market.open_session

        class Failing:
            def __init__(self, session):
                self._session = session

            def __getattr__(self, name):
                return getattr(self._session, name)

            def negotiate(self, request):
                raise RuntimeError("le vendeur ne répond plus")

        market.open_session = lambda: Failing(real_open())
        return market

    client = make_client(tmp_path, market_factory=broken_market)
    started = client.post("/sessions", json={"text": TEXT}).json()
    assert started["status"] == "ready"
    response = client.post(f"/sessions/{started['session_id']}/simulate", json={"confirm": True})
    assert response.status_code == 500
    assert response.json()["code"] == "RuntimeError" and "historique" in response.json()["remedy"]
    run = client.get(f"/runs/{started['run_id']}").json()
    assert run["status"] == "error" and "le vendeur ne répond plus" in run["error"]
    assert any(e["step"] == "simulation" and e["status"] == "error" for e in run["events"])
    assert "proposal" not in run["artifacts"] and "allocation" not in run["artifacts"]
    assert client.get(f"/sessions/{started['session_id']}").status_code == 200  # nothing lost
