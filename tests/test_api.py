"""The HTTP API (final mission, P5): thin endpoints over the service, with a fake Ollama."""

import csv
import io
import json
from datetime import date
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
from coalition_travel.api.app import create_app
from coalition_travel.api.wiring import build_service
from coalition_travel.config import TUNED_MODEL, load_settings
from coalition_travel.infrastructure.llm import ollama as adapter
from coalition_travel.infrastructure.llm.ollama import OllamaStructuredRequestExtractor
from fastapi.testclient import TestClient
from rag_support import make_rag

REF = date(2026, 12, 4)
COVERED = {
    "origin": "Lyon", "destination": "Alger", "travellers": 3, "budget_per_person": "320",
    "currency": "EUR", "trip_type": "round_trip", "departure_after": "2027-02-15",
    "departure_before": "2027-02-15", "return_after": "2027-02-25", "return_before": "2027-02-25",
    "direct_flight": "any", "profiles": [],
}  # fmt: skip
TEXT = (
    "Nous sommes 3 amis, de Lyon à Alger, départ le 15 février 2027, retour le 25 février 2027, "
    "budget 320 € par personne, aller-retour."
)
VERIFIED = {
    "model": TUNED_MODEL, "status": "ok", "ready": True, "reachable": True, "installed": True,
    "identity": "verified", "claims_tuned_model": True, "remedy": "", "message": "vérifié",
    "installed_models": [TUNED_MODEL + ":latest", "qwen2.5:7b"], "server_version": "0.40.16",
}  # fmt: skip


class Response(io.BytesIO):
    status = 200


def serve(monkeypatch, content=COVERED, *, model=TUNED_MODEL, error=None):
    def urlopen(request, timeout):
        if error is not None:
            raise error
        body = {"model": model, "message": {"role": "assistant", "content": json.dumps(content)}}
        return Response(json.dumps(body).encode())

    monkeypatch.setattr(adapter, "urlopen", urlopen)


@pytest.fixture
def client(tmp_path, monkeypatch):
    serve(monkeypatch)
    settings = load_settings({"COALITION_DB_PATH": str(tmp_path / "history.sqlite3")})
    service = build_service(
        settings,
        check_model=lambda: SimpleNamespace(to_dict=lambda: dict(VERIFIED)),
        extractor_factory=lambda: OllamaStructuredRequestExtractor(
            settings.ollama_model, timeout_seconds=5
        ),
        today=lambda: REF,
    )
    rag, _ = make_rag(tmp_path)
    return TestClient(create_app(service, rag=rag))


# --- system ----------------------------------------------------------------------------------


def test_health_reports_each_component_with_a_measured_status(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["api"]["version"] and body["api"]["uptime_seconds"] >= 0
    names = {c["name"]: c for c in body["components"]}
    assert {
        "Ollama",
        "Modèle d'extraction",
        "Base d'historique (SQLite)",
        "RAG (documents)",
    } <= set(names)
    assert (
        names["Ollama"]["status"] == "ok" and names["Catalogue de démonstration"]["status"] == "ok"
    )
    assert body["model"]["claims_tuned_model"] is True


def test_health_is_an_error_status_when_ollama_is_unreachable(tmp_path, monkeypatch):
    serve(monkeypatch)
    down = {**VERIFIED, "ready": False, "reachable": False, "claims_tuned_model": False,
            "message": "Ollama est injoignable", "installed_models": []}  # fmt: skip
    service = build_service(
        load_settings({"COALITION_DB_PATH": str(tmp_path / "h.sqlite3")}),
        check_model=lambda: SimpleNamespace(to_dict=lambda: dict(down)),
    )
    body = TestClient(create_app(service, build_rag_service=False)).get("/health").json()
    assert body["status"] == "error"
    states = {c["name"]: c["status"] for c in body["components"]}
    assert states["Ollama"] == "error" and states["RAG (documents)"] == "indisponible"


def test_the_dashboard_counts_what_really_ran(client):
    before = client.get("/dashboard").json()
    assert before["counters"]["runs"] == 0 and before["last_run"] is None
    assert (
        before["configuration"]["model"] == TUNED_MODEL
        and before["configuration"]["is_tuned_model"]
    )
    client.post("/llm/test", json={"text": TEXT, "reference_date": "2026-12-04"})
    after = client.get("/dashboard").json()
    assert after["counters"]["model_tests"] == 1 and after["counters"]["runs"] == 1
    assert (
        after["last_run"]["kind"] == "llm_test" and after["last_run"]["model_served"] == TUNED_MODEL
    )


def test_models_verify_catalog_and_examples(client):
    models = client.get("/models").json()
    assert models["configured"] == TUNED_MODEL and models["no_silent_fallback"] is True
    assert models["tuned"] == TUNED_MODEL and models["base"] == "qwen2.5:7b"
    assert TUNED_MODEL + ":latest" in models["installed"]
    assert client.get("/models/verify").json()["identity"] == "verified"
    catalog = client.get("/catalog").json()
    assert {c["label"] for c in catalog["catalogs"]} == {"v1", "v2"}
    v2 = next(c for c in catalog["catalogs"] if c["label"] == "v2")
    assert len(v2["offers"]) == 5 and v2["pool_requests"] >= 5
    assert "floor" not in json.dumps(catalog).lower()
    assert {p["name"] for p in catalog["places"]} == {"Alger", "Lyon", "Marseille"}
    examples = client.get("/examples").json()
    assert len(examples) >= 5 and all(e["text"] and e["expectation"] for e in examples)


# --- model test ---------------------------------------------------------------------------------


def test_llm_test_returns_the_six_sections(client):
    body = client.post("/llm/test", json={"text": TEXT, "reference_date": "2026-12-04"}).json()
    assert body["status"] == "ok"
    assert {"request", "model", "call", "raw", "fields", "analysis", "validation", "run_id"} <= set(
        body
    )
    assert body["call"]["requested_model"] == body["call"]["served_model"] == TUNED_MODEL
    assert body["validation"]["decision"] == "accepted" and len(body["fields"]) == 15


def test_llm_test_rejects_a_bad_body_with_422(client):
    assert client.post("/llm/test", json={"text": ""}).status_code == 422
    assert client.post("/llm/test", json={"text": "x" * 12_001}).status_code == 422
    assert (
        client.post("/llm/test", json={"text": "ok", "reference_date": "pas une date"}).status_code
        == 422
    )
    assert client.post("/llm/test", json={}).status_code == 422


def test_a_missing_model_is_a_200_test_result_that_names_the_error(client, monkeypatch):
    body_404 = io.BytesIO(json.dumps({"error": "model 'x' not found"}).encode())
    serve(monkeypatch, error=HTTPError("http://x", 404, "nf", {}, body_404))
    body = client.post("/llm/test", json={"text": TEXT}).json()
    assert body["status"] == "error" and body["error"]["title"] == "Modèle introuvable dans Ollama"
    assert body["call"]["http_status"] == 404 and body["error"]["remedy"]


# --- dialogue and simulation ---------------------------------------------------------------------


def test_a_session_from_the_first_sentence_to_the_simulation(client):
    started = client.post("/sessions", json={"text": TEXT, "reference_date": "2026-12-04"}).json()
    assert started["status"] == "ready" and started["request"]["travellers"] == 3
    session_id = started["session_id"]
    assert client.get(f"/sessions/{session_id}").json()["status"] == "ready"
    refused = client.post(f"/sessions/{session_id}/simulate", json={"confirm": False})
    assert refused.status_code == 422 and "validée explicitement" in refused.json()["detail"]
    simulated = client.post(f"/sessions/{session_id}/simulate", json={"confirm": True})
    assert simulated.status_code == 200, simulated.text
    result = simulated.json()
    assert result["status"] == "ok" and len(result["steps"]) == 11
    assert result["allocation"]["all_checks_hold"] is True and result["coalitions"]["blocks"]
    run = client.get(f"/runs/{result['run_id']}").json()
    assert run["kind"] == "simulation" and run["status"] == "ok" and run["artifacts"]["proposal"]
    assert client.get(f"/runs/{result['run_id']}/events").json()[0]["step"] == "extraction"
    assert (
        client.get(f"/runs/{result['run_id']}/artifacts/agents").json()["broker"]["used"] is False
    )
    assert client.get(f"/runs/{result['run_id']}/artifacts/nothing").status_code == 404


def test_the_dialogue_asks_then_accepts_answers_over_http(client, monkeypatch):
    serve(monkeypatch, {**COVERED, "trip_type": None, "return_after": None, "return_before": None})
    started = client.post("/sessions", json={"text": TEXT}).json()
    assert started["status"] == "question" and started["question"]["fields"]
    again = client.post(
        f"/sessions/{started['session_id']}/answer", json={"text": "aller-retour"}
    ).json()
    assert again["status"] == "question"
    final = client.post(
        f"/sessions/{started['session_id']}/answer",
        json={"text": "départ le 15 février 2027, retour le 25 février 2027"},
    ).json()
    assert final["status"] == "ready" and final["request"]["trip_type"] == "round_trip"
    conflict = client.post(f"/sessions/{started['session_id']}/answer", json={"text": "encore"})
    assert conflict.status_code == 409


def test_unknown_sessions_and_early_simulations_have_explicit_errors(client, monkeypatch):
    missing = client.get("/sessions/inconnue")
    assert missing.status_code == 404 and missing.json()["remedy"]
    serve(monkeypatch, {**COVERED, "trip_type": None})
    started = client.post("/sessions", json={"text": TEXT}).json()
    early = client.post(f"/sessions/{started['session_id']}/simulate", json={"confirm": True})
    assert early.status_code == 409
    assert client.post(f"/sessions/{started['session_id']}/simulate", json={}).status_code == 422


def test_a_model_failure_during_a_session_is_a_502_naming_the_remedy(client, monkeypatch):
    body_404 = io.BytesIO(json.dumps({"error": "model 'x' not found"}).encode())
    serve(monkeypatch, error=HTTPError("http://x", 404, "nf", {}, body_404))
    response = client.post("/sessions", json={"text": TEXT})
    assert response.status_code == 502
    assert response.json()["code"] == "ModelNotFoundError" and response.json()["remedy"]
    assert "ollama create" in response.json()["detail"]
    (run,) = client.get("/runs").json()
    assert run["status"] == "error"


def test_another_model_answering_is_a_502_never_a_silent_success(client, monkeypatch):
    serve(monkeypatch, model="qwen2.5:7b")
    response = client.post("/sessions", json={"text": TEXT})
    assert response.status_code == 502 and response.json()["code"] == "ModelMismatchError"


# --- history and exports -------------------------------------------------------------------------


def test_the_history_is_listed_filtered_exported_and_deleted(client):
    first = client.post("/llm/test", json={"text": TEXT}).json()["run_id"]
    client.post("/sessions", json={"text": TEXT})
    assert len(client.get("/runs").json()) == 2
    assert [r["run_id"] for r in client.get("/runs", params={"kind": "llm_test"}).json()] == [first]
    assert client.get("/runs", params={"limit": 0}).status_code == 422
    exported = client.get("/exports/runs.json")
    assert exported.headers["content-disposition"].endswith('.json"')
    assert len(json.loads(exported.text)["runs"]) == 2
    runs_csv = client.get("/exports/runs.csv")
    assert runs_csv.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(runs_csv.text)))
    assert len(rows) == 2 and {r["kind"] for r in rows} == {"llm_test", "simulation"}
    assert list(csv.DictReader(io.StringIO(client.get("/exports/events.csv").text)))
    assert client.get("/exports/other.csv").status_code == 404
    assert client.delete(f"/runs/{first}").json() == {"deleted": first}
    assert client.get(f"/runs/{first}").status_code == 404
    assert client.delete(f"/runs/{first}").status_code == 404


# --- documents (RAG) --------------------------------------------------------------------------------


def test_the_document_routes_add_search_answer_and_delete(client):
    assert client.get("/rag/status").json()["status"] == "ok"
    added = client.post(
        "/rag/documents",
        json={
            "document_id": "regle",
            "text": "Quatre voyageurs ou plus : examen d'une offre de groupe.",
        },
    )
    assert added.status_code == 200 and added.json()["chunks"] == 1
    assert [d["document_id"] for d in client.get("/rag/documents").json()] == ["regle"]
    assert client.get("/rag/documents/regle/chunks").json()[0]["chunk_id"] == "regle:0"
    hits = client.get("/rag/search", params={"q": "quatre voyageurs groupe", "top_k": 3}).json()
    assert hits[0]["document_id"] == "regle" and hits[0]["score"] > 0
    answer = client.post("/rag/answer", json={"question": "quatre voyageurs groupe ?"}).json()
    assert answer["grounded"] is True and answer["sources"][0]["document_id"] == "regle"
    assert answer["model"]["requested"] == "reponse:1b"
    assert client.delete("/rag/documents/regle").json() == {"deleted": "regle"}
    assert client.delete("/rag/documents/regle").status_code == 404
    assert client.get("/rag/documents/regle/chunks").status_code == 404


def test_uploads_are_limited_to_small_utf8_text_or_markdown(client):
    ok = client.post("/rag/upload", files={"file": ("note.md", b"# Titre\nTexte du document")})
    assert ok.status_code == 200 and ok.json()["document_id"] == "note.md"
    assert client.post("/rag/upload", files={"file": ("x.pdf", b"%PDF")}).status_code == 415
    assert (
        client.post("/rag/upload", files={"file": ("x.txt", b"\xff\xfe\x00bad")}).status_code == 415
    )
    assert (
        client.post("/rag/upload", files={"file": ("big.txt", b"a" * 200_001)}).status_code == 413
    )
    assert client.post("/rag/upload", files={"file": ("vide.txt", b"   ")}).status_code == 422


def test_the_corpus_of_the_project_can_be_loaded_over_http(client):
    loaded = client.post("/rag/corpus").json()
    assert loaded["documents"] >= 5
    assert len(client.get("/rag/documents").json()) == loaded["documents"]


def test_without_a_rag_service_the_routes_answer_503_with_a_remedy(tmp_path, monkeypatch):
    serve(monkeypatch)
    service = build_service(load_settings({"COALITION_DB_PATH": str(tmp_path / "h.sqlite3")}),
                            check_model=lambda: SimpleNamespace(to_dict=lambda: dict(VERIFIED)))  # fmt: skip
    bare = TestClient(create_app(service, build_rag_service=False))
    response = bare.get("/rag/documents")
    assert response.status_code == 503 and response.json()["remedy"]


def test_the_openapi_description_lists_every_route(client):
    paths = client.get("/openapi.json").json()["paths"]
    for expected in ("/health", "/models", "/models/verify", "/llm/test", "/sessions",
                     "/sessions/{session_id}/answer", "/sessions/{session_id}/simulate", "/runs",
                     "/rag/search", "/rag/answer", "/catalog", "/dashboard"):  # fmt: skip
        assert expected in paths, expected
