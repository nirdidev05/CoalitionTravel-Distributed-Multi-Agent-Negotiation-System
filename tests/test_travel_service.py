"""The use cases behind the API (final mission, P4-P5), with a fake Ollama and a temporary history."""

import io
import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from typing import Literal, Optional, Union
from urllib.error import HTTPError

import pytest
from coalition_travel.api.wiring import build_service
from coalition_travel.application import travel_service as ts
from coalition_travel.application.request_contracts import TravelRequestDraft
from coalition_travel.application.travel_service import ServiceError
from coalition_travel.config import TUNED_MODEL, load_settings
from coalition_travel.infrastructure.llm import ollama as adapter
from coalition_travel.infrastructure.llm.ollama import OllamaStructuredRequestExtractor

REF = date(2026, 12, 4)
TRIP_TYPE_LABEL = "Literal['one_way', 'round_trip'] (optionnel)"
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
    "model": TUNED_MODEL, "status": "ok", "ready": True, "installed": True, "identity": "verified",
    "claims_tuned_model": True, "remedy": "", "message": "Modèle affiné vérifié",
}  # fmt: skip


class Response(io.BytesIO):
    status = 200


def fake_ollama(monkeypatch, content=None, *, model=TUNED_MODEL, error=None):
    sent = []

    def urlopen(request, timeout):
        sent.append(json.loads(request.data))
        if error is not None:
            raise error
        body = {"model": model, "message": {"role": "assistant", "content": json.dumps(content)}}
        return Response(json.dumps(body).encode())

    monkeypatch.setattr(adapter, "urlopen", urlopen)
    return sent


class Scripted:
    provider_name, model = "scripted", TUNED_MODEL

    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), 0

    async def extract(self, text, reference_date):
        self.calls += 1
        return TravelRequestDraft.model_validate(self.outputs.pop(0))


def make_service(tmp_path, **overrides):
    settings = load_settings({"COALITION_DB_PATH": str(tmp_path / "history.sqlite3")})
    overrides.setdefault("check_model", lambda: SimpleNamespace(to_dict=lambda: dict(VERIFIED)))
    overrides.setdefault("today", lambda: REF)
    return build_service(settings, **overrides)


def real_adapter_service(tmp_path):
    settings = load_settings({"COALITION_DB_PATH": str(tmp_path / "history.sqlite3")})
    factory = lambda: OllamaStructuredRequestExtractor(settings.ollama_model, timeout_seconds=5)
    return make_service(tmp_path, extractor_factory=factory)


# --- 1. the model test -------------------------------------------------------------------------


def test_a_complete_extraction_is_explained_in_every_section(tmp_path, monkeypatch):
    sent = fake_ollama(monkeypatch, COVERED)
    service = real_adapter_service(tmp_path)
    result = service.test_model(TEXT, REF)
    assert result["status"] == "ok" and result["error"] is None
    assert result["request"]["chars"] == len(TEXT) and result["request"]["text"] == TEXT
    assert sent[0]["model"] == TUNED_MODEL
    call = result["call"]
    assert call["requested_model"] == call["served_model"] == TUNED_MODEL
    assert call["model_verified"] is True and call["http_status"] == 200
    assert "raw_content" not in call and result["model"]["claims_tuned_model"] is True
    assert result["raw"]["json_valid"] is True and result["raw"]["parsed"]["destination"] == "Alger"
    assert result["raw"]["response"]["model"] == TUNED_MODEL
    table = {row["field"]: row for row in result["fields"]}
    assert set(table) == set(TravelRequestDraft.model_fields) and len(table) == 15
    assert table["destination"]["status"] == "renseigné" and table["origin"]["value"] == "Lyon"
    assert table["trip_type"]["type"] == TRIP_TYPE_LABEL
    assert result["analysis"] == {
        k: [] for k in ("missing", "invalid", "contradictory", "ambiguous", "to_confirm")
    }
    validation = result["validation"]
    assert validation["pydantic"]["valid"] is True and validation["decision"] == "accepted"
    assert validation["deterministic"]["status"] == "ready"
    assert (
        validation["raw_draft"]["travellers"] == 3 == validation["normalized_draft"]["travellers"]
    )


@pytest.mark.parametrize(
    ("annotation", "label"),
    [
        # both ways of writing an optional type, which Python 3.11-3.13 print differently from 3.14
        (Optional[Literal["one_way", "round_trip"]], TRIP_TYPE_LABEL),  # noqa: UP045
        (Literal["one_way", "round_trip"] | None, TRIP_TYPE_LABEL),
        (Decimal | None, "décimal (optionnel)"),
        (date | None, "date (optionnel)"),
        (Union[int, str, None], "int | str (optionnel)"),  # noqa: UP007
        (Literal["EUR"], "Literal['EUR']"),
        (list[str], "list[str]"),
        (int, "int"),
    ],
)
def test_a_field_type_has_the_same_label_on_every_python_version(annotation, label):
    # str(Optional[Literal[...]]) is not the same text on Python 3.11-3.13 and on 3.14: the label
    # is built from the structure of the type, so the page shows the same thing everywhere
    assert ts._type_label(annotation) == label


def test_the_run_of_a_model_test_is_in_the_history_with_its_artifacts(tmp_path, monkeypatch):
    fake_ollama(monkeypatch, COVERED)
    service = real_adapter_service(tmp_path)
    result = service.test_model(TEXT, REF)
    run = service.get_run(result["run_id"])
    assert (run["kind"], run["status"], run["request_text"]) == ("llm_test", "ok", TEXT)
    assert run["model_requested"] == run["model_served"] == TUNED_MODEL
    assert run["summary"] == {"decision": "accepted"}
    assert {"llm_call", "raw", "fields", "analysis", "validation"} <= set(run["artifacts"])
    assert run["artifacts"]["llm_call"]["raw_content"]  # the raw answer is kept in full
    assert [e["step"] for e in run["events"]] == ["model_check"]


def test_a_missing_model_is_an_error_with_a_remedy_and_no_extraction(tmp_path, monkeypatch):
    body = io.BytesIO(json.dumps({"error": f"model '{TUNED_MODEL}' not found"}).encode())
    fake_ollama(monkeypatch, error=HTTPError("http://x", 404, "nf", {}, body))
    service = real_adapter_service(tmp_path)
    result = service.test_model(TEXT, REF)
    assert (
        result["status"] == "error" and result["error"]["title"] == "Modèle introuvable dans Ollama"
    )
    assert "ollama create" in result["error"]["detail"] and result["error"]["remedy"]
    assert result["call"]["status"] == "model_not_found" and result["call"]["http_status"] == 404
    assert result["fields"] == [] and result["validation"]["decision"] == "model_error"
    run = service.get_run(result["run_id"])
    assert run["status"] == "error" and run["model_served"] is None and run["error"]


def test_an_unreachable_server_is_reported_with_the_identity_remedy(tmp_path, monkeypatch):
    from urllib.error import URLError

    fake_ollama(monkeypatch, error=URLError(ConnectionRefusedError(61, "refused")))
    down = {**VERIFIED, "ready": False, "reachable": False, "remedy": "Démarrez Ollama."}
    service = make_service(
        tmp_path,
        check_model=lambda: SimpleNamespace(to_dict=lambda: dict(down)),
        extractor_factory=lambda: OllamaStructuredRequestExtractor(TUNED_MODEL, timeout_seconds=5),
    )
    result = service.test_model(TEXT, REF)
    assert result["error"]["title"] == "Échec de l'appel à Ollama"
    assert (
        result["error"]["remedy"] == "Démarrez Ollama."
        and result["call"]["status"] == "unreachable"
    )


def test_another_model_answering_is_refused_and_never_claimed(tmp_path, monkeypatch):
    fake_ollama(monkeypatch, COVERED, model="qwen2.5:7b")
    result = real_adapter_service(tmp_path).test_model(TEXT, REF)
    assert result["error"]["title"] == "Un autre modèle a répondu : réponse refusée"
    assert (
        result["call"]["served_model"] == "qwen2.5:7b" and result["call"]["model_verified"] is False
    )
    assert result["call"]["requested_model"] == TUNED_MODEL
    assert result["fields"] == []  # the answer of another model is never used
    assert result["raw"]["refused"] is True and result["raw"]["content"]  # shown, not used
    assert result["validation"]["decision"] == "model_error"
    assert "autre modèle" in result["analysis"]["invalid"][0]


def test_a_schema_failure_keeps_the_raw_answer_and_names_the_bad_field(tmp_path, monkeypatch):
    fake_ollama(monkeypatch, {"destination": "Alger", "travellers": "beaucoup"})
    result = real_adapter_service(tmp_path).test_model(TEXT, REF)
    assert result["status"] == "error" and result["error"]["title"].startswith("réponse du modèle")
    assert (
        result["raw"]["json_valid"] is True and result["raw"]["parsed"]["travellers"] == "beaucoup"
    )
    errors = result["validation"]["pydantic"]["errors"]
    assert errors and errors[0]["field"] == "travellers"
    assert result["analysis"]["invalid"] and result["validation"]["decision"] == "model_error"


def test_the_analysis_names_what_is_missing_contradictory_ambiguous_or_to_confirm(
    tmp_path, monkeypatch
):
    service = real_adapter_service(tmp_path)
    fake_ollama(monkeypatch, {"destination": "Alger", "travellers": 5})
    missing = service.test_model("Un voyage à Alger.", REF)
    assert missing["analysis"]["missing"] == ["budget_per_person"]
    assert any("proposé par le modèle" in item for item in missing["analysis"]["to_confirm"])
    assert missing["validation"]["decision"] == "needs_clarification"
    assert missing["validation"]["deterministic"]["status"] == "needs_clarification"

    fake_ollama(monkeypatch, {"destination": "Alger", "travellers": 5, "budget_per_person": "300"})
    contradiction = service.test_model("Nous sommes 3 pour Alger, 300 € chacun.", REF)
    assert any("indique 3" in item for item in contradiction["analysis"]["contradictory"])
    assert contradiction["validation"]["decision"] == "rejected"

    hedged = service.test_model("Nous sommes 5. Mon frère pourrait venir. Alger, 300 €.", REF)
    assert hedged["analysis"]["ambiguous"]
    assert hedged["validation"]["decision"] == "needs_clarification"

    fake_ollama(monkeypatch, {"destination": "Atlantis", "origin": "Lyon", "travellers": 3,
                              "budget_per_person": "300"})  # fmt: skip
    unknown = service.test_model("Nous sommes 3, de Lyon à Atlantis, 300 € chacun.", REF)
    assert any("Atlantis" in item for item in unknown["analysis"]["to_confirm"])


def test_a_blank_text_is_refused_by_the_adapter_and_recorded(tmp_path, monkeypatch):
    fake_ollama(monkeypatch, COVERED)
    result = real_adapter_service(tmp_path).test_model("   ", REF)
    assert result["status"] == "error" and result["error"]["title"] == "entrée refusée"
    assert result["call"] is None


# --- 2 and 3. the dialogue and the simulation ----------------------------------------------------


def scripted_service(tmp_path, *outputs):
    extractor = Scripted(*outputs)
    return make_service(tmp_path, extractor_factory=lambda: extractor), extractor


def test_a_full_conversation_from_the_first_sentence_to_the_proposal(tmp_path):
    incomplete = {**COVERED, "trip_type": None, "departure_after": None, "departure_before": None,
                  "return_after": None, "return_before": None}  # fmt: skip
    service, _ = scripted_service(tmp_path, incomplete)
    first = service.start_session("Nous sommes 3. Lyon Alger, 320 € chacun.", REF)
    assert first["status"] == "question" and first["question"]["kind"] == "missing_fields"
    session_id = first["session_id"]
    second = service.answer_session(session_id, "aller-retour")
    assert second["status"] == "question" and "trip_type" not in second["question"]["fields"]
    third = service.answer_session(
        session_id, "départ le 15 février 2027, retour le 25 février 2027"
    )
    assert third["status"] == "ready", third
    assert third["request"]["trip_type"] == "round_trip" and third["rounds"] == 2
    with pytest.raises(ServiceError) as refused:
        service.simulate(session_id, confirmed=False)
    assert refused.value.status == 422
    result = service.simulate(session_id, confirmed=True)
    assert result["status"] == "ok" and result["summary"]["coalitions"] >= 1
    assert [s["id"] for s in result["steps"]] == list(ts.STEP_LABELS)
    assert all(s["label"] for s in result["steps"])
    stages = [t["stage"] for t in result["timeline"]]
    assert stages[:3] == ["units", "pool", "admissibility"] and stages[-1] == "allocation"
    assert result["proposal"]["status"]["code"] != "no_admissible_offer"
    assert result["allocation"]["all_checks_hold"] is True
    mine = [b for b in result["coalitions"]["blocks"] if "user" in b["unit_ids"]]
    assert mine and len(mine[0]["unit_ids"]) > 1
    run = service.get_run(result["run_id"])
    assert run["status"] == "ok" and run["request_text"].startswith("Nous sommes 3")
    assert {"request", "units", "offers", "negotiations", "agents", "coalitions", "solvers",
            "allocation", "proposal", "timeline", "steps"} <= set(run["artifacts"])  # fmt: skip
    kinds = [e["step"] for e in run["events"]]
    assert kinds.count("question") == 2 and "validated_by_person" in kinds
    assert any(k.startswith("stage:") for k in kinds)
    question_event = next(e for e in run["events"] if e["step"] == "question")
    assert question_event["payload"]["text"].startswith("Précision 1/3")


def test_a_request_the_catalogue_does_not_cover_is_planned_and_says_so(tmp_path):
    jan = {**COVERED, "departure_after": "2027-01-20", "departure_before": "2027-01-20",
           "return_after": "2027-01-27", "return_before": "2027-01-27"}  # fmt: skip
    service, _ = scripted_service(tmp_path, jan)
    started = service.start_session("Nous sommes 3. " + TEXT, REF)
    assert started["status"] == "ready"
    result = service.simulate(started["session_id"], confirmed=True)
    assert result["status"] == "ok"
    assert result["summary"]["request_outcome"] == "no_admissible_offer"
    steps = {s["id"]: s for s in result["steps"]}
    assert steps["proposal"]["status"] == "warning" and steps["proposal"]["outputs"] == {
        "placed_in_a_coalition": False
    }
    assert all("user" not in b["unit_ids"] for b in result["coalitions"]["blocks"])


def test_the_steps_are_made_of_real_measurements(tmp_path):
    service, extractor = scripted_service(tmp_path, COVERED)
    started = service.start_session("Nous sommes 3. " + TEXT, REF)
    steps = {s["id"]: s for s in service.simulate(started["session_id"], confirmed=True)["steps"]}
    assert steps["negotiation"]["duration_ms"] > 0 and steps["shapley"]["duration_ms"] > 0
    assert steps["negotiation"]["outputs"]["negotiations"] == 62
    assert (
        steps["agents"]["outputs"]["broker_used"] is False
        and steps["agents"]["duration_ms"] is None
    )
    assert steps["optimization"]["outputs"]["solvers_compared"] == [
        "idp",
        "dp",
        "brute_force",
        "milp",
    ]
    assert steps["clarification"]["status"] == "skipped"
    assert steps["shapley"]["outputs"] == {"sums_hold": True}
    assert extractor.calls == 1


def test_a_simulation_needs_a_ready_request_and_a_known_session(tmp_path):
    incomplete = {**COVERED, "trip_type": None}
    service, _ = scripted_service(tmp_path, incomplete)
    started = service.start_session("Nous sommes 3. " + TEXT, REF)
    assert started["status"] == "question"
    with pytest.raises(ServiceError) as early:
        service.simulate(started["session_id"], confirmed=True)
    assert early.value.status == 409
    with pytest.raises(ServiceError) as unknown:
        service.get_session("nope")
    assert unknown.value.status == 404 and unknown.value.remedy
    with pytest.raises(ServiceError) as answered:
        service.answer_session("nope", "x")
    assert answered.value.status == 404
    with pytest.raises(ServiceError):
        service.start_session("   ", REF)


def test_an_answer_without_a_pending_question_is_a_conflict(tmp_path):
    service, _ = scripted_service(tmp_path, COVERED)
    started = service.start_session("Nous sommes 3. " + TEXT, REF)
    assert started["status"] == "ready"
    with pytest.raises(ServiceError) as conflict:
        service.answer_session(started["session_id"], "oui")
    assert conflict.value.status == 409


def test_the_end_of_the_dialogue_is_recorded_as_needing_clarification(tmp_path):
    incomplete = {**COVERED, "trip_type": None}
    service, _ = scripted_service(tmp_path, incomplete, incomplete, incomplete, incomplete)
    view = service.start_session("Nous sommes 3. " + TEXT, REF)
    for _ in range(3):
        view = service.answer_session(view["session_id"], "je ne sais pas")
    assert view["status"] == "needs_clarification" and "trip_type" in view["missing_fields"]
    run = service.get_run(view["run_id"])
    assert run["status"] == "needs_clarification" and run["summary"] == {
        "outcome": "needs_clarification"
    }


def test_a_failing_model_call_is_a_failed_run_not_a_lost_one(tmp_path, monkeypatch):
    body = io.BytesIO(json.dumps({"error": "model 'x' not found"}).encode())
    fake_ollama(monkeypatch, error=HTTPError("http://x", 404, "nf", {}, body))
    service = real_adapter_service(tmp_path)
    with pytest.raises(Exception, match="Ollama ne connaît pas"):
        service.start_session(TEXT, REF)
    (run,) = service.list_runs()
    assert run["status"] == "error" and "ModelNotFoundError" in run["error"]
    assert [e["step"] for e in service.get_run(run["run_id"])["events"]] == ["extraction"]


def test_the_history_lists_filters_and_deletes_runs(tmp_path, monkeypatch):
    fake_ollama(monkeypatch, COVERED)
    service = real_adapter_service(tmp_path)
    first = service.test_model(TEXT, REF)["run_id"]
    assert [r["run_id"] for r in service.list_runs()] == [first]
    assert service.list_runs(kind="simulation") == []
    assert service.history_stats()["runs"] == 1
    service.delete_run(first)
    with pytest.raises(ServiceError) as missing:
        service.get_run(first)
    assert missing.value.status == 404
    with pytest.raises(ServiceError):
        service.delete_run(first)


def test_sessions_expire_and_are_bounded(tmp_path, monkeypatch):
    service, _ = scripted_service(tmp_path, *([{**COVERED, "trip_type": None}] * 5))
    monkeypatch.setattr(ts, "MAX_SESSIONS", 2)
    views = [service.start_session("Nous sommes 3. " + TEXT, REF) for _ in range(3)]
    assert len(service._sessions) == 2
    with pytest.raises(ServiceError):
        service.get_session(views[0]["session_id"])  # the oldest one made room
    monkeypatch.setattr(ts, "SESSION_TTL_SECONDS", -1)
    service.start_session("Nous sommes 3. " + TEXT, REF)
    assert len(service._sessions) == 1  # the expired ones were purged
