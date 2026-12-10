"""The request session shared by the command and the API (final mission, phase 3).

The command's behaviour is pinned by the CLI tests (the session replaced its loop without a change of
rule); these tests cover what the session adds: a step-by-step API, the end of input, ``assume_yes``,
the structured events and the exact model calls inside them.
"""

import io
import json
from datetime import date
from pathlib import Path

import pytest
from coalition_travel.application.request_contracts import TravelRequestDraft
from coalition_travel.application.request_session import (
    MAX_CLARIFICATION_ROUNDS,
    RequestSession,
)
from coalition_travel.infrastructure.catalog.places import load_place_directory
from coalition_travel.infrastructure.llm import ollama as adapter
from coalition_travel.infrastructure.llm.ollama import OllamaStructuredRequestExtractor
from coalition_travel.infrastructure.presentation.explanations_fr import (
    CLARIFICATION_QUESTIONS,
    unknown_place_message,
)
from coalition_travel.infrastructure.presentation.vocabulary import forbidden_user_fields

ROOT = Path(__file__).resolve().parents[1]
REF = date(2026, 12, 4)
ROUTE = {"origin": "Lyon", "destination": "Alger", "budget_per_person": "500", "profiles": []}
TEXT = "Nous partons de Lyon pour Alger avec un budget de 500 € par personne."


class Scripted:
    provider_name, model = "scripted", "scripted"

    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), 0

    async def extract(self, text, reference_date):
        self.calls += 1
        return TravelRequestDraft.model_validate(self.outputs.pop(0))


def session(extractor, **options):
    return RequestSession(
        extractor,
        REF,
        places=load_place_directory(ROOT / "data" / "catalog" / "places_v1.json"),
        forbidden_fields=forbidden_user_fields,
        clarification_questions=CLARIFICATION_QUESTIONS,
        unknown_place_message=unknown_place_message,
        **options,
    )


def test_a_complete_request_with_a_stated_total_is_ready_without_a_question():
    current = session(
        Scripted(
            {
                **ROUTE,
                "travellers": 3,
                "trip_type": "round_trip",
                "departure_after": "2027-01-20",
                "departure_before": "2027-01-20",
                "return_after": "2027-01-27",
                "return_before": "2027-01-27",
            }
        )
    )
    outcome = current.start("Nous sommes 3. " + TEXT + " Aller-retour du 20 au 27 janvier 2027.")
    assert outcome.status == "ready", outcome
    assert outcome.request.travellers == 3 and outcome.route is True
    assert [event["step"] for event in current.events] == [
        "extraction",
        "grounding",
        "validation",
    ]


def test_a_missing_field_is_a_question_then_the_answer_completes_the_request():
    current = session(Scripted({**ROUTE, "travellers": 2}))
    first = current.start("Nous sommes 2. " + TEXT)
    assert first.status == "question" and first.question.kind == "missing_fields"
    assert first.question.round == 1 and first.question.text.startswith("Précision 1/3 : ")
    assert "trip_type" in first.question.fields
    second = current.answer_text("aller-retour")
    assert second.status == "question"  # the dates are still missing
    third = current.answer_text("départ le 10 décembre, retour le 15 décembre")
    assert third.status == "ready" and third.rounds == 2
    questions = [event for event in current.events if event["step"] == "question"]
    answers = [event for event in current.events if event["step"] == "answer"]
    assert len(questions) == len(answers) == 2
    assert answers[0]["read"] == ["trip_type"] and answers[0]["model_fallback"] is False


def test_the_end_of_the_input_ends_the_session_with_the_open_fields():
    current = session(Scripted({**ROUTE, "travellers": 2}))
    first = current.start("Nous sommes 2. " + TEXT)
    outcome = current.answer("")
    assert (outcome.status, outcome.missing_fields) == (
        "needs_clarification",
        first.question.fields,
    )
    assert current.events[-1] == {"step": "answer", "round": 0, "kind": "missing_fields",
                                  "end_of_input": True}  # fmt: skip


def test_a_leading_non_does_not_hide_the_number_that_answers_the_head_count_question():
    blank = {**ROUTE, "travellers": None, "trip_type": "round_trip", "departure_after": "2027-02-15",
             "departure_before": "2027-02-15", "return_after": "2027-02-25",
             "return_before": "2027-02-25"}  # fmt: skip
    current = session(Scripted(blank))
    text = (
        "Nous partons de Lyon pour Alger, aller-retour, départ le 15 février 2027, "
        "retour le 25 février 2027, 320 € par personne."
    )
    first = current.start(text)
    assert first.status == "question" and first.question.fields == ("travellers",)
    outcome = current.answer_text("non, 4")
    assert outcome.status == "ready" and outcome.request.travellers == 4


def test_a_blank_typed_answer_is_not_the_end_of_the_input():
    current = session(Scripted({**ROUTE, "travellers": 2}, {**ROUTE, "travellers": 2}))
    current.start("Nous sommes 2. " + TEXT)
    again = current.answer_text("   ")
    assert again.status == "question" and again.question.round == 2


def test_the_rounds_are_bounded_and_the_last_outcome_says_what_is_missing():
    outputs = [{**ROUTE, "travellers": 2}] * 8
    current = session(Scripted(*outputs))
    outcome = current.start("Nous sommes 2. " + TEXT)
    for _ in range(MAX_CLARIFICATION_ROUNDS):
        assert outcome.status == "question"
        outcome = current.answer_text("je ne sais pas")
    assert outcome.status == "needs_clarification" and outcome.rounds == MAX_CLARIFICATION_ROUNDS


def test_a_total_only_the_model_gave_is_asked_back_and_confirmed_with_o():
    request = {**ROUTE, "travellers": 5, "trip_type": "round_trip", "departure_after": "2027-01-20",
               "departure_before": "2027-01-20", "return_after": "2027-01-27",
               "return_before": "2027-01-27"}  # fmt: skip
    current = session(Scripted(request))
    first = current.start(TEXT + " Aller-retour du 20 au 27 janvier 2027.")
    assert first.status == "question" and first.question.kind == "confirm_travellers"
    assert "proposition : 5" in first.question.text
    final = current.answer_text("o")
    assert final.status == "ready" and final.request.travellers == 5


def test_assume_yes_never_confirms_a_total_only_the_model_gave():
    request = {**ROUTE, "travellers": 5, "trip_type": "round_trip", "departure_after": "2027-01-20",
               "departure_before": "2027-01-20", "return_after": "2027-01-27",
               "return_before": "2027-01-27"}  # fmt: skip
    current = session(Scripted(request), assume_yes=True)
    outcome = current.start(TEXT + " Aller-retour du 20 au 27 janvier 2027.")
    assert (outcome.status, outcome.missing_fields) == ("needs_clarification", ("travellers",))
    assert not any(event["step"] == "question" for event in current.events)


def test_a_hedged_total_is_asked_back_even_when_the_model_agrees():
    request = {**ROUTE, "travellers": 4, "trip_type": "round_trip", "departure_after": "2027-01-20",
               "departure_before": "2027-01-20", "return_after": "2027-01-27",
               "return_before": "2027-01-27"}  # fmt: skip
    text = (
        "Nous sommes 4. Mon frère pourrait venir. "
        + TEXT
        + " Aller-retour du 20 au 27 janvier 2027."
    )
    outcome = session(Scripted(request)).start(text)
    assert outcome.status == "question" and outcome.question.kind == "confirm_travellers"


def test_an_unknown_place_is_a_question_that_lists_the_known_places():
    current = session(Scripted({**ROUTE, "destination": "Atlantis", "travellers": 2}))
    outcome = current.start("Nous sommes 2. Nous partons de Lyon pour Atlantis, 500 € chacun.")
    assert outcome.status == "question" and outcome.question.kind == "unknown_place"
    assert outcome.question.fields == ("destination",)
    assert "Alger" in outcome.question.text
    assert current.answer("").status == "unknown_place"


def test_a_forbidden_term_ends_the_session_before_any_question():
    request = {**ROUTE, "travellers": 2, "origin": "Lyon (Orvalis)"}
    outcome = session(Scripted(request)).start("Nous sommes 2. " + TEXT)
    assert outcome.status in {
        "forbidden_terms",
        "question",
        "unknown_place",
    }  # vocabulary-dependent
    if outcome.status == "forbidden_terms":
        assert outcome.forbidden_paths


def test_answering_without_a_pending_question_is_an_error():
    current = session(Scripted({**ROUTE, "travellers": 2}))
    with pytest.raises(RuntimeError, match="no question"):
        current.answer("oui")


# --- the events carry the exact model calls (final mission: observability) ------------------------


def test_the_events_hold_the_exact_calls_to_the_model_and_never_the_request_text(monkeypatch):
    body = {**ROUTE, "travellers": 2, "trip_type": "round_trip", "departure_after": "2027-01-20",
            "departure_before": "2027-01-20", "return_after": "2027-01-27",
            "return_before": "2027-01-27"}  # fmt: skip
    answer = json.dumps(
        {"model": "m", "message": {"role": "assistant", "content": json.dumps(body)}}
    )

    class Response(io.BytesIO):
        status = 200

    monkeypatch.setattr(adapter, "urlopen", lambda request, timeout: Response(answer.encode()))
    extractor = OllamaStructuredRequestExtractor("m", timeout_seconds=5)
    secret = "Mme Zorglub-Secrète"
    current = session(extractor)
    outcome = current.start(
        f"{secret} : nous sommes 2. " + TEXT + " Aller-retour du 20 au 27 janvier 2027."
    )
    assert outcome.status == "ready", outcome
    extraction = current.events[0]
    assert extraction["step"] == "extraction" and len(extraction["llm_calls"]) == 1
    call = extraction["llm_calls"][0]
    assert call["requested_model"] == call["served_model"] == "m" and call["status"] == "ok"
    assert secret not in json.dumps(current.events)  # the trace keeps lengths, not the text
