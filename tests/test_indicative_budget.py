"""P-B5: an approximate amount is extracted as an indicative budget; the code makes the cap.

"Environ 500 €" is not a cap. The model writes it in ``indicative_budget_per_person`` and leaves
``budget_per_person`` empty; the application turns it into the cap used by the negotiation, with a
fixed margin (500 -> 550) that lives in the code, not in the model weights. A stated cap always
wins, an amount the text does not contain is removed, and requests without an indicative amount
behave exactly as before.
"""

import asyncio
import io
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from coalition_travel.application import request_understanding
from coalition_travel.application.clarification import ground_draft
from coalition_travel.application.request_contracts import TravelRequestDraft, draft_document
from coalition_travel.application.request_understanding import (
    INDICATIVE_BUDGET_MARGIN,
    understand_request,
    validate_request_draft,
    with_indicative_cap,
)
from coalition_travel.application.travel_units import build_travel_unit
from coalition_travel.infrastructure.llm.ollama import transport_schema
from coalition_travel.infrastructure.presentation.text_renderer import render_request_summary

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Multi-Agent"))
import plan_trip

REF = date(2027, 1, 23)
TEXT = "Nous sommes deux, aller-retour de Lyon à Alger, du 15 au 25 février 2027, environ 500 € par personne."
ROUTE = {
    "origin": "Lyon",
    "destination": "Alger",
    "travellers": 2,
    "trip_type": "round_trip",
    "departure_after": "2027-02-15",
    "departure_before": "2027-02-15",
    "return_after": "2027-02-25",
    "return_before": "2027-02-25",
}


def draft(**changes) -> TravelRequestDraft:
    return TravelRequestDraft.model_validate(ROUTE | changes)


# --- the contract -------------------------------------------------------------------------------


def test_the_field_sits_next_to_the_cap_in_the_transport_schema():
    schema = transport_schema()
    keys = list(schema["properties"])
    assert keys.index("indicative_budget_per_person") == keys.index("budget_per_person") + 1
    assert "indicative_budget_per_person" in schema["required"]


@pytest.mark.parametrize("value", ["0", "-5"])
def test_the_amount_must_be_positive(value):
    with pytest.raises(ValueError):
        draft(indicative_budget_per_person=value)


def test_documents_show_the_field_only_when_it_is_stated():
    assert "indicative_budget_per_person" not in draft_document(draft(budget_per_person="500"))
    assert (
        draft_document(draft(indicative_budget_per_person="500"))["indicative_budget_per_person"]
        == "500"
    )


# --- the rule: the cap is computed by the code --------------------------------------------------


def test_the_margin_is_a_constant_of_the_code():
    assert INDICATIVE_BUDGET_MARGIN == Decimal(50)


def test_an_indicative_amount_alone_becomes_the_cap_plus_the_margin():
    raw = draft(indicative_budget_per_person="500")
    assert raw.budget_per_person is None  # the model's output is not touched
    final = with_indicative_cap(raw)
    assert (final.budget_per_person, final.indicative_budget_per_person) == (
        Decimal(550),
        Decimal(500),
    )
    assert validate_request_draft(final, REF).status == "ready"


def test_cents_are_kept():
    final = with_indicative_cap(draft(indicative_budget_per_person="450.50"))
    assert final.budget_per_person == Decimal("500.50")


def test_a_stated_cap_always_wins():
    both = draft(budget_per_person="600", indicative_budget_per_person="500")
    assert with_indicative_cap(both) is both
    assert both.budget_per_person == Decimal(600)


def test_a_request_without_an_indicative_amount_is_returned_unchanged():
    plain = draft(budget_per_person="500")
    assert with_indicative_cap(plain) is plain
    nothing = draft()
    assert with_indicative_cap(nothing) is nothing


def test_the_rule_is_idempotent():
    once = with_indicative_cap(draft(indicative_budget_per_person="500"))
    assert with_indicative_cap(once) is once


def test_changing_the_margin_changes_the_cap_without_touching_the_model(monkeypatch):
    monkeypatch.setattr(request_understanding, "INDICATIVE_BUDGET_MARGIN", Decimal(100))
    assert with_indicative_cap(draft(indicative_budget_per_person="500")).budget_per_person == 600


def test_validation_of_the_raw_draft_still_asks_for_the_cap():
    """The rule is explicit: whoever uses the request calls with_indicative_cap first."""
    result = validate_request_draft(draft(indicative_budget_per_person="500"), REF)
    assert (result.status, result.missing_fields) == ("needs_clarification", ("budget_per_person",))


def test_the_indicative_amount_does_not_leak_into_the_unit():
    from_indicative = build_travel_unit("u", draft(indicative_budget_per_person="500"), REF)
    from_cap = build_travel_unit("u", draft(budget_per_person="550"), REF)
    assert from_indicative.fingerprint == from_cap.fingerprint
    assert from_indicative.budget_total_cents == 2 * 55_000


# --- extraction boundary and grounding ----------------------------------------------------------


class Fixed:
    provider_name, model = "scripted", "scripted"

    def __init__(self, data):
        self.data = data

    async def extract(self, text, reference_date):
        return TravelRequestDraft.model_validate(self.data)


def test_understand_request_finalises_unless_the_caller_grounds_first():
    extractor = Fixed(ROUTE | {"indicative_budget_per_person": "500"})
    ready = asyncio.run(understand_request(TEXT, extractor, REF))
    assert (ready.status, ready.request.budget_per_person) == ("ready", Decimal(550))
    raw = asyncio.run(understand_request(TEXT, extractor, REF, finalise=False))
    assert (raw.status, raw.request.budget_per_person) == ("needs_clarification", None)


def test_an_amount_the_text_does_not_contain_is_removed_so_no_cap_is_made():
    invented = draft(indicative_budget_per_person="500")
    kept = ground_draft(invented, TEXT, REF)
    assert kept.indicative_budget_per_person == Decimal(500)
    dropped = ground_draft(invented, "Nous sommes deux, aller-retour de Lyon à Alger", REF)
    assert dropped.indicative_budget_per_person is None
    assert with_indicative_cap(dropped).budget_per_person is None  # still asked, never invented


# --- the command --------------------------------------------------------------------------------


def command():
    cmd = plan_trip._Command(io.StringIO(""), io.StringIO(), io.StringIO(), {}, None, None, REF)
    cmd.reference_date, cmd.source = REF, "llm"
    return cmd


def test_the_command_asks_no_budget_question_and_returns_the_finalised_request():
    cmd = command()
    result = cmd.from_text(TEXT, Fixed(ROUTE | {"indicative_budget_per_person": "500"}))
    assert isinstance(result, TravelRequestDraft), cmd.stderr.getvalue()
    assert (result.budget_per_person, result.indicative_budget_per_person) == (
        Decimal(550),
        Decimal(500),
    )
    assert "budget" not in cmd.stderr.getvalue()


def test_a_hallucinated_indicative_amount_leads_to_the_budget_question():
    cmd = command()
    cmd.stdin = io.StringIO("450\n")
    result = cmd.from_text(
        "Nous sommes deux, aller-retour de Lyon à Alger, du 15 au 25 février 2027.",
        Fixed(ROUTE | {"indicative_budget_per_person": "500"}),
    )
    assert isinstance(result, TravelRequestDraft), cmd.stderr.getvalue()
    assert "budget" in cmd.stderr.getvalue()
    assert (result.budget_per_person, result.indicative_budget_per_person) == (
        Decimal(450),  # the traveller's own cap: no margin added
        None,
    )


def test_a_draft_file_with_an_indicative_amount_is_finalised():
    cmd = command()
    payload = draft(indicative_budget_per_person="500").model_dump_json().encode()
    result = cmd.from_draft_json(payload)
    assert isinstance(result, TravelRequestDraft), cmd.stderr.getvalue()
    assert result.budget_per_person == Decimal(550)


# --- what the traveller reads ---------------------------------------------------------------------


def test_the_summary_shows_where_the_cap_comes_from():
    final = with_indicative_cap(draft(indicative_budget_per_person="500"))
    assert (
        "- budget par personne : 550,00 € (plafond calculé : environ 500,00 € + marge de 50,00 €)"
        in render_request_summary(final)
    )


def test_a_stated_cap_is_shown_with_the_indicative_amount_without_claiming_a_margin():
    both = draft(budget_per_person="600", indicative_budget_per_person="500")
    assert "- budget par personne : 600,00 € (indicatif : environ 500,00 €)" in (
        render_request_summary(both)
    )


def test_the_summary_of_an_ordinary_request_is_unchanged():
    summary = render_request_summary(draft(budget_per_person="500"))
    assert "- budget par personne : 500,00 €\n" in summary + "\n"
    assert "plafond calculé" not in summary and "indicatif" not in summary
