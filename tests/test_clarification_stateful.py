"""Stateful clarification (audit of 2026-12-04): non-regression on the observed failures.

The drafts below are the raw outputs of qwen2.5:7b captured during the audit (case A:
Lyon-Marseille, two people; case B: nine people in three families; case C: the
reference sentence without dates), reduced to the fields that matter.
"""

import io
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from coalition_travel.application.clarification import (
    find_dates,
    find_travellers,
    ground_draft,
    merge_missing,
    read_answer,
)
from coalition_travel.application.request_contracts import TravelRequestDraft
from coalition_travel.application.request_understanding import StructuredOutputError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Multi-Agent"))
import plan_trip

REF = date(2026, 12, 4)
SENTENCE_C = (
    "Nous sommes deux personnes et souhaitons partir de Lyon pour Alger "
    "avec un budget de 500 € par personne."
)
# Case C, raw model output: count in an invented profile, departure = today, one_way.
RAW_C = {
    "origin": "Lyon",
    "destination": "Alger",
    "travellers": None,
    "budget_per_person": "500",
    "trip_type": "one_way",
    "departure_after": "2026-12-04",
    "profiles": [{"profile_id": "p1", "traveller_count": 2, "departure_after": "2026-12-04"}],
}


def draft(data) -> TravelRequestDraft:
    return TravelRequestDraft.model_validate(data)


# --- deterministic reading ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("Nous sommes deux personnes", 2),
        ("nous sommes exactement 2 voyageurs", 2),
        ("on est 3", 3),
        ("9 personnes, trois familles", 9),
        ("un budget de 500 € par personne", None),
    ],
)
def test_explicit_head_counts_are_read(text, count):
    assert find_travellers(text) == count


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("le 10 décembre", [date(2026, 12, 10)]),
        ("du 10 au 15décembre", [date(2026, 12, 15)]),
        ("2027-02-15 puis 2027-02-25", [date(2027, 2, 15), date(2027, 2, 25)]),
        ("le 3 janvier", [date(2027, 1, 3)]),  # next occurrence after the reference date
        ("15/02/2027", [date(2027, 2, 15)]),
        ("12.50 €", []),
    ],
)
def test_explicit_dates_are_read(text, expected):
    assert find_dates(text, REF) == expected


def test_one_date_per_window_closes_each_window():
    missing = ("departure_after", "departure_before", "return_after", "return_before")
    values = read_answer("départ le 10 décembre, retour le 15 décembre", missing, REF)
    assert values == {
        "departure_after": date(2026, 12, 10),
        "departure_before": date(2026, 12, 10),
        "return_after": date(2026, 12, 15),
        "return_before": date(2026, 12, 15),
    }


def test_a_bare_number_answers_the_only_numeric_question():
    assert read_answer("2", ("travellers",), REF) == {"travellers": 2}
    assert read_answer("2", ("travellers", "budget_per_person"), REF) == {}


# --- grounding -------------------------------------------------------------------------------


def test_case_c_invented_facts_are_removed_and_the_stated_count_is_kept():
    grounded = ground_draft(draft(RAW_C), SENTENCE_C, REF)
    assert grounded.travellers == 2
    assert grounded.departure_after is None and grounded.profiles[0].departure_after is None
    assert grounded.trip_type is None
    assert (grounded.origin, grounded.destination) == ("Lyon", "Alger")
    assert grounded.budget_per_person == Decimal(500)


def test_grounding_keeps_dates_and_trip_type_stated_in_the_text():
    text = "Lyon Alger aller-retour du 15 au 25 février 2027"
    data = RAW_C | {"trip_type": "round_trip", "departure_after": "2027-02-15"}
    grounded = ground_draft(draft(data), text, REF)
    assert (grounded.trip_type, grounded.departure_after) == ("round_trip", date(2027, 2, 15))


# --- merging ---------------------------------------------------------------------------------


def test_merge_never_overwrites_an_existing_value():
    state = draft({"origin": "Lyon", "destination": "Alger", "travellers": 2})
    merged = merge_missing(state, {"destination": "Marseille", "budget_per_person": 500})
    assert (merged.destination, merged.budget_per_person) == ("Alger", Decimal(500))


def test_a_count_that_contradicts_several_profiles_is_not_forced():
    profiles = [{"profile_id": f"f{k}", "traveller_count": n} for k, n in enumerate((3, 3, 2))]
    state = draft({"destination": "Alger", "profiles": profiles})
    assert merge_missing(state, {"travellers": 9}).travellers is None


# --- the command loop --------------------------------------------------------------------------


class Scripted:
    """Extractor returning scripted drafts, or raising a scripted exception."""

    provider_name, model = "scripted", "scripted"

    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), 0

    async def extract(self, text, reference_date):
        self.calls += 1
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return draft(output)


def run_loop(text, answers, extractor):
    command = plan_trip._Command(
        io.StringIO("".join(f"{a}\n" for a in answers)),
        io.StringIO(),
        io.StringIO(),
        {},
        None,
        None,
        REF,
    )
    command.reference_date, command.source = REF, "llm"
    return command.from_text(text, extractor), command.stderr.getvalue()


def test_case_c_completes_with_deterministic_answers_and_one_model_call():
    extractor = Scripted(RAW_C)
    result, stderr = run_loop(
        SENTENCE_C, ["aller-retour", "départ le 10 décembre, retour le 15 décembre"], extractor
    )
    assert isinstance(result, TravelRequestDraft), stderr
    assert (result.travellers, result.trip_type) == (2, "round_trip")
    assert (result.departure_before, result.return_after) == (
        date(2026, 12, 10),
        date(2026, 12, 15),
    )
    assert extractor.calls == 1
    assert "Combien de personnes" not in stderr  # stated in the sentence, never asked


def test_a_schema_error_during_a_round_keeps_the_state():
    """Case B, round 2: profiles 8 against travellers 9 used to abort with exit 1."""
    extractor = Scripted(RAW_C, StructuredOutputError("8 != 9"), RAW_C)
    result, _ = run_loop(
        SENTENCE_C, ["je ne sais pas", "aller simple", "le 10 décembre"], extractor
    )
    assert isinstance(result, TravelRequestDraft)
    assert (result.trip_type, result.departure_after) == ("one_way", date(2026, 12, 10))


def test_answered_fields_are_never_asked_again():
    extractor = Scripted(RAW_C)
    _, stderr = run_loop(SENTENCE_C, ["aller simple", "le 10 décembre"], extractor)
    assert stderr.count("aller simple ou d'un aller-retour") == 1
