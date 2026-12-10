"""Trip type (``find_trip_type``): the phrasings the first lists missed, and what must not match.

Review of 2026-12-08. ``ground_draft`` removes a trip type that the text gives no basis for, so a phrase the
rule did not know ("un seul sens", "nous rentrons le 12 juin") erased a correct answer of the model. The new
phrasings come from the dataset's banks and the annotation guide; each is anchored on a subject or on the end
of the clause so that an ordinary expression does not read as a trip type. A second change keeps a
``round_trip`` of the model when the text states the return date (rule R1 of the guide).

Out of this step, and pinned below as strict ``xfail``: the negation ("pas d'aller simple" is a round trip) and
the false positives the rule already had ("une chambre simple", "un retour d'expérience", "Back to the
office"). The measures on the dataset are in-sample: the phrasings were chosen looking at it.
"""

import json
import sys
from datetime import date
from pathlib import Path

import pytest
from coalition_travel.application.clarification import (
    _stay_end_dates,
    find_dates,
    find_trip_type,
    ground_draft,
    read_answer,
)
from coalition_travel.application.request_contracts import TravelRequestDraft

ROOT = Path(__file__).resolve().parents[1]
REF = date(2026, 12, 4)

# --- the new phrasings ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Un seul sens, merci.",
        "Seulement l'aller svp.",
        "Uniquement l'aller.",
        "Aller uniquement.",
        "Aller unique.",
        "Pas besoin de retour.",
        "On n'a pas besoin du retour.",
        "Je ne reviens pas.",
        "On ne revient pas, c'est un aller.",
        "Nous ne reviendrons pas.",
        "No return needed.",
        "Outbound only please.",
        "Just the outbound.",
        "Single trip.",
        "Note: single trip.",
        "We're not coming back.",
        "We don't need a return.",
    ],
)
def test_the_new_one_way_phrasings_are_read(text):
    assert find_trip_type(text) == "one_way"


@pytest.mark.parametrize(
    "text",
    [
        "Nous rentrons le 12 juin 2027.",
        "Ah et nous rentrons en septembre.",
        "On rentre le 3 mai.",
        "Nous rentrons dans quinze jours.",
        "Nous revenons le 14 septembre.",
        "On revient le 20.",
        "Out and back.",
    ],
)
def test_the_new_round_trip_phrasings_are_read(text):
    assert find_trip_type(text) == "round_trip"


def test_an_answer_to_the_trip_type_question_uses_the_new_phrasings():
    assert read_answer("un seul sens", ("trip_type",), REF) == {"trip_type": "one_way"}
    assert read_answer("on rentre le 12", ("trip_type",), REF) == {"trip_type": "round_trip"}


# --- what must not match --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Ça revient à 300 euros par personne.",
        "Le total revient à 1200 euros pour le groupe.",
        "Ça ne revient pas cher.",
        "Ça rentre dans notre budget de 400 euros.",
        "Le prix rentre dans le plafond.",
        "On rentre dans le budget.",
        "Nous rentrons dans notre enveloppe de 500 euros.",
        "On revient vers vous demain avec les dates.",
        "A single trip to Rome for 3 of us.",
    ],
)
def test_an_ordinary_expression_is_not_a_trip_type(text):
    assert find_trip_type(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # a negation followed by a date is a return window, not a one-way trip
        ("Je ne reviens pas avant le 12 mars.", "round_trip"),
        ("Pas de retour avant le 15 mars.", "round_trip"),
        ("No return before 2027-08-14.", "round_trip"),
        ("We are not coming back before March.", "round_trip"),
        ("No return after 29th of january 2028.", "round_trip"),
    ],
)
def test_a_return_window_stays_a_round_trip(text, expected):
    assert find_trip_type(text) == expected


# --- known limits, pinned so that fixing one is noticed ---------------------------------------------------

LIMIT = "known limit, unchanged by this step"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Nous voulons une chambre simple et une chambre double.", marks=pytest.mark.xfail(strict=True, reason=LIMIT)),
        pytest.param("C'est simple : nous partons à Rome le 3 mars.", marks=pytest.mark.xfail(strict=True, reason=LIMIT)),
        pytest.param("Réserver aussi une place simple pour le bagage.", marks=pytest.mark.xfail(strict=True, reason=LIMIT)),
        pytest.param("On a aussi un retour d'expérience à partager.", marks=pytest.mark.xfail(strict=True, reason=LIMIT)),
        pytest.param("Un retour de vol négatif avec CloudWing nous a refroidis.", marks=pytest.mark.xfail(strict=True, reason=LIMIT)),
        pytest.param("Back to the office on Monday, flight on Sunday.", marks=pytest.mark.xfail(strict=True, reason=LIMIT)),
    ],
)  # fmt: skip
def test_false_positives_the_rule_already_had(text):
    assert find_trip_type(text) is None


NEGATION = "the negation is not read yet (separate step)"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Je ne veux pas d'aller simple.", marks=pytest.mark.xfail(strict=True, reason=NEGATION)),
        pytest.param("Surtout pas un aller simple, on revient.", marks=pytest.mark.xfail(strict=True, reason=NEGATION)),
        pytest.param("Ce n'est pas un aller simple : on rentre aussi.", marks=pytest.mark.xfail(strict=True, reason=NEGATION)),
        pytest.param("Pas de vol aller simple, on veut revenir.", marks=pytest.mark.xfail(strict=True, reason=NEGATION)),
        pytest.param("Nous ne voulons pas de trajet sans retour.", marks=pytest.mark.xfail(strict=True, reason=NEGATION)),
    ],
)  # fmt: skip
def test_the_negation_of_a_one_way_trip_is_not_read_yet(text):
    assert find_trip_type(text) == "round_trip"


# --- grounding: a stated return date supports a round trip -----------------------------------------------

ROUTE = {"origin": "Cracovie", "destination": "Sétif", "budget_per_person": "300", "travellers": 4}
STAY = "Pour 4 voyageurs, Cracovie Sétif. Séjour du 17 au 21 décembre 2027."


def grounded(text, **fields):
    draft = TravelRequestDraft.model_validate({**ROUTE, **fields})
    return ground_draft(draft, text, REF)


def test_a_stated_return_date_keeps_the_round_trip_of_the_model():
    result = grounded(
        STAY, trip_type="round_trip", departure_after="2027-12-17", return_after="2027-12-21"
    )
    assert result.trip_type == "round_trip"
    assert result.return_after == date(2027, 12, 21)  # the date itself is kept as always


def test_a_return_date_the_text_does_not_state_does_not_support_the_trip_type():
    text = "Pour 4 voyageurs, Cracovie Sétif, départ le 17 décembre 2027, séjour de 4 nuits."
    result = grounded(
        text, trip_type="round_trip", departure_after="2027-12-17", return_after="2027-12-21"
    )
    assert result.trip_type is None  # computed from a duration, not stated: the person is asked


def test_a_round_trip_without_a_cue_or_a_return_date_is_still_removed():
    result = grounded(
        "Pour 4 voyageurs, Cracovie Sétif, le 17 décembre 2027.", trip_type="round_trip"
    )
    assert result.trip_type is None  # the guard against an invented trip type


def test_a_one_way_trip_with_a_return_date_is_a_conflict_that_is_asked():
    result = grounded(
        STAY, trip_type="one_way", departure_after="2027-12-17", return_after="2027-12-21"
    )
    assert result.trip_type is None


def test_a_cue_in_the_text_still_supports_the_trip_type():
    result = grounded("Un seul sens, Cracovie Sétif, le 17 décembre 2027.", trip_type="one_way")
    assert result.trip_type == "one_way"


# --- a cue that says the opposite is a contradiction: the person is asked (review of 2026-12-08) -----------


@pytest.mark.parametrize(
    ("text", "model"),
    [
        ("Un seul sens, merci. Cracovie Sétif, le 17 décembre 2027.", "round_trip"),
        ("Nous faisons un aller-retour. Cracovie Sétif, le 17 décembre 2027.", "one_way"),
        ("Aller simple Cracovie Sétif, le 17 décembre 2027.", "round_trip"),
        ("Seulement l'aller. Cracovie Sétif, le 17 décembre 2027.", "round_trip"),
        ("A/R Cracovie Sétif, le 17 décembre 2027.", "one_way"),
        ("Nous rentrons le 21 décembre 2027. Cracovie Sétif.", "one_way"),
    ],
)
def test_a_cue_that_contradicts_the_model_removes_its_value(text, model):
    assert grounded(text, trip_type=model).trip_type is None


@pytest.mark.parametrize(
    ("text", "model"),
    [
        ("Un seul sens, merci. Cracovie Sétif, le 17 décembre 2027.", "one_way"),
        ("Aller-retour Cracovie Sétif, le 17 décembre 2027.", "round_trip"),
        ("Nous rentrons le 21 décembre 2027. Cracovie Sétif.", "round_trip"),
    ],
)
def test_a_cue_that_agrees_with_the_model_keeps_its_value(text, model):
    assert grounded(text, trip_type=model).trip_type == model


@pytest.mark.xfail(
    strict=True,
    reason="the negation is not read yet, so the contradiction rule also asks about a correct "
    "round_trip (a separate step)",
)
@pytest.mark.parametrize(
    "text",
    [
        "Je ne veux pas d'aller simple.",
        "Ce n'est pas un aller simple : on rentre aussi.",
        "Pas de vol aller simple, on veut revenir.",
    ],
)
def test_a_correct_round_trip_is_kept_when_the_one_way_trip_is_negated(text):
    result = grounded(text + " Cracovie Sétif, le 17 décembre 2027.", trip_type="round_trip")
    assert result.trip_type == "round_trip"


# --- a date written in the text is not a return date (review of 2026-12-08) ---------------------------------


@pytest.mark.parametrize(
    ("text", "return_date"),
    [
        # the departure date, written in the text, put in the return window by the model
        ("Pour 4 voyageurs, Cracovie Sétif, départ le 17 décembre 2027.", "2027-12-17"),
        # a meeting, not a return
        ("Réunion à Sétif le 21 décembre 2027. Départ le 17 décembre 2027.", "2027-12-21"),
        # a departure window, not a stay
        ("Cracovie Sétif. Départ possible du 17 au 21 décembre 2027.", "2027-12-21"),
        ("Voyage : départ du 17 au 21 décembre 2027, Cracovie Sétif.", "2027-12-21"),
        # a stay range, but the model took its start for the return
        (STAY, "2027-12-17"),
        # a stay word and a single date is not a range
        ("Cracovie Sétif. Séjour le 21 décembre 2027.", "2027-12-21"),
    ],
)
def test_a_date_that_is_not_the_end_of_a_stay_does_not_support_a_round_trip(text, return_date):
    result = grounded(
        text, trip_type="round_trip", departure_after="2027-12-17", return_after=return_date
    )
    assert result.trip_type is None


@pytest.mark.parametrize(
    ("text", "departure", "return_date"),
    [
        (STAY, "2027-12-17", "2027-12-21"),
        (
            "Cracovie Sétif. Séjour du 2 septembre 2027 au 21 septembre 2027.",
            "2027-09-02",
            "2027-09-21",
        ),
        (
            "Cracovie Sétif. Vacances prévues du 11 mars 2028 au 3 avril 2028.",
            "2028-03-11",
            "2028-04-03",
        ),
        ("Cracovie Sétif. Dates du voyage : du 3 au 19 mars 2028.", "2028-03-03", "2028-03-19"),
    ],
)
def test_the_end_of_a_stay_range_supports_a_round_trip(text, departure, return_date):
    result = grounded(
        text, trip_type="round_trip", departure_after=departure, return_after=return_date
    )
    assert result.trip_type == "round_trip"


# --- a later date in the same sentence is not the end of the stay (second review of 2026-12-08) -----------


def test_a_later_meeting_does_not_become_the_return_date():
    text = "Séjour du 17 au 21/12/2027, réunion le 24/12/2027."
    result = grounded(
        text, trip_type="round_trip", departure_after="2027-12-17", return_after="2027-12-24"
    )
    assert result.trip_type is None


def test_the_end_of_the_stay_is_the_first_date_after_the_connector():
    text = "Séjour du 17 au 21/12/2027, réunion le 24/12/2027."
    assert _stay_end_dates(text, REF) == {date(2027, 12, 21)}


LATER_DATE = [
    "Séjour du 17 au 21/12/2027, réunion le 24/12/2027.",
    "Séjour du 17 au 21 décembre 2027 puis réunion le 24 décembre 2027.",
    "Séjour du 17 au 21 décembre 2027 et réunion le 24 décembre 2027.",
    "Vacances entre le 17 et le 21 décembre 2027, réunion le 24 décembre 2027.",
]


@pytest.mark.parametrize("text", LATER_DATE)
def test_a_date_after_the_end_of_the_stay_does_not_support_a_round_trip(text):
    result = grounded(
        text, trip_type="round_trip", departure_after="2027-12-17", return_after="2027-12-24"
    )
    assert result.trip_type is None


@pytest.mark.parametrize("text", LATER_DATE)
def test_the_true_end_of_the_stay_is_still_supported_when_another_date_follows(text):
    result = grounded(
        text, trip_type="round_trip", departure_after="2027-12-17", return_after="2027-12-21"
    )
    assert result.trip_type == "round_trip"


@pytest.mark.parametrize(
    ("text", "departure", "return_date", "supported"),
    [
        # a weekday between the connector and the date is allowed
        ("Séjour du lundi 20 au vendredi 24 décembre 2027.", "2027-12-20", "2027-12-24", True),
        # "et" does not pair with "du": two dates, not a range
        ("Séjour du 17 décembre et du 24 décembre 2027.", "2027-12-17", "2027-12-24", False),
        # the date is too far from the connector to be the second bound of the range
        (
            "Séjour du 17 au dîner de gala, avec fête le 24 décembre 2027.",
            "2027-12-17",
            "2027-12-24",
            False,
        ),
    ],
)
def test_the_second_bound_of_the_range_is_read_exactly(text, departure, return_date, supported):
    result = grounded(
        text, trip_type="round_trip", departure_after=departure, return_after=return_date
    )
    assert (result.trip_type == "round_trip") is supported


@pytest.mark.parametrize(
    "text",
    [
        # real shape of train-0980: "7th of October" is not a date that find_dates reads
        "Cracovie Sétif. Vacation from 24 Sep 2027 to 7th of October 2027.",
        # the second bound is not a date at all
        "Cracovie Sétif. Séjour du 24 septembre 2027 au dimanche suivant.",
    ],
)
def test_an_unreadable_second_bound_does_not_fall_back_on_the_start_date(text):
    """The reviewed extraction took the last date it found, here the START of the stay, as its end."""
    assert _stay_end_dates(text, REF) == set()
    result = grounded(
        text, trip_type="round_trip", departure_after="2027-09-24", return_after="2027-09-24"
    )
    assert result.trip_type is None


def test_find_dates_still_returns_the_dates_in_order_of_appearance():
    text = "Retour le 5 mars 2028, départ le 2028-03-01 et le 3/3/28."
    assert find_dates(text, REF) == [date(2028, 3, 5), date(2028, 3, 1), date(2028, 3, 3)]


@pytest.mark.xfail(
    strict=True, reason="known limit: find_dates does not read month-first English dates"
)
def test_an_english_stay_range_is_not_read_yet():
    text = "Flights from Cracovie to Setif. Holiday from November 13, 2027 to November 30, 2027."
    result = grounded(
        text, trip_type="round_trip", departure_after="2027-11-13", return_after="2027-11-30"
    )
    assert result.trip_type == "round_trip"


# --- the dataset's banks and examples --------------------------------------------------------------------


def banks():
    sys.path.insert(0, str(ROOT / "finetuning"))
    try:
        from ftbuild import banks
    except ImportError:
        pytest.skip("the fine-tuning kit is not in this checkout")
    finally:
        sys.path.remove(str(ROOT / "finetuning"))
    return banks


def test_every_phrase_of_the_trip_banks_is_read_with_the_policy_value():
    source = banks()
    expected = {
        "fr.trip.round": "round_trip",
        "en.trip.round": "round_trip",
        "fr.trip.open_return": "round_trip",
        "en.trip.open_return": "round_trip",
        "fr.trip.one_way": "one_way",
        "en.trip.one_way": "one_way",
    }  # the negated bank is the separate step
    wrong = []
    for key, value in expected.items():
        for entry in source.B[key]:
            text = entry if isinstance(entry, str) else entry[0]
            if find_trip_type(text) != value:
                wrong.append((key, text, find_trip_type(text)))
    assert wrong == []


def test_the_rule_is_silent_on_few_labelled_examples_of_the_dataset():
    """In-sample: the phrasings were chosen looking at train and validation. The test set is never read."""
    path = ROOT / "data" / "finetuning" / "v0.2.1" / "audit_dataset.jsonl"
    if not path.is_file():
        pytest.skip("the fine-tuning dataset is not in this checkout")
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    rows = [row for row in rows if row["split"] in ("train", "validation")]
    labelled = [row for row in rows if row["expected"]["trip_type"] is not None]
    silent = sum(find_trip_type(row["text"]) is None for row in labelled)
    read_when_unlabelled = sum(
        find_trip_type(row["text"]) is not None
        for row in rows
        if row["expected"]["trip_type"] is None
    )
    assert len(labelled) == 1053
    assert silent <= 35  # it was 143 before this step
    assert read_when_unlabelled <= 6  # it was 6: no new false reading
