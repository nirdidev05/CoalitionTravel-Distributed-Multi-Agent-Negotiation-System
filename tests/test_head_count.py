"""Head count (audit of 2026-12-08): total versus subgroup, provenance, partial profiles.

The first reader returned the size of a subgroup as the total ("Pour 2 personnes du groupe de 5" ->
2, "3 adultes et 2 enfants" -> 3), ``fill_travellers`` rewrote a lone profile to the stated total
(its constraints then applied to everybody), and nothing recorded where a total came from. These
tests pin the conservative reader (it abstains rather than guesses), the origin of a total, the
completion of a partial profile, the summary note and the real clarification loop
(``plan_trip.from_text``, then the whole command with ``--yes``).
"""

import io
import json
import sys
from datetime import date
from pathlib import Path

import plan_trip
import pytest
from coalition_travel.application.clarification import (
    clear_travellers,
    fill_travellers,
    find_travellers,
    ground_draft,
    merge_missing,
    normalise,
    replace_travellers,
)
from coalition_travel.application.head_count import (
    IDIOMS_EN,
    IDIOMS_FR,
    SOLO_PHRASES,
    ProfileConflict,
    profile_conflict,
    profile_sizes_written,
    read_total,
    travellers_provenance,
    written_counts,
)
from coalition_travel.application.request_contracts import TravelRequestDraft
from coalition_travel.infrastructure.presentation.json_renderer import validate_status_document
from coalition_travel.infrastructure.presentation.text_renderer import render_request_summary
from head_count_corpus import ANSWERS, BLIND, READABLE, UNKNOWABLE

ROOT = Path(__file__).resolve().parents[1]
REF = date(2026, 12, 4)


def draft(data) -> TravelRequestDraft:
    return TravelRequestDraft.model_validate(data)


# --- the reader: the examples of the specification ------------------------------------------------


@pytest.mark.parametrize(
    ("text", "total"),
    [
        ("Nous sommes 5", 5),
        ("Au total, 5 voyageurs", 5),
        ("Groupe de 5 personnes, dont 2 adultes", 5),
        ("Pour 2 personnes du groupe de 5", 5),
        ("3 adultes et 2 enfants", 5),
        ("Nous sommes 2 couples", 4),
        ("Voyageurs : 4", 4),
        ("Nous sommes 3 adultes et 2 enfants", 5),
        ("Nous sommes 6, dont 3 adultes et 2 enfants", 6),
        ("ma femme et moi", 2),
        ("Je voyage seul", 1),
        # the cases that were pinned before and must still be read
        ("Nous sommes deux personnes", 2),
        ("nous sommes exactement 2 voyageurs", 2),
        ("on est 3", 3),
        ("9 personnes, trois familles", 9),
    ],
)
def test_explicit_markers_sums_and_idioms_give_the_total(text, total):
    assert find_travellers(text) == total


@pytest.mark.parametrize(
    "text",
    [
        "Deux personnes ont une contrainte de date.",  # a subgroup: the total is unknown
        "un budget de 500 € par personne",
        "Pour 2 personnes du groupe, ce sera le 28 juin.",
        "2 personnes partent avant le 10, 3 personnes après le 20.",  # competing counts
        "Nous sommes 3 ou 4.",
    ],
)
def test_a_subgroup_or_competing_counts_give_nothing(text):
    assert find_travellers(text) is None


def test_the_size_of_a_subgroup_is_never_the_total_even_with_a_stated_total():
    # a counting sentence that disagrees with the marker: the reader abstains, it never picks the 2
    assert find_travellers("Nous sommes 8. Pour 2 personnes, départ après le 10.") in (8, None)
    assert find_travellers("Pour 2 personnes du groupe de 5 : budget 100 €.") == 5


def test_a_reading_says_how_it_was_obtained():
    assert read_total("Nous sommes 5").source == "explicit"
    assert read_total("3 adultes et 2 enfants").source == "derived"
    assert read_total("Nous sommes 2 couples").source == "derived"
    ambiguous = read_total("Nous serons 5 ou 6.")
    assert (ambiguous.value, ambiguous.ambiguous) == (None, True)
    assert not read_total("Je cherche un vol pour Rome")


def test_a_bare_number_is_an_answer_only_when_the_question_was_asked():
    assert find_travellers("5") is None
    assert find_travellers("5", bare_number_allowed=True) == 5
    assert find_travellers("2 adultes", bare_number_allowed=True) == 2
    assert find_travellers("2 adultes") is None  # alone, in a request: perhaps only the adults


# --- the hand-written corpus: errors and abstention -------------------------------------------------


def measure(cases, *, answer=False):
    """(errors, readable cases read right, readable cases abstained on, unknowable cases)."""
    errors, right, abstained, unknowable = [], 0, 0, 0
    for text, truth in cases:
        value = read_total(text, answer=answer).value
        if truth is None:
            unknowable += 1
            if value is not None:
                errors.append((text, truth, value))
        elif value == truth:
            right += 1
        elif value is None:
            abstained += 1
        else:
            errors.append((text, truth, value))
    return errors, right, abstained, unknowable


def test_no_error_on_the_hand_written_corpus_and_the_abstention_is_bounded():
    errors, right, abstained, _ = measure(READABLE)
    assert errors == []
    assert right + abstained == len(READABLE)
    assert abstained / len(READABLE) <= 0.30  # it must not abstain its way to zero errors


def test_nothing_is_read_where_nothing_can_be_said():
    errors, _, _, unknowable = measure(UNKNOWABLE)
    assert errors == []
    assert unknowable == len(UNKNOWABLE)


def test_answers_to_the_question_are_read_without_error():
    errors, right, abstained, _ = measure(ANSWERS, answer=True)
    assert errors == []
    assert abstained == 0  # every determinable answer of the corpus is read
    assert right == sum(1 for _, truth in ANSWERS if truth is not None)


def test_the_blind_batch_has_no_error():
    """Written after the rules were final; it never changed them."""
    errors, _, _, _ = measure(BLIND)
    assert errors == []


# --- the dataset (in-sample: the rules were tuned looking at it) --------------------------------------


def dataset_rows():
    path = ROOT / "data" / "finetuning" / "v0.2.1" / "audit_dataset.jsonl"
    if not path.is_file():
        pytest.skip("the fine-tuning dataset is not in this checkout")
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    return [row for row in rows if row["split"] in ("train", "validation")]  # the test set: never


def test_the_reader_never_returns_a_wrong_total_on_the_dataset():
    wrong, with_profiles, read_profiles = [], 0, 0
    for row in dataset_rows():
        label = row["expected"]
        value = read_total(row["text"]).value
        if label["profiles"] and label["travellers"] is not None:
            with_profiles += 1
            read_profiles += value == label["travellers"]
        if value is not None and value != label["travellers"]:
            wrong.append((row["id"], label["travellers"], value))
    assert wrong == []  # also for the 129 profile examples: never the size of a subgroup
    assert with_profiles == 129
    assert read_profiles >= 40  # the reader still reads a good part of them


# --- the tables are the dataset's -----------------------------------------------------------------


def banks():
    sys.path.insert(0, str(ROOT / "finetuning"))
    try:
        from ftbuild import banks
    except ImportError:
        pytest.skip("the fine-tuning kit is not in this checkout")
    finally:
        sys.path.remove(str(ROOT / "finetuning"))
    return banks


def test_the_idiom_tables_equal_the_dataset_banks():
    source = banks()
    assert IDIOMS_FR == source.IDIOMS_FR
    assert IDIOMS_EN == source.IDIOMS_EN


def test_the_solo_phrases_equal_the_dataset_banks():
    source = banks()
    dataset = {
        normalise(entry).rstrip(".")
        for key in ("fr.trav.solo", "en.trav.solo")
        for entry in source.B[key]
    }
    assert {normalise(phrase) for phrase in SOLO_PHRASES} == dataset


# --- where a total comes from --------------------------------------------------------------------------

BASE = {"destination": "Tokyo", "budget_per_person": "500"}


@pytest.mark.parametrize(
    ("text", "total", "origin"),
    [
        ("Nous sommes 5 pour Tokyo.", 5, "explicit"),
        ("Tokyo : 3 adultes et 2 enfants.", 5, "derived"),
        ("Tokyo, ma femme et moi.", 2, "derived"),
        ("Un voyage à Tokyo avec des amis.", 5, "model_only"),
        ("Nous sommes 4 pour Tokyo.", 5, "model_only"),  # the text says another number
        ("Nous serons 5 ou 6 à Tokyo.", 5, "model_only"),
    ],
)
def test_the_origin_of_a_total(text, total, origin):
    assert travellers_provenance(draft({**BASE, "travellers": total}), text) == origin


def test_no_total_means_no_origin():
    assert travellers_provenance(draft(BASE), "Nous sommes 5") is None


def test_the_sizes_of_all_the_profiles_corroborate_their_sum():
    profiles = [{"profile_id": f"g{k}", "traveller_count": n} for k, n in enumerate((5, 3, 2))]
    request = draft({**BASE, "travellers": 10, "profiles": profiles})
    text = "Tokyo : 5 à 120 euros, 3 à 200 euros et 2 à 150 euros par personne."
    assert profile_sizes_written(request, text)
    assert travellers_provenance(request, text) == "derived"
    assert travellers_provenance(request, "Tokyo : 5 à 120 euros et 3 à 200 euros.") == "model_only"


def test_the_word_one_is_not_a_written_size():
    assert written_counts("un vol pour une personne le 5 mars à 300 €")[1] == 0
    profiles = [
        {"profile_id": "a", "traveller_count": 1},
        {"profile_id": "b", "traveller_count": 2},
    ]
    request = draft({**BASE, "travellers": 3, "profiles": profiles})
    assert travellers_provenance(request, "un d'entre nous et 2 autres") == "model_only"


# --- a profile cannot vouch for the total it belongs to (review of 2026-12-08) -----------------------


def one_group(total):
    """The shape a model gives when it puts the whole group in a single profile."""
    profile = {"profile_id": "groupe", "traveller_count": total}
    return draft({**BASE, "travellers": total, "profiles": [profile]})


@pytest.mark.parametrize(
    ("text", "total"),
    [
        ("Roughly 8 travellers. Up to 100 euros each.", 8),  # approximate: the reader abstains
        ("Il y a 2 personnes qui voyagent. Le groupe compte 4 personnes.", 2),  # a contradiction
        ("8 d'entre nous veulent un vol direct.", 8),  # the size of a subgroup, taken for the group
        ("Nous serons 8 ou 9 personnes.", 8),  # two possible totals
    ],
)
def test_a_single_profile_cannot_vouch_for_its_own_total(text, total):
    request = one_group(total)
    assert read_total(text).value is None  # nothing in the text says the total
    assert not profile_sizes_written(request, text)
    assert travellers_provenance(request, text) == "model_only"


def test_two_profiles_whose_sizes_the_text_writes_still_corroborate_their_sum():
    profiles = [
        {"profile_id": "a", "traveller_count": 5},
        {"profile_id": "b", "traveller_count": 2},
    ]
    request = draft({**BASE, "travellers": 7, "profiles": profiles})
    text = "5 personnes : sans Orvalis. 2 personnes : sans Northstar."
    assert read_total(text).value is None  # the reader alone does not say 7
    assert profile_sizes_written(request, text)
    assert travellers_provenance(request, text) == "derived"


@pytest.mark.parametrize(
    "text",
    [
        "Tokyo, 2 nuits puis 3 jours sur place.",
        "Tokyo, 2 € puis 3 euros.",
        "Vol à 2 heures, retour à 3 h.",
        "Tokyo, départ le 2 mars, retour le 3 avril.",
    ],
)
def test_sizes_written_as_durations_amounts_hours_or_dates_do_not_count(text):
    profiles = [
        {"profile_id": "a", "traveller_count": 2},
        {"profile_id": "b", "traveller_count": 3},
    ]
    request = draft({**BASE, "travellers": 5, "profiles": profiles})
    assert not profile_sizes_written(request, text)
    assert travellers_provenance(request, text) == "model_only"


def test_sizes_written_for_other_things_do_not_count():
    # was a strict xfail ("the count of numbers does not look at what a number counts"): the
    # distractor nouns of ``_THING`` (rooms, luggage, seats, flights...) are now left out
    profiles = [
        {"profile_id": "a", "traveller_count": 2},
        {"profile_id": "b", "traveller_count": 3},
    ]
    request = draft({**BASE, "travellers": 5, "profiles": profiles})
    assert travellers_provenance(request, "Tokyo, il nous faut 2 chambres et 3 valises.") == (
        "model_only"
    )


# --- a profile is a subgroup: it is completed, never overwritten ---------------------------------------

PARTIAL = {
    **BASE,
    "profiles": [{"profile_id": "p1", "traveller_count": 2, "departure_after": "2026-12-20"}],
}


def test_a_partial_profile_is_kept_and_the_rest_of_the_group_is_added():
    filled = fill_travellers(draft(PARTIAL), 5)
    first, rest = filled.profiles
    assert filled.travellers == 5
    assert (first.profile_id, first.traveller_count) == ("p1", 2)
    assert first.departure_after == date(2026, 12, 20)  # its constraint is intact
    assert (rest.profile_id, rest.traveller_count) == ("autres", 3)
    assert rest.departure_after is None and rest.budget_per_person is None  # nothing of its own


def test_the_added_profile_gets_a_unique_name():
    crowded = {**PARTIAL, "profiles": [{"profile_id": "autres", "traveller_count": 2}]}
    names = [profile.profile_id for profile in fill_travellers(draft(crowded), 4).profiles]
    assert names == ["autres", "autres-2"]


def test_a_profile_that_already_covers_the_total_is_untouched():
    request = draft({**PARTIAL, "profiles": [{"profile_id": "p1", "traveller_count": 4}]})
    filled = fill_travellers(request, 4)
    assert (filled.travellers, [p.traveller_count for p in filled.profiles]) == (4, [4])


def test_a_profile_larger_than_the_total_is_a_contradiction_nothing_is_forced():
    request = draft({**BASE, "profiles": [{"profile_id": "p1", "traveller_count": 5}]})
    assert fill_travellers(request, 3) == request
    assert profile_conflict(request, 3) == ProfileConflict(represented=5, profile_id="p1")


def test_several_profiles_that_do_not_add_up_are_not_forced():
    profiles = [{"profile_id": f"f{k}", "traveller_count": n} for k, n in enumerate((3, 3, 2))]
    request = draft({**BASE, "profiles": profiles})
    assert merge_missing(request, {"travellers": 9}).travellers is None
    assert profile_conflict(request, 9) == ProfileConflict(represented=8, profile_id=None)
    assert profile_conflict(request, 8) is None


def test_the_total_replaces_the_models_and_can_be_dropped():
    request = draft({**BASE, "travellers": 5})
    assert replace_travellers(request, 6).travellers == 6
    assert clear_travellers(request).travellers is None
    kept = clear_travellers(draft({**PARTIAL, "travellers": None})).profiles
    assert [profile.traveller_count for profile in kept] == [2]


def test_grounding_completes_a_partial_profile_from_the_total_in_the_text():
    text = "Pour 2 personnes du groupe de 5, départ après le 20 décembre."
    grounded = ground_draft(draft(PARTIAL), text, REF)
    assert grounded.travellers == 5
    assert [profile.traveller_count for profile in grounded.profiles] == [2, 3]


# --- the summary ---------------------------------------------------------------------------------------


def test_without_notes_the_summary_is_what_it_always_was():
    request = draft({**BASE, "travellers": 5})
    plain = render_request_summary(request)
    assert render_request_summary(request, notes=None) == plain
    assert render_request_summary(request, notes={}) == plain
    assert render_request_summary(request, notes={"travellers": "explicit"}) == plain
    assert "- voyageurs : 5\n" in plain


def test_a_derived_or_unconfirmed_total_is_said_in_the_summary():
    request = draft({**BASE, "travellers": 5})
    derived = render_request_summary(request, notes={"travellers": "derived"})
    unconfirmed = render_request_summary(request, notes={"travellers": "model_only"})
    assert "- voyageurs : 5 (déduit de votre demande)\n" in derived
    assert "- voyageurs : 5 (à vérifier)\n" in unconfirmed


def test_the_note_also_appears_in_the_summary_of_a_route_request():
    route = {**BASE, "origin": "Lyon", "trip_type": "one_way", "travellers": 4}
    summary = render_request_summary(draft(route), notes={"travellers": "derived"})
    assert "- voyageurs : 4 (déduit de votre demande)\n" in summary


# --- the real clarification loop ---------------------------------------------------------------------

ROUTE = {
    "origin": "Lyon",
    "destination": "Alger",
    "budget_per_person": "500",
    "profiles": [],
}
NO_COUNT = "Nous partons de Lyon pour Alger avec un budget de 500 € par personne."
ROUND_1 = "aller-retour"
ROUND_2 = "départ le 10 décembre, retour le 15 décembre"


class Scripted:
    """Extractor returning scripted drafts (a stand-in for the model)."""

    provider_name, model = "scripted", "scripted"

    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), 0

    def __call__(self, *args, **kwargs):  # used as the class the command instantiates
        return self

    async def extract(self, text, reference_date):
        self.calls += 1
        return draft(self.outputs.pop(0))


def loop(text, answers, extractor, *, source="llm", assume_yes=False):
    command = plan_trip._Command(
        io.StringIO("".join(f"{answer}\n" for answer in answers)),
        io.StringIO(),
        io.StringIO(),
        {},
        None,
        None,
        REF,
    )
    command.reference_date, command.source, command.assume_yes = REF, source, assume_yes
    return command.from_text(text, extractor), command


def stderr(command):
    return command.stderr.getvalue()


def test_a_total_the_text_states_is_never_asked_back_through_several_rounds():
    extractor = Scripted({**ROUTE, "travellers": 5})
    text = "Nous sommes 5. " + NO_COUNT
    result, command = loop(text, [ROUND_1, ROUND_2], extractor)
    assert isinstance(result, TravelRequestDraft), stderr(command)
    assert result.travellers == 5
    assert stderr(command).count("Précision ") == 2
    assert "Je n'ai pas trouvé" not in stderr(command)
    assert command.summary_notes == {}


def test_a_derived_total_stays_derived_through_the_rounds():
    extractor = Scripted({**ROUTE, "travellers": 5})
    text = "3 adultes et 2 enfants. " + NO_COUNT
    result, command = loop(text, [ROUND_1, ROUND_2], extractor)
    assert isinstance(result, TravelRequestDraft), stderr(command)
    assert "Je n'ai pas trouvé" not in stderr(command)
    assert command.summary_notes == {"travellers": "derived"}


def test_a_total_only_the_model_gave_is_asked_back_and_confirmed_with_o():
    extractor = Scripted({**ROUTE, "travellers": 5})
    result, command = loop(NO_COUNT, [ROUND_1, ROUND_2, "o"], extractor)
    assert isinstance(result, TravelRequestDraft), stderr(command)
    assert result.travellers == 5
    assert "Précision 3/3 : Je n'ai pas trouvé le nombre de voyageurs" in stderr(command)
    assert "(proposition : 5)" in stderr(command)
    assert command.summary_notes == {}  # the person said it


def test_the_person_corrects_the_proposed_total_with_a_number():
    extractor = Scripted({**ROUTE, "travellers": 5})
    result, command = loop(NO_COUNT, [ROUND_1, ROUND_2, "6"], extractor)
    assert isinstance(result, TravelRequestDraft), stderr(command)
    assert result.travellers == 6


def test_refusing_the_proposed_total_brings_back_the_plain_question():
    model = {**ROUTE, "trip_type": "round_trip", "travellers": 5}
    text = "Aller-retour de Lyon à Alger, 500 € par personne."
    result, command = loop(text, [ROUND_2, "non", "4 personnes"], Scripted(model))
    assert isinstance(result, TravelRequestDraft), stderr(command)
    assert result.travellers == 4
    assert "Précision 3/3 : Combien de personnes voyagent ?" in stderr(command)


def test_an_unintelligible_confirmation_uses_the_rounds_then_asks_for_the_total():
    extractor = Scripted({**ROUTE, "travellers": 5})
    answers = [ROUND_1, ROUND_2, "peut-être", "hmm"]  # the third round is the confirmation
    result, command = loop(NO_COUNT, answers, extractor)
    assert isinstance(result, dict), stderr(command)
    assert (result["status"], result["missing_fields"], result["rounds"]) == (
        "needs_clarification",
        ["travellers"],
        3,
    )
    assert stderr(command).count("Précision ") == 3  # the fourth answer is never read


def test_yes_mode_never_assumes_a_total_only_the_model_gave():
    extractor = Scripted({**ROUTE, "travellers": 5})
    result, command = loop(NO_COUNT, [ROUND_1, ROUND_2], extractor, assume_yes=True)
    assert isinstance(result, dict), stderr(command)
    assert (result["status"], result["missing_fields"]) == ("needs_clarification", ["travellers"])
    assert stderr(command).count("Précision ") == 2  # no confirmation question was asked


def test_the_end_of_the_input_leaves_a_model_total_unconfirmed():
    extractor = Scripted({**ROUTE, "travellers": 5})
    result, command = loop(NO_COUNT, [ROUND_1, ROUND_2], extractor)  # nothing left to read
    assert isinstance(result, dict), stderr(command)
    assert (result["status"], result["missing_fields"]) == ("needs_clarification", ["travellers"])
    assert result["rounds"] == 2


def test_a_recorded_draft_is_not_a_guess_so_nothing_is_asked_back():
    extractor = Scripted({**ROUTE, "travellers": 5})
    result, command = loop(NO_COUNT, [ROUND_1, ROUND_2], extractor, source="replay")
    assert isinstance(result, TravelRequestDraft), stderr(command)
    assert "Je n'ai pas trouvé" not in stderr(command)


def test_a_single_group_profile_does_not_hide_a_total_only_the_model_gave():
    group = [{"profile_id": "groupe", "traveller_count": 8}]
    model = {**ROUTE, "travellers": 8, "profiles": group}
    text = "Roughly 8 travellers, from Lyon to Alger, 500 € par personne."
    result, command = loop(text, [ROUND_1, ROUND_2, "o"], Scripted(model))
    assert isinstance(result, TravelRequestDraft), stderr(command)
    assert "(proposition : 8)" in stderr(command)  # asked back: the profile does not corroborate it
    assert command.summary_notes == {}  # the person said it


def test_a_partial_profile_is_completed_in_the_real_loop_and_keeps_its_constraint():
    model = {
        **ROUTE,
        "profiles": [{"profile_id": "p1", "traveller_count": 2, "direct_flight": "required"}],
    }
    text = "Pour 2 personnes du groupe de 5, vol direct. " + NO_COUNT
    result, command = loop(text, [ROUND_1, ROUND_2], Scripted(model))
    assert isinstance(result, TravelRequestDraft), stderr(command)
    assert result.travellers == 5
    first, rest = result.profiles
    assert (first.traveller_count, first.direct_flight) == (2, "required")
    assert (rest.traveller_count, rest.direct_flight) == (3, None)
    assert "Je n'ai pas trouvé" not in stderr(command)  # the total is written in the text


def test_a_profile_larger_than_the_stated_total_is_a_contradiction_that_is_asked_again():
    model = {**ROUTE, "profiles": [{"profile_id": "p1", "traveller_count": 5}]}
    text = "Nous sommes 3. " + NO_COUNT
    result, command = loop(text, ["5 personnes", ROUND_1, ROUND_2], Scripted(model))
    assert isinstance(result, TravelRequestDraft), stderr(command)
    assert "Contradiction : le profil « p1 » compte 5 personne(s), plus que les 3 annoncée(s)." in (
        stderr(command)
    )
    assert (result.travellers, [p.traveller_count for p in result.profiles]) == (5, [5])


def test_a_correction_that_the_profiles_contradict_is_asked_again():
    model = {
        **ROUTE,
        "trip_type": "round_trip",
        "departure_after": "2026-12-10",
        "departure_before": "2026-12-10",
        "return_after": "2026-12-15",
        "return_before": "2026-12-15",
        "travellers": 5,
        "profiles": [
            {"profile_id": "a", "traveller_count": 2},
            {"profile_id": "b", "traveller_count": 3},
        ],
    }
    text = "Aller-retour Lyon Alger, départ le 10 décembre, retour le 15 décembre, 500 € chacun."
    result, command = loop(text, ["6", "5"], Scripted(model))
    assert "Contradiction : les profils décrits comptent 5 personne(s), pas 6." in stderr(command)
    assert isinstance(result, TravelRequestDraft), stderr(command)
    assert result.travellers == 5


# --- the whole command, with --yes ------------------------------------------------------------------

DATE = ["--reference-date", "2026-11-19"]
TOKYO = {"destination": "Tokyo", "budget_per_person": "500"}


def command_run(monkeypatch, model, text, *extra):
    monkeypatch.setattr(plan_trip, "OllamaStructuredRequestExtractor", Scripted(model))
    out, err = io.StringIO(), io.StringIO()
    code = plan_trip.run(
        ["--prompt", text, *DATE, "--yes", "--json", *extra],
        stdin=io.StringIO(""),
        stdout=out,
        stderr=err,
        environ={},
    )
    return code, out.getvalue(), err.getvalue()


def test_yes_stops_on_a_total_the_text_does_not_say(monkeypatch):
    code, out, err = command_run(monkeypatch, {**TOKYO, "travellers": 8}, "Un voyage à Tokyo")
    document = json.loads(out)
    assert code == validate_status_document(document) == 2
    assert (document["status"], document["missing_fields"]) == (
        "needs_clarification",
        ["travellers"],
    )
    assert "Demande comprise" not in err  # nothing was validated, nothing was simulated


def test_yes_goes_on_when_the_text_corroborates_the_total_and_says_how(monkeypatch):
    model = {**TOKYO, "travellers": 8}
    code, _, err = command_run(monkeypatch, model, "Tokyo, 5 adultes et 3 enfants")
    assert code == 0, err
    assert "- voyageurs : 8 (déduit de votre demande)" in err


def test_yes_goes_on_without_a_note_when_the_total_is_written(monkeypatch):
    model = {**TOKYO, "travellers": 8}
    code, _, err = command_run(monkeypatch, model, "Nous sommes 8 pour Tokyo")
    assert code == 0, err
    assert "- voyageurs : 8\n" in err


def test_yes_stops_when_only_a_single_group_profile_corroborates_the_total(monkeypatch):
    group = [{"profile_id": "groupe", "traveller_count": 8}]
    model = {**TOKYO, "travellers": 8, "profiles": group}
    code, out, err = command_run(monkeypatch, model, "Tokyo, roughly 8 travellers")
    document = json.loads(out)
    assert code == validate_status_document(document) == 2
    assert (document["status"], document["missing_fields"]) == (
        "needs_clarification",
        ["travellers"],
    )
    assert "Demande comprise" not in err
