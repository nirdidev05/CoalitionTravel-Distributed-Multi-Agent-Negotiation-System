"""The safety layer of the head-count reader (final mission, phase 3): negative and adversarial tests.

Principles, in the order the mission states them:

* a false positive is worse than an abstention: a number that a text hedges, conditions, retracts,
  extends, restricts or contradicts is asked back, never guessed;
* the head count must be justified: a number the text does not say is ``model_only`` and is asked back;
* a number that counts something else (seats, rooms, flights, tickets) is not a traveller;
* an abstention must stay a question, not a wall: the same cues away from people keep the reading;
* ``--yes`` never accepts a head count the reader refuses to justify.

The sentences were written for this file from those principles, not from the reader's rules, and none
is a text of the blind batch (a development batch since the review of 2026-12-09). The cases that the
reader still gets wrong are listed as strict ``xfail`` tests: they document the limits and turn red
when a limit is lifted.
"""

import io
import json
from pathlib import Path

import plan_trip
import pytest
from coalition_travel.application.head_count import (
    _read_total,
    profile_sizes_written,
    read_total,
    travellers_provenance,
    written_counts,
)
from coalition_travel.application.request_contracts import TravelRequestDraft
from coalition_travel.infrastructure.presentation.json_renderer import validate_status_document
from head_count_corpus import READABLE

ROOT = Path(__file__).resolve().parents[1]
BASE = {"destination": "Tokyo", "budget_per_person": "500"}


def draft(**fields) -> TravelRequestDraft:
    return TravelRequestDraft.model_validate({**BASE, **fields})


def then(text: str, sentence: str) -> str:
    """The text followed by one more sentence (a full stop first, as a person would write it)."""
    return f"{text if text.rstrip()[-1] in '.!?' else text + '.'} {sentence}"


# --- 1. a cue next to people turns a reading into an abstention ----------------------------------
# (text, what the reader core says before the layer): the core DOES read a number here, so each case
# proves that the layer, not an older rule, makes the reader abstain.

HEDGES = [
    ("Nous sommes 4. Mon frère pourrait venir.", 4),
    ("Nous sommes 3 adultes. Ma mère viendra peut-être.", 3),
    ("On est 5. Il est possible que ma cousine vienne.", 5),
    ("Nous serons 2 adultes, plus éventuellement les deux enfants de ma voisine.", 2),
    ("Nous sommes 6, mais deux amis hésitent encore.", 6),
    ("Nous sommes 4 voyageurs. Notre fils doit confirmer.", 4),
    ("Nous sommes 5, mais il se peut que ma tante ne vienne pas.", 5),
    ("Nous sommes 4. Au cas où mon frère viendrait, prévoyez une place.", 4),
    ("Nous serons 4, à moins que ma sœur ne vienne.", 4),
    ("We are 4 people. My brother might come too.", 4),
    ("We are 3 adults. A friend may join us.", 3),
    ("There are 4 of us, perhaps 5 if Marie comes.", 4),
    ("We are 6. Two cousins are not sure yet.", 6),
]
CONDITIONS = [
    ("Nous serons 3 si mon frère vient.", 3),
    ("Nous partons à 4 si Paul obtient ses congés.", 4),
    ("We are 2, and 3 if my sister comes.", 2),
    ("Nous sommes 5 ; ce sera 6 si ma mère accepte.", 5),
]
RETRACTIONS = [
    ("Nous sommes 4. Non, 5.", 4),
    ("Nous sommes 4 ; je me suis trompé, nous sommes 5.", 4),
    ("We are 5. Scratch that, 4.", 5),
    ("Nous sommes 3. Correction : 4 personnes.", 3),
    ("Nous sommes 4, mais nous serons moins nombreux.", 4),
]
EXTENSIONS = [
    ("Nous sommes 4. Ma sœur nous rejoint plus tard.", 4),
    ("Ma femme et moi partons. Mon frère nous rejoindra là-bas.", 2),
    ("Nous sommes 2 adultes et 1 enfant ; une amie se joindra à nous.", 3),
    ("Nous sommes 3. Ma mère viendra aussi.", 3),
    ("Group of 4 plus a guide.", 4),
    ("Nous sommes 4 plus un chauffeur.", 4),
]
EXCLUSIONS = [
    ("Nous sommes 5. Mon mari ne vient pas.", 5),
    ("Nous sommes 4. Ma fille reste à la maison.", 4),
    ("Nous sommes 3 ; mon fils reste à l'école.", 3),
    ("Nous sommes 4 voyageurs. Ma femme ne vient pas.", 4),
    ("We are 4. My brother can't come.", 4),
    ("We are 3. My daughter is not travelling.", 3),
    ("Nous sommes 3 adultes et 1 enfant, mais l'un d'eux reste à la maison.", 4),
]
RESTRICTIONS = [
    ("Nous sommes 5, mais seuls 3 prendront l'avion.", 5),
    ("Nous sommes 2 sur les 6 de la liste.", 2),
    ("Pour 4 personnes, ou 5 si possible.", 4),
    ("Nous sommes 4 (5 avec mon frère).", 4),
    ("We are 2 of the 6 on the list.", 2),
]
AUTHOR_OUTSIDE = [
    ("Je pars avec 2 adultes et 1 enfant.", 3),
    ("I am travelling with 2 adults and 1 child.", 3),
]
OTHER_COUNTS = [
    ("Pour 2 personnes. 3 billets.", 2),
]
CONTRADICTIONS = [
    ("Nous sommes 5 : 3 adultes et 1 enfant.", 5),
    ("3 adultes et 2 enfants, soit 4 personnes.", 4),
    ("Nous sommes 2 adultes et 2 enfants, soit 5 personnes.", 5),
    ("Ma femme et moi, nous sommes 3.", 3),
    ("Mes parents, mon frère et moi, soit 5 personnes.", 5),
]
ALONE_AND_WITH = [
    ("Je voyage seul avec Marie.", 1),
]
LAYER_CASES = (
    HEDGES
    + CONDITIONS
    + RETRACTIONS
    + EXTENSIONS
    + EXCLUSIONS
    + RESTRICTIONS
    + AUTHOR_OUTSIDE
    + OTHER_COUNTS
    + CONTRADICTIONS
    + ALONE_AND_WITH
)


@pytest.mark.parametrize(("text", "core"), LAYER_CASES)
def test_a_cue_that_makes_the_count_unreliable_is_a_question_never_a_number(text, core):
    reading = read_total(text)
    assert reading.value is None, f"{text!r} was read as {reading}"
    if _read_total(text, answer=False).value is not None:
        assert reading.ambiguous  # the core had a number: a question is justified


def test_most_of_these_cases_are_read_by_the_core_so_the_layer_is_what_abstains():
    """Non-vacuity: without the safety layer the reader would have said a number here."""
    read_by_core = [text for text, _ in LAYER_CASES if _read_total(text, answer=False).value]
    assert len(read_by_core) >= 0.7 * len(LAYER_CASES), len(read_by_core)


@pytest.mark.parametrize(
    "text",
    [
        "Nous sommes 4. Mon frère pourrait venir.",
        "Nous sommes 5. Mon mari ne vient pas.",
        "Nous sommes 4. Ma sœur nous rejoint plus tard.",
    ],
)
def test_the_answer_to_the_question_follows_the_same_cues(text):
    assert read_total(text, answer=True).value is None


# --- 2. the same cues away from people keep the reading (an abstention is a question, not a wall) ---

FAMILIES = (
    "Nous sommes 7 personnes en deux familles : la première compte 1 adulte et 3 enfants, "
    "la deuxième compte 1 adulte et 2 enfants."
)
KEPT = [
    ("Nous sommes 4. On part peut-être en mars.", 4),
    ("Nous sommes 4, peut-être un vol direct si possible.", 4),
    ("Peut-être 3 jours de séjour. Nous sommes 2.", 2),
    ("Nous sommes 3 adultes. Un seul sens, pas de retour.", 3),
    ("Correction : le direct n'est pas nécessaire. Nous sommes 7.", 7),
    (
        "Nous sommes 6. Latest arrival 30 August, except for 4 people who must be there on the 28th.",
        6,
    ),
    ("Nous sommes 4 ; tout sauf Orvalis et Northstar.", 4),
    ("J'ai déjà voyagé avec Veltrane. Nous sommes 3.", 3),
    ("Nous sommes 5. Si possible un vol direct.", 5),
    ("We are 5. Direct if you can.", 5),
    ("Nous sommes 4 et nous voulons rejoindre Alger.", 4),
    ("Nous sommes 3. Il y a 3 places libres dans la voiture.", 3),
    ("Je ne voyage pas en juin ; ma femme et moi partons en juillet.", 2),
    ("Je voyage seul, mais avec un chien.", 1),
    ("Pour 4 personnes : 2 billets adultes et 2 billets enfants.", 4),
    ("Nous sommes 6, dont 3 adultes et 2 enfants.", 6),
    (FAMILIES, 7),
    ("Nous sommes 4 amis, départ le 3 mars ou le 4 mars, budget 300 € chacun.", 4),
    ("Ma soeur et moi partons à Rome. J'aimerais un vol direct, peut-être le matin.", 2),
]


@pytest.mark.parametrize(("text", "total"), KEPT)
def test_a_cue_away_from_the_people_keeps_the_reading(text, total):
    assert read_total(text).value == total, text


NEUTRAL = [
    "Je souhaite un vol direct.",
    "Budget : 300 € par personne.",
    "Départ de Lyon, retour de préférence le dimanche.",
    "On part peut-être en mars.",
    "Un vol le matin si possible.",
    "Bagage en soute pour tout le monde.",
]


@pytest.mark.parametrize("neutral", NEUTRAL)
def test_a_neutral_sentence_never_removes_a_reading(neutral):
    """Metamorphic, recall side: adding a sentence about something else keeps every reading."""
    readable = [(t, v) for t, v in READABLE if v is not None and read_total(t).value == v]
    lost = [(t, neutral) for t, v in readable if read_total(then(t, neutral)).value != v]
    assert readable and lost == []


UNCERTAIN_PERSON = [
    "Mon frère pourrait venir.",
    "Ma sœur nous rejoindra plus tard.",
    "Si ma mère vient, nous serons un de plus.",
    "Paul viendra peut-être.",
    "My cousin might come too.",
    "A friend may join us.",
]


@pytest.mark.parametrize("sentence", UNCERTAIN_PERSON)
def test_a_sentence_that_may_add_a_traveller_removes_every_reading(sentence):
    """Metamorphic, safety side: whatever the text said, a possible extra traveller is a question."""
    readable = [(t, v) for t, v in READABLE if v is not None and read_total(t).value == v]
    kept = [(t, sentence) for t, _ in readable if read_total(then(t, sentence)).value is not None]
    assert readable and kept == []


# --- 3. a number that counts something else is not a traveller ------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "There are 3 seats left on that flight.",
        "There are 2 flights on Monday.",
        "Nous voulons 2 chambres et 3 valises.",
        "Il y a 3 escales sur ce trajet.",
        "Nous sommes 3 jours à Rome.",
        "Nous voyageons à 2 heures du matin.",
    ],
)
def test_a_number_that_counts_something_else_is_not_the_head_count(text):
    assert read_total(text).value is None


def test_sizes_written_for_rooms_luggage_seats_or_flights_do_not_corroborate_profiles():
    profiles = [
        {"profile_id": "a", "traveller_count": 2},
        {"profile_id": "b", "traveller_count": 3},
    ]
    request = draft(travellers=5, profiles=profiles)
    for text in (
        "Tokyo : 2 chambres, 3 valises.",
        "Tokyo, 2 vols et 3 escales.",
        "Tokyo, 2 sièges et 3 billets.",
        "Tokyo, 2 rooms and 3 suitcases.",
    ):
        assert not written_counts(text)[2] and not profile_sizes_written(request, text), text
        assert travellers_provenance(request, text) == "model_only"


# --- 4. vocabulary and ligatures ---------------------------------------------------------------------


def test_a_ligature_does_not_hide_a_person():
    # the sister was invisible (the lexicon spells "soeur"): "mon frère et moi" was the whole group
    assert read_total("Ma sœur, mon frère et moi prenons le même vol.").value is None
    assert read_total("Ma soeur, mon frère et moi prenons le même vol.").value is None


@pytest.mark.parametrize(
    "text", ["Ma sœur et moi partons à Rome.", "Ma soeur et moi partons à Rome."]
)
def test_an_idiom_is_read_with_or_without_the_ligature(text):
    assert (read_total(text).value, read_total(text).source) == (2, "derived")


def test_a_very_young_traveller_is_a_traveller():
    assert (read_total("Nous sommes 2 adultes et un nourrisson.").value) == 3
    assert read_total("Two adults, one child and one infant will fly.").value == 4
    # the age clause breaks the sum: the reader asks instead of dropping the infant
    text = "Two adults, one child aged 4, and one infant under two will all be on the flight."
    assert read_total(text).value is None


@pytest.mark.parametrize(
    "text",
    [
        "2 adultes et 1 enfant avec leur nounou.",
        "Group of 3 adults plus their nanny.",
        "Nous sommes 2 adultes et 1 enfant, et un retraité.",
        "Ma femme et moi partons avec notre guide.",
    ],
)
def test_a_person_of_the_lexicon_that_a_sum_leaves_out_makes_it_a_question(text):
    assert read_total(text).value is None


# --- 5. what the text says versus what the model says: provenance ------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Nous sommes 4. Mon frère pourrait venir.",
        "Nous sommes 4. Ma sœur nous rejoint plus tard.",
        "Nous sommes 4. Non, 5.",
        "Je pars avec 2 adultes et 1 enfant.",
    ],
)
def test_a_total_the_reader_refuses_is_the_models_alone_and_is_asked_back(text):
    model = 4 if "4" in text.split(".")[0] else 3
    assert travellers_provenance(draft(travellers=model), text) == "model_only"


def test_the_same_total_without_the_cue_is_justified_by_the_text():
    assert travellers_provenance(draft(travellers=4), "Nous sommes 4.") == "explicit"
    assert travellers_provenance(draft(travellers=3), "2 adultes et 1 enfant.") == "derived"


# --- 6. the whole command: --yes never accepts a head count the reader refuses ----------------------


class Scripted:
    provider_name, model = "scripted", "scripted"

    def __init__(self, *outputs):
        self.outputs, self.calls = list(outputs), 0

    def __call__(self, *args, **kwargs):
        return self

    async def extract(self, text, reference_date):
        self.calls += 1
        return TravelRequestDraft.model_validate(self.outputs.pop(0))


def command_run(monkeypatch, model, text):
    monkeypatch.setattr(plan_trip, "OllamaStructuredRequestExtractor", Scripted(model))
    out, err = io.StringIO(), io.StringIO()
    code = plan_trip.run(
        ["--prompt", text, "--reference-date", "2026-11-19", "--yes", "--json"],
        stdin=io.StringIO(""),
        stdout=out,
        stderr=err,
        environ={},
    )
    return code, out.getvalue(), err.getvalue()


@pytest.mark.parametrize(
    "text",
    [
        "Tokyo. Nous sommes 4. Mon frère pourrait venir.",
        "Tokyo. Nous sommes 4. Ma sœur nous rejoint plus tard.",
        "Tokyo. Nous sommes 4 ; ma femme ne vient pas.",
        "Tokyo. Nous serons 4 si mon frère vient.",
    ],
)
def test_yes_stops_on_a_total_that_the_text_hedges_extends_excludes_or_conditions(
    monkeypatch, text
):
    code, out, err = command_run(monkeypatch, {**BASE, "travellers": 4}, text)
    document = json.loads(out)
    assert code == validate_status_document(document) == 2, err
    assert document["status"] == "needs_clarification"
    assert document["missing_fields"] == ["travellers"]
    assert "Demande comprise" not in err  # nothing was validated, nothing was simulated


def test_yes_goes_on_when_nothing_in_the_text_puts_the_total_in_doubt(monkeypatch):
    code, _, err = command_run(monkeypatch, {**BASE, "travellers": 4}, "Tokyo. Nous sommes 4.")
    assert code == 0, err


# --- 7. known limits: the reader still reads a number here (strict xfail: red when lifted) -----------

KNOWN_LIMITS = [
    ("Ma femme et moi partons avec Paul.", "a person that is only named is invisible"),
    ("Ma femme et moi, et Paul aussi.", "a first name is not in any lexicon"),
    ("My husband and I and Anna.", "a first name is not in any lexicon"),
    ("Nous sommes 4 : ma femme, mes trois enfants et moi.", "an enumeration is not summed"),
    ("Nous sommes 3, sauf Paul.", "an exception naming one person, as a supplier would be"),
]


@pytest.mark.parametrize(("text", "why"), KNOWN_LIMITS)
@pytest.mark.xfail(strict=True, reason="known limit of the closed lexicons")
def test_known_limit_the_reader_should_ask_here(text, why):
    assert read_total(text).value is None
