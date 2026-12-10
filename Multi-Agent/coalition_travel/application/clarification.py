"""Stateful clarification: deterministic reading of closed answers and draft merging.

Diagnosed defects of the stateless loop (clarification audit, 2026-12-04):

- every round re-extracted the whole accumulated text, so facts were lost between rounds;
- the model put an explicit traveller count into an invented profile and left
  ``travellers`` empty, so the question came back forever;
- the model invented ``departure_after`` = reference date when the text gave no date;
- a schema-invalid extraction during a round aborted the command and lost the state.

Rules of this module:

1. **Grounding.** A value is only *removed* from the model's draft when the text gives
   no basis for it (no date mention at all, no trip-type wording at all). Nothing is
   invented here: the field is then asked to the person.
2. **Deterministic answers.** Closed answers (a count, a date, a budget, a trip type)
   are read with fixed rules. The LLM is only a fallback.
3. **Merge without overwrite.** A round may fill an empty field; it never changes a
   field that already has a value.

Pure standard-library code; no LLM, no I/O.
"""

import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation

from coalition_travel.application.request_contracts import TravelRequestDraft

_MONTHS = {
    "janvier": 1, "janv": 1, "january": 1, "jan": 1,
    "fevrier": 2, "fevr": 2, "fev": 2, "february": 2, "feb": 2,
    "mars": 3, "march": 3, "mar": 3,
    "avril": 4, "avr": 4, "april": 4, "apr": 4,
    "mai": 5, "may": 5,
    "juin": 6, "june": 6, "jun": 6,
    "juillet": 7, "juil": 7, "july": 7, "jul": 7,
    "aout": 8, "august": 8, "aug": 8,
    "septembre": 9, "sept": 9, "september": 9, "sep": 9,
    "octobre": 10, "oct": 10, "october": 10,
    "novembre": 11, "nov": 11, "november": 11,
    "decembre": 12, "dec": 12, "december": 12,
}  # fmt: skip
_NUMBER_WORDS = {
    "un": 1, "une": 1, "one": 1, "deux": 2, "two": 2, "trois": 3, "three": 3,
    "quatre": 4, "four": 4, "cinq": 5, "five": 5, "six": 6, "sept": 7, "seven": 7,
    "huit": 8, "eight": 8, "neuf": 9, "nine": 9, "dix": 10, "ten": 10, "onze": 11,
    "douze": 12, "treize": 13, "quatorze": 14, "quinze": 15, "seize": 16,
    "dix-sept": 17, "dix-huit": 18, "dix-neuf": 19, "vingt": 20,
}  # fmt: skip
_PERSON_WORDS = r"(?:personnes?|pers\.?|voyageurs?|voyageuses?|adultes?|gens|people|persons?|travell?ers?|adults?)"
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_NUMERIC = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b")
_WRITTEN = re.compile(rf"\b(\d{{1,2}})(?:er)?\s*({_MONTH_RE})\.?(?:\s+(\d{{4}}))?\b")
_RELATIVE_DATE = re.compile(
    r"\b(?:demain|aujourd|apres-demain|semaine|week-?end|mois|lundi|mardi|mercredi|jeudi"
    r"|vendredi|samedi|dimanche|noel|paques|vacances|tomorrow|today|week|month)\b"
)
# Phrasings of the dataset's trip-type banks (finetuning/ftbuild/banks.py) that the first lists missed.
# Each is anchored on a subject or on the end of the clause, so that an ordinary expression does not
# read as a trip type: "ça revient à 300 €", "on rentre dans le budget", "je ne reviens pas avant le 12"
# (a return window), "no return before 2027-08-14", "a single trip to Rome" must not match them.
_ROUND_TRIP = re.compile(
    r"aller[- ]?retour|\ba/r\b|\bretour|\brevenir|\brentrer|\breviens|\breviendr"
    r"|round[- ]?trip|\breturn|\bcome back|\bback\b"
    r"|\b(?:nous|on|je|vous) rentr(?:e|ons|ez|era|erons|erez|erai)\b"
    r"(?!\s+dans\s+(?:le|la|les|l|notre|votre|nos|mon|ma|mes|ce|cette)\b)"
    r"|\b(?:on|nous|vous) (?:revient|revenons|revenez)\b(?!\s+(?:vers|sur|a)\b)"
    r"|\bout and back\b"
)
_ONE_WAY = re.compile(
    r"aller simple|sans retour|\bone[- ]?way\b|\bsimple\b|\baller seulement"
    r"|\bun seul sens\b|\b(?:seulement|uniquement) l aller\b|\baller (?:uniquement|unique)\b"
    r"|\bpas besoin (?:de|du) retour\b"
    r"|\b(?:je|nous|on|ils|elles) ne (?:reviens|revient|revenons|reviennent|reviendr\w+) pas"
    r"\s*(?:[.!;,:]|$)"
    r"|\bno return (?:needed|necessary|required|wanted)\b|\boutbound only\b|\bjust the outbound\b"
    r"|\bsingle trip\s*(?:[.!;,]|$)|\bnot coming back\s*(?:[.!;,]|$)"
    r"|\b(?:don t|do not|dont) need a return\b"
)
# "Séjour du 17 au 21 décembre", "Vacances du X au Y": a range introduced by a stay word, and not by a
# departure word ("voyage : départ du 3 au 5 mars" is a departure window). The match stops at the
# connector (du...au, from...to, entre...et, between...and): the date that follows it is the return.
_STAY_RANGE = re.compile(
    r"\b(?:sejour|vacances|voyage|trip|holiday|vacation|stay)\b"
    r"(?:(?!\b(?:depart\w*|part(?:ir|ons|ez|ent|s)?|leave|leaving|decoll\w*)\b)[^.;!?\n]){0,25}?"
    r"(?:\bdu\b[^.;!?\n]{0,40}?\bau\b|\bfrom\b[^.;!?\n]{0,40}?\bto\b"
    r"|\bentre\b[^.;!?\n]{0,40}?\bet\b|\bbetween\b[^.;!?\n]{0,40}?\band\b)"
)
_STAY_FILLER = re.compile(
    r"[a-z ]{0,20}"
)  # "le", "vendredi": the words between the connector and the date
_DEPARTURE_WINDOW = ("departure_after", "departure_before")
_RETURN_WINDOW = ("return_after", "return_before")
_DATE_FIELDS = ("departure_after", "departure_before", "return_after", "return_before",
                "arrival_before")  # fmt: skip


def normalise(text: str) -> str:
    """Lower case, without accents, apostrophes as spaces."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    return plain.replace("’", " ").replace("'", " ")


# --- reading closed answers -----------------------------------------------------------------


def _year_for(month: int, day: int, reference_date: date) -> int:
    """Next occurrence of day/month on or after the reference date."""
    for year in (reference_date.year, reference_date.year + 1):
        try:
            if date(year, month, day) >= reference_date:
                return year
        except ValueError:
            continue
    return reference_date.year + 1


def _make(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _dated(text: str, reference_date: date) -> list[tuple[int, date]]:
    """Explicit calendar dates of the text, each with the position where it starts, in order."""
    plain = normalise(text)
    found: list[tuple[int, date]] = []
    taken: list[range] = []

    def add(match, value):
        if value is None:
            return
        span = range(*match.span())
        if any(set(span) & set(other) for other in taken):
            return
        taken.append(span)
        found.append((match.start(), value))

    for match in _ISO.finditer(plain):
        add(match, _make(*(int(group) for group in match.groups())))
    for match in _WRITTEN.finditer(plain):
        day, month = int(match.group(1)), _MONTHS[match.group(2)]
        year = int(match.group(3)) if match.group(3) else _year_for(month, day, reference_date)
        add(match, _make(year, month, day))
    for match in _NUMERIC.finditer(plain):
        day, month = int(match.group(1)), int(match.group(2))
        if match.group(3):
            year = int(match.group(3))
            year = year + 2000 if year < 100 else year
        else:
            year = _year_for(month, day, reference_date)
        add(match, _make(year, month, day))
    return sorted(found, key=lambda item: item[0])


def find_dates(text: str, reference_date: date) -> list[date]:
    """Explicit calendar dates of the text, in order of appearance."""
    return [value for _, value in _dated(text, reference_date)]


def mentions_a_date(text: str, reference_date: date) -> bool:
    plain = normalise(text)
    return bool(find_dates(text, reference_date) or _RELATIVE_DATE.search(plain)) or bool(
        re.search(rf"\b(?:{_MONTH_RE})\b", plain)
    )


def find_trip_type(text: str) -> str | None:
    plain = normalise(text)
    if _ONE_WAY.search(plain):
        return "one_way"
    if _ROUND_TRIP.search(plain):
        return "round_trip"
    return None


def _stay_end_dates(text: str, reference_date: date) -> set[date]:
    """The end date of each stay range of the text ("séjour du 17 au 21 décembre" gives the 21st).

    The end is the first date after the connector of the range, with at most a few words between them
    ("le", "vendredi"). It is never the last date of a window: a later date in the same sentence, a
    meeting for instance, is not the end of the stay.
    """
    plain = normalise(text)
    dated = _dated(plain, reference_date)
    ends = set()
    for match in _STAY_RANGE.finditer(plain):
        following = next(((start, day) for start, day in dated if start >= match.end()), None)
        if following and _STAY_FILLER.fullmatch(plain[match.end() : following[0]]):
            ends.add(following[1])
    return ends


def _states_trip_type(draft: TravelRequestDraft, text: str, reference_date: date) -> bool:
    """True when the text gives a basis for the trip type the model returned.

    A cue of the text (``find_trip_type``) is a basis only if it says what the model says. A cue that
    says the opposite ("un seul sens" with a ``round_trip``) is a contradiction: the value is removed
    and the person is asked, the model's is never kept.

    Without a cue, a ``round_trip`` is supported by a stated return date, the end of a stay range
    ("Séjour du 17 au 21 décembre"; rule R1 of the annotation guide). A date that is merely written in
    the text (a departure, a meeting) does not make a return. A one-way trip with a return date is a
    conflict that the person is asked about, never settled here.
    """
    cue = find_trip_type(text)
    if cue is not None:
        return cue == draft.trip_type
    if draft.trip_type != "round_trip":
        return False
    ends = _stay_end_dates(text, reference_date)
    return any(day in ends for day in (draft.return_after, draft.return_before) if day)


def _count(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    return _NUMBER_WORDS.get(token)


_COUNT_TOKEN = r"(\d{1,2}|" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + ")"


def find_travellers(text: str, *, bare_number_allowed: bool = False) -> int | None:
    """The TOTAL head count a text states ("nous sommes 3", "3 adultes et 2 enfants", "2 couples").

    Conservative (see ``head_count``): the size of a subgroup is never returned as the total, and
    competing or vague counts return None. With ``bare_number_allowed`` (the only numeric question
    of the round), a lone number such as "2" or "deux" is also accepted. Values outside 1..20 are
    ignored.
    """
    from coalition_travel.application.head_count import read_total  # head_count imports this module

    return read_total(text, answer=bare_number_allowed).value


def find_budget(text: str, *, bare_number_allowed: bool = False) -> Decimal | None:
    plain = normalise(text)
    match = re.search(r"(\d[\d ]*(?:[.,]\d{1,2})?)\s*(?:€|eur\b|euros?\b)", plain)
    if match is None and bare_number_allowed:
        match = re.fullmatch(r"\s*(\d[\d ]*(?:[.,]\d{1,2})?)\s*\.?\s*", plain)
    if match is None:
        return None
    try:
        value = Decimal(match.group(1).replace(" ", "").replace(",", "."))
    except InvalidOperation:
        return None
    return value if value > 0 else None


def _without_dates(text: str) -> str:
    plain = normalise(text)
    for pattern in (_ISO, _WRITTEN, _NUMERIC):
        plain = pattern.sub(" ", plain)
    return plain


def read_answer(answer: str, missing: tuple[str, ...], reference_date: date) -> dict:
    """Values that the answer states explicitly for the missing fields; may be empty."""
    values: dict = {}
    numeric = [name for name in missing if name in ("travellers", "budget_per_person")]
    undated = _without_dates(answer)
    if "travellers" in missing:
        count = find_travellers(undated, bare_number_allowed=numeric == ["travellers"])
        if count is not None:
            values["travellers"] = count
    if "budget_per_person" in missing:
        budget = find_budget(undated, bare_number_allowed=numeric == ["budget_per_person"])
        if budget is not None:
            values["budget_per_person"] = budget
    if "trip_type" in missing:
        trip_type = find_trip_type(answer)
        if trip_type is not None:
            values["trip_type"] = trip_type
    values.update(_read_windows(answer, missing, reference_date))
    return values


def _read_windows(answer: str, missing: tuple[str, ...], reference_date: date) -> dict:
    dates = find_dates(answer, reference_date)
    if not dates:
        return {}
    groups = [
        [name for name in window if name in missing]
        for window in (_DEPARTURE_WINDOW, _RETURN_WINDOW)
    ]
    groups = [group for group in groups if group]
    if not groups:
        return {}
    if len(dates) == len(groups):  # one exact date per asked window
        return {name: value for group, value in zip(groups, dates) for name in group}
    fields = [name for group in groups for name in group]
    if len(dates) == len(fields):  # one date per asked bound, in question order
        return dict(zip(fields, dates))
    return {}


# --- grounding and merging --------------------------------------------------------------------


def _set(draft: TravelRequestDraft, values: dict, profile_values: dict | None = None):
    data = draft.model_dump(mode="python")
    data.update(values)
    if profile_values is not None:
        data["profiles"] = [profile | profile_values for profile in data["profiles"]]
    return TravelRequestDraft.model_validate(data)


def ground_draft(draft: TravelRequestDraft, text: str, reference_date: date):
    """Remove values the text gives no basis for, and add an explicit head count.

    Returns the grounded draft. Only route (v2) facts are grounded, so v1 requests keep
    the unchanged I3 behaviour.
    """
    from coalition_travel.application.request_contracts import is_route_request

    if is_route_request(draft):
        cleared = {}
        if not mentions_a_date(text, reference_date):
            cleared.update({name: None for name in _DATE_FIELDS})
        if draft.trip_type is not None and not _states_trip_type(draft, text, reference_date):
            cleared["trip_type"] = None
        if cleared:
            draft = _set(draft, cleared, {name: None for name in _DATE_FIELDS if name in cleared})
    if draft.travellers is None:
        count = find_travellers(_without_dates(text))
        if count is not None:
            draft = fill_travellers(draft, count)
    if draft.indicative_budget_per_person is not None and not _states_amount(
        text, draft.indicative_budget_per_person
    ):
        draft = _set(draft, {"indicative_budget_per_person": None})
    return draft


def _states_amount(text: str, amount: Decimal) -> bool:
    """True when the text writes this amount: the model may not invent a number."""
    for match in re.finditer(r"\d[\d ]*(?:[.,]\d{1,2})?", normalise(text)):
        try:
            if Decimal(match.group(0).replace(" ", "").replace(",", ".")) == amount:
                return True
        except InvalidOperation:
            continue
    return False


def _remaining_profile_id(draft: TravelRequestDraft) -> str:
    taken = {profile.profile_id for profile in draft.profiles}
    name, number = "autres", 1
    while name in taken:
        number += 1
        name = f"autres-{number}"
    return name


def fill_travellers(draft: TravelRequestDraft, count: int) -> TravelRequestDraft:
    """Set ``travellers`` without contradicting the profiles, and without overwriting them.

    A profile is a subgroup: neither its size nor its constraints are replaced by the head count.

    - no profile, or profiles that already add up to ``count``: the field is set;
    - ONE profile smaller than ``count``: it is kept as it is and a profile for the other
      travellers is added (no constraint of its own: the request-level values apply to them);
    - ONE profile larger than ``count``, or several profiles that do not add up to it: nothing is
      forced, the field stays empty and the person is asked again (``head_count.profile_conflict``).
    """
    if draft.profiles:
        represented = sum(profile.traveller_count for profile in draft.profiles)
        if represented != count:
            if len(draft.profiles) != 1 or represented > count:
                return draft
            data = draft.model_dump(mode="python")
            data["travellers"] = count
            data["profiles"].append(
                {"profile_id": _remaining_profile_id(draft), "traveller_count": count - represented}
            )
            return TravelRequestDraft.model_validate(data)
    return _set(draft, {"travellers": count})


def replace_travellers(draft: TravelRequestDraft, count: int) -> TravelRequestDraft:
    """The person gave or corrected the total: it replaces the model's, under the same profile rules."""
    return fill_travellers(_set(draft, {"travellers": None}), count)


def clear_travellers(draft: TravelRequestDraft) -> TravelRequestDraft:
    """The person refused the proposed total: it is asked again (the profiles are kept)."""
    return _set(draft, {"travellers": None})


def merge_missing(draft: TravelRequestDraft, values: dict) -> TravelRequestDraft:
    """Fill empty fields only; an existing value is never overwritten."""
    updates = {
        name: value
        for name, value in values.items()
        if value is not None and getattr(draft, name) is None
    }
    if "travellers" in updates:
        draft = fill_travellers(draft, updates.pop("travellers"))
    if not updates:
        return draft
    try:
        return _set(draft, updates)
    except ValueError:  # pydantic.ValidationError: the merged draft would be invalid
        return draft


def merge_extraction(draft: TravelRequestDraft, extracted: TravelRequestDraft, fields):
    """Take the listed fields from a fallback LLM extraction, when still empty."""
    return merge_missing(draft, {name: getattr(extracted, name) for name in fields})
