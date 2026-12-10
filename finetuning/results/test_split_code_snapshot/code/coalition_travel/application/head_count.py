"""Head count (``travellers``): what a text says about it, and where a value comes from.

Audit of 2026-12-08. The first reader (``find_travellers``) took the first "N <people word>" it met,
so it returned the size of a subgroup as the total ("Pour 2 personnes du groupe de 5" -> 2,
"3 adultes et 2 enfants" -> 3), and nothing recorded whether a total came from the text or from the
model. This module reads the text conservatively and classifies the origin of a total. It is pure
standard-library code: no model, no I/O.

Rules of the reader, in priority order. It returns a number only when the text leaves no competing
reading, and ``None`` otherwise (the application then asks). It never takes the size of a subgroup
for the total.

R1. An explicit marker of a total ("nous sommes 5", "au total 5 voyageurs", "groupe de 5",
    "5 personnes dont 2 enfants", "pour 2 personnes du groupe de 5") -> ``explicit``.
R2. A closed sum of described groups ("3 adultes et 2 enfants", "2 couples et 1 enfant") ->
    ``derived``; "N couples" counts 2N (N up to 10).
R3. A phrase of the closed idiom table ("ma femme et moi", "deux couples") or of the closed solo
    table -> ``derived``. If the text names anybody else, the idiom is only a part of the group:
    nothing is returned ("mon frère, ma femme et moi", "un couple et leurs enfants").
R4. A counting sentence on its own ("5 voyageurs.", "Voyage pour 5 personnes") -> ``explicit``.
    In an answer to the head-count question, a bare number or a lone group count is also accepted.
R5. Anything else returns nothing: competing values, a subgroup cue ("sauf", "d'entre nous"), a
    correction ("non pardon"), an addition ("plus 2 enfants"), a vague count ("environ", "2 ou 3").

The origin of a total held by a draft is one of ``explicit`` / ``derived`` (the text corroborates
it) or ``model_only`` (the model gave it and the text does not say it): a ``model_only`` total is
asked back to the person, never treated as confirmed. The closed tables below are the ones of the
fine-tuning dataset (``finetuning/ftbuild/banks.py``): ``tests/test_head_count.py`` checks that they
stay equal.
"""

import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from coalition_travel.application.clarification import (
    _COUNT_TOKEN,
    _count,
    _without_dates,
    normalise,
)
from coalition_travel.application.request_contracts import TravelRequestDraft

Source = Literal["explicit", "derived"]
Provenance = Literal["explicit", "derived", "model_only"]

MAX_COUPLES = 10  # "N couples" counts 2N up to this N (a total never exceeds 20)

# --- the closed tables (equal to the dataset's, see the module docstring) -----------------------

IDIOMS_FR = {
    2: ("ma femme et moi", "mon mari et moi", "ma copine et moi", "mon compagnon et moi",
        "ma sœur et moi", "mon frère et moi", "un couple", "nous deux", "mon père et moi",
        "ma mère et moi", "mon meilleur ami et moi", "ma collègue et moi", "mon fils et moi",
        "ma fille et moi"),
    3: ("mes deux parents et moi", "mes deux frères et moi", "un trio d'amis",
        "ma femme, mon fils et moi", "mon mari, notre fille et moi", "deux amis et moi",
        "mes deux collègues et moi", "mes parents et moi"),
    4: ("ma femme, nos deux enfants et moi", "deux couples", "une famille de quatre",
        "mes parents, ma sœur et moi", "mon mari, nos deux filles et moi", "trois amis et moi",
        "mes parents, mon frère et moi"),
    5: ("moi, mon mari et nos trois enfants", "quatre amis et moi", "une famille de cinq",
        "mes parents, mes deux sœurs et moi", "ma femme, nos trois enfants et moi"),
    6: ("trois couples", "cinq amis et moi", "une famille de six",
        "mes parents, mes trois frères et moi", "ma femme, nos quatre enfants et moi"),
    8: ("quatre couples", "sept amis et moi", "ma femme, nos six enfants et moi",
        "mes parents, mes cinq frères et sœurs et moi"),
}  # fmt: skip
IDIOMS_EN = {
    2: ("me and my wife", "my husband and I", "a couple", "the two of us", "my sister and I",
        "my brother and I", "my mother and I", "my best friend and I"),
    3: ("my parents and I", "me and two friends", "a family of three", "my wife, our son and I"),
    4: ("a family of four", "two couples", "my wife, our two kids and me", "three friends and me"),
    5: ("my husband, our three kids and I", "four friends and me", "a family of five"),
    6: ("three couples", "five friends and me", "a family of six"),
}  # fmt: skip
SOLO_PHRASES = (
    "Je voyage seul", "Je voyage seule", "Une seule personne", "Juste moi", "1 voyageur",
    "Pour une personne", "Je pars tout seul", "Voyage en solo", "Un seul voyageur",
    "Pour moi uniquement",
    "Just me", "One traveller", "I'm travelling alone", "A solo trip", "For one person",
    "Solo traveller", "Only myself", "Single passenger", "It's only me", "One passenger",
)  # fmt: skip


def _table() -> dict[str, int]:
    table = {}
    for source in (IDIOMS_FR, IDIOMS_EN):
        for value, phrases in source.items():
            for phrase in phrases:
                table[normalise(phrase)] = value
    return table


_IDIOMS = _table()
_SOLO = tuple(normalise(phrase) for phrase in SOLO_PHRASES)

# --- vocabulary (accents are stripped by ``normalise``) -----------------------------------------

_N = _COUNT_TOKEN  # one capturing group: digits or a number word
_PERSON = (
    r"(?:personnes?|pers\.?|voyageurs?|voyageuses?|gens|people|persons?|travell?ers?|passagers?|"
    r"passengers?|membres|members|eleves|randonneurs)"
)
_GROUP = (
    r"(?:adultes?|enfants?|ados|adolescents?|grands|petits|parents|seniors?|jeunes|etudiants?|"
    r"professeurs?|collegues|stagiaires|amis|cousins|adults?|children|child|kids?|teenagers?|"
    r"youngsters?|interns?|colleagues?|friends?|bebes?|babies|baby)"
)
_COUPLE = r"couples?"
_CONTAINER = r"(?:familles?|groupes?|families|groups?|equipes?|teams?|couples?)"
_JOIN = r"(?:et|\+|,|avec|accompagnes? de|and|with|accompanied by)"
_UNIT = (
    r"(?:h\b|heures?|hours?|jours?|days?|nuits?|nights?|semaines?|weeks?|mois|months?|ans?|"
    r"years?|minutes?|min\b|km\b|euros?|€|%)"
)
_NOT_UNIT = rf"(?!\s*{_UNIT})"
_END = r"(?=\s*(?:[.;!?\n,:]|$))"
_AMOUNT = re.compile(
    r"€\s*\d[\d ]*(?:[.,]\d{1,2})?|\d[\d ]*(?:[.,]\d{1,2})?\s*(?:€|eur\b|euros?\b)"
)
_LABEL = re.compile(
    rf"\b(?:voyageurs?|passagers?|personnes|travell?ers|passengers|people)\s*:\s*{_N}{_END}"
)

# Other people named in the text: a part of an idiom or of a sum is then not the whole group.
_OTHER_PEOPLE = re.compile(
    r"\b(?:mari|femme|epoux|epouse|frere|soeur|mere|pere|fils|fille|filles|garcons?|enfants?|"
    r"bebes?|ados?|adolescents?|parents?|grands? parents?|grands-parents|oncle|tante|neveux?|"
    r"nieces?|cousins?|cousines?|amis?|amies?|copains?|copines?|compagnons?|compagnes?|"
    r"collegues?|famille|couples?|voisins?|beau-pere|belle-mere|husband|wife|daughter|kids?|"
    r"children|baby|brother|sister|mother|father|friends?|colleagues?|family|partner|"
    r"boyfriend|girlfriend|uncle|aunt|grandparents?|grandmother|grandfather)\b"
)
# Texts that restrict the reading to a part of the group, or that change it.
_SUBGROUP = re.compile(
    r"\bd entre (?:nous|eux|elles)\b|\bof us\b|\bsauf\b|\bexception\b|\bexcept\b|"
    r"\bles autres\b|\bthe others?\b|\bthe rest\b|\bautres\b|\bla (?:premiere|deuxieme|troisieme)\b"
)
_CORRECTION = re.compile(
    rf"non pardon|no sorry|\bsorry\b|in the end|finalement|en fait|\bactually\b|"
    rf"\b(?:plutot|rather)\s+{_N}\b|au lieu de|\binstead\b|"
    r"ne (?:vient|viendra|viennent|viendront) (?:pas|plus)|annul|cancel"
)
_ADDITIVE = re.compile(
    rf"\ben plus\b|\bde plus\b|\bplus\s+{_N}\b|\brejoint\b|\brejoindra\b|\brejoignent\b|"
    r"\bwill join\b|\bjoins us\b|\bas well\b|\bon top\b|\balso coming\b"
)
_RESTRICTION = re.compile(
    rf"\b(?:mais|but)\s+(?:seulement|uniquement|only|just)\b|\b(?:seulement|uniquement)\s+(?:les|des|mes|nos|{_N})\b"
)
_BEFORE_VAGUE = re.compile(
    r"(?:environ|a peu pres|about|around|roughly|approximativement|au moins|at least|au plus|"
    r"at most|pas plus de|no more than|moins de|plus de|more than|less than|une dizaine de|"
    r"une quinzaine de|une vingtaine de)\s*$"
)
_AFTER_VAGUE = re.compile(rf"\s*(?:ou|or|a|to|-)\s*{_N}\b")

_MARKERS = tuple(
    re.compile(pattern)
    for pattern in (
        (
            rf"\b(?:nous sommes|on est|on sera|nous serons|we are|we will be|we ll be|there are)\s+"
            rf"(?:exactement\s+)?{_N}\b{_NOT_UNIT}(?!\s+{_CONTAINER})"
        ),
        rf"\b(?:au total|in total|en tout|in all)\s*,?\s*{_N}\b",
        rf"\b{_N}\s+(?:{_PERSON}\s+)?(?:au total|en tout|in total|in all|altogether)\b",
        rf"\bsoit\s+{_N}\s+{_PERSON}\b",
        (
            rf"\b(?:groupe|famille|equipe|bande|classe|association|group|family|team|bunch|party)\s+"
            rf"(?:de|of)\s+{_N}\b"
        ),
        rf"\b(?:sur|parmi|among|out of|of the)\s+(?:les|nos|our|the)?\s*{_N}\s+{_PERSON}\b",
        rf"\b\d{{1,2}}\s+{_PERSON}\s+(?:sur|of)\s+{_N}\b",
        rf"\b(?:parmi|among)\s+(?:les|nos|our|the)\s+{_N}\b",
        rf"\b{_N}\s+{_PERSON}\s*(?:,|\()?\s*(?:dont|including)\b",
        (
            rf"\b(?:nous voyageons|on voyage|on part|nous partons|we travel)\s+"
            rf"(?:a|in a party of)\s+{_N}\b{_NOT_UNIT}"
        ),
        rf"\b(?:le groupe compte|the group has|group size)\s*:?\s*{_N}\b",
    )
)
_MORE_PEOPLE = re.compile(
    rf"^\s*(?:{_GROUP}|{_PERSON})?\s*{_JOIN}\s+(?:(?:an?|un|une|one|my|our|ma|mon|mes|nos|notre|{_N})\s+)?"
    rf"(?:{_GROUP}|{_PERSON}|{_OTHER_PEOPLE.pattern})\b"
)
_ITEM = re.compile(rf"\b{_N}\s+(?:({_PERSON})|({_GROUP})|({_COUPLE}))\b")
_CHAIN = re.compile(
    rf"\b{_N}\s+(?:{_GROUP}|{_COUPLE})\b"
    rf"(?:\s*{_JOIN}\s*(?:les\s+)?{_N}\s+(?:{_GROUP}|{_COUPLE})\b){{1,3}}"
)
_FRAME = re.compile(
    rf"(?:^|[.;!?\n]|,)\s*(?:voyage pour\s+|pour\s+|il y a\s+|ils sont\s+)?{_N}\s+{_PERSON}"
    rf"(?:\s+qui\s+(?:voyagent|partent))?\s*(?=[.;!?\n,:]|$)"
)
_BARE = re.compile(rf"^\s*(?:exactement\s+)?{_N}\s*\.?\s*$")


@dataclass(frozen=True)
class Reading:
    """What a text says about the head count; ``value`` is None when it does not say it."""

    value: int | None = None
    source: Source | None = None
    ambiguous: bool = False  # competing readings: a question is justified

    def __bool__(self) -> bool:
        return self.value is not None


_NOTHING = Reading()
_AMBIGUOUS = Reading(ambiguous=True)


def _valid(value: int | None) -> bool:
    return value is not None and 1 <= value <= 20


def _vague(plain: str, start: int, end: int) -> bool:
    """A count that is an approximation, a bound or an alternative ("environ 10", "2 ou 3")."""
    return bool(_BEFORE_VAGUE.search(plain[:start]) or _AFTER_VAGUE.match(plain[end:]))


def _weight(match: re.Match) -> int:
    value = _count(match.group(1)) or 0
    return 2 * value if match.group(4) else value


def read_total(text: str, *, answer: bool = False) -> Reading:
    """The head count a text states, or nothing. ``answer``: the text answers the question."""
    plain = _AMOUNT.sub(" ", _without_dates(text))
    items = list(_ITEM.finditer(plain))
    chains = [match.span() for match in _CHAIN.finditer(plain)]

    # R1: explicit markers of a total
    found = []
    for pattern in _MARKERS:
        for match in pattern.finditer(plain):
            if any(start <= match.start(1) < end for start, end in chains):
                continue  # the first term of a sum, not a total
            if _vague(plain, match.start(1), match.end(1)):
                return _AMBIGUOUS
            if _MORE_PEOPLE.match(plain[match.end(1) :]):
                return _AMBIGUOUS  # "we are 5 adults and a child": the count is not the total
            found.append((_count(match.group(1)), match.start(1), match.end(1)))
    for label in _LABEL.finditer(plain):
        if not re.search(
            rf"{_N}\s*$", plain[: label.start()]
        ):  # "10 voyageurs : 5 à ..." is a list
            found.append((_count(label.group(1)), label.start(1), label.end(1)))
    values = {value for value, _, _ in found}
    if values:
        frames = {_count(m.group(1)) for m in _FRAME.finditer(plain)} - {None}
        values |= frames  # a counting sentence that disagrees with a total marker: contradiction
        if len(values) != 1 or _CORRECTION.search(plain) or _ADDITIVE.search(plain):
            return _AMBIGUOUS
        total = next(iter(values))
        if _RESTRICTION.search(plain) or not _valid(total):
            return _AMBIGUOUS if _valid(total) else _NOTHING
        spans = [(start, end) for _, start, end in found]
        outside = [
            _count(m.group(1)) or 0
            for m in items
            if not any(start <= m.start(1) < end for start, end in spans)
        ]
        if any(value > total for value in outside):
            return _AMBIGUOUS  # a count above the total: a correction or two different groups
        return Reading(total, "explicit")
    if _CORRECTION.search(plain) or _SUBGROUP.search(plain) or _RESTRICTION.search(plain):
        return _AMBIGUOUS if items or _phrases_in(plain) else _NOTHING

    # R2: a closed sum of the groups described, and nobody else
    if len(chains) > 1:
        return _AMBIGUOUS
    for start, end in chains:
        weights = [_weight(m) for m in _ITEM.finditer(plain, start, end)]
        inside = [m for m in items if start <= m.start() and m.end() <= end]
        rest = plain[:start] + " " + plain[end:]
        if len(inside) == len(items) and not _OTHER_PEOPLE.search(rest):
            total = sum(weights)
            return Reading(total, "derived") if _valid(total) else _NOTHING
        return _AMBIGUOUS

    # R3: the closed idioms and solo phrases, or a count of couples; nobody else may be named
    phrases = _phrases_in(plain)
    rest = plain
    for _, phrase in phrases:
        rest = rest.replace(phrase, " ")
    left = list(_ITEM.finditer(rest))
    couples = [m for m in left if m.group(4)]
    if phrases or couples:
        alone = not _OTHER_PEOPLE.search(_ITEM.sub(" ", rest)) and len(left) == len(couples)
        if phrases and not couples and not left:
            values = {value for value, _ in phrases}
            if len(values) == 1 and not _OTHER_PEOPLE.search(rest):
                return Reading(next(iter(values)), "derived")
        elif couples and not phrases and len(couples) == 1 and alone:
            number = _count(couples[0].group(1)) or 0
            if number <= MAX_COUPLES and _valid(2 * number):
                return Reading(2 * number, "derived")
        return _AMBIGUOUS

    # R4: a counting sentence on its own (or the answer to the question)
    frames = {_count(m.group(1)) for m in _FRAME.finditer(plain)} - {None}
    if len(frames) > 1:
        return _AMBIGUOUS
    if frames:
        total = next(iter(frames))
        if len(items) == 1 and _valid(total):
            return Reading(total, "explicit")
        return _AMBIGUOUS
    if answer:
        bare = _BARE.match(plain)
        if bare and _valid(_count(bare.group(1))):
            return Reading(_count(bare.group(1)), "explicit")
        if len(items) == 1 and not items[0].group(4) and _valid(_count(items[0].group(1))):
            return Reading(_count(items[0].group(1)), "explicit")
    return _AMBIGUOUS if items else _NOTHING


def _phrases_in(plain: str) -> list[tuple[int, str]]:
    """The idiom and solo phrases of the closed tables found in a normalised text."""
    found = [
        (value, phrase)
        for phrase, value in _IDIOMS.items()
        if re.search(rf"\b{re.escape(phrase)}\b", plain)
    ]
    found += [(1, phrase) for phrase in _SOLO if re.search(rf"\b{re.escape(phrase)}\b", plain)]
    return found


# --- where a total comes from ---------------------------------------------------------------------


def written_counts(text: str) -> Counter:
    """The small whole numbers a text writes (digits or words), dates and amounts blanked out."""
    plain = _AMOUNT.sub(" ", _without_dates(text))
    counts: Counter = Counter()
    for match in re.finditer(rf"(?<![\d,.\-/€])\b{_N}\b{_NOT_UNIT}", plain):
        value = _count(match.group(1))
        if value is not None and match.group(1) not in ("un", "une", "one"):
            counts[value] += 1
    return counts


def profile_sizes_written(draft: TravelRequestDraft, text: str) -> bool:
    """Does the text write the size of every profile (each size as often as it is needed)?

    At least two profiles are needed. A single profile is the whole group: its size is the total the
    model gave, so a number in the text that happens to equal it ("Roughly 8", one side of a
    contradiction, the size of a subgroup) would let the model vouch for its own total.

    Known limit: this counts the numbers the text writes, not the numbers attached to the groups, so
    "2 chambres et 3 valises" still counts as the sizes 2 and 3 (pinned by an xfail test). An extra
    question is preferred to an unjustified confirmation; replacing the count is the next step.
    """
    if len(draft.profiles) < 2:
        return False
    written = written_counts(text)
    sizes = Counter(profile.traveller_count for profile in draft.profiles)
    return all(written[size] >= times for size, times in sizes.items())


def travellers_provenance(draft: TravelRequestDraft, text: str) -> Provenance | None:
    """Origin of the head count of a draft, given the original text of the request.

    ``None`` when the draft holds no total. ``explicit`` / ``derived``: the text says it (a marker, a
    sum, an idiom, or the sizes of two or more profiles that add up to it). ``model_only``: nothing
    in the text corroborates the number, or the text says another one.
    """
    total = draft.travellers
    if total is None:
        return None
    reading = read_total(text)
    if reading.value == total and reading.source is not None:
        return reading.source
    if reading.value is None and profile_sizes_written(draft, text):
        return "derived"
    return "model_only"


@dataclass(frozen=True)
class ProfileConflict:
    """The profiles cannot be completed to a stated total."""

    represented: int  # people the profiles already account for
    profile_id: str | None  # the one profile that alone exceeds the total, when it is the case


def profile_conflict(draft: TravelRequestDraft, count: int) -> ProfileConflict | None:
    """A stated total that the profiles contradict, or None.

    One profile smaller than the total is not a conflict (the rest of the group is added by
    ``fill_travellers``); a profile larger than the total is one, and so are several profiles
    that do not add up to it. Nothing is forced in those cases: the person is asked again.
    """
    if not draft.profiles:
        return None
    represented = sum(profile.traveller_count for profile in draft.profiles)
    if represented == count or (len(draft.profiles) == 1 and represented < count):
        return None
    single = draft.profiles[0].profile_id if len(draft.profiles) == 1 else None
    return ProfileConflict(represented, single)


__all__ = [
    "IDIOMS_EN",
    "IDIOMS_FR",
    "SOLO_PHRASES",
    "ProfileConflict",
    "Provenance",
    "Reading",
    "profile_conflict",
    "profile_sizes_written",
    "read_total",
    "travellers_provenance",
    "written_counts",
]
