"""Date intents: what the person means, the window it implies, and how it is worded.

A label is never guessed from a sentence. The generator first decides the *intent*
(exact date, range, month, "au plus tard", "plus ou moins n jours", ...), derives the
window from it with plain date arithmetic, and only then words it. Wording and label
therefore agree by construction.

Window semantics follow the production contract: every bound is inclusive
(``domain/admissibility.py``); an exact date is a window that starts and ends on that
date; a month is its first and last day; "avant le X" is read strictly (X - 1 day) and
"au plus tard le X" inclusively. Approximate or unrepresentable dates give no window.
"""

import calendar
from dataclasses import dataclass
from datetime import date, timedelta
from random import Random

from .lexicon import (
    EN_ABBR,
    EN_MONTHS,
    EN_WEEKDAYS,
    FR_ABBR,
    FR_MONTHS,
    FR_NUMBERS,
    FR_WEEKDAYS,
)
from .pools import Pools


@dataclass(frozen=True)
class DI:
    """A date intent. ``a``/``b`` are anchor dates, ``n`` a count, ``text`` a literal."""

    kind: str
    a: date | None = None
    b: date | None = None
    n: int = 0
    text: str = ""


NONE = DI("none")
EXACT_KINDS = ("exact", "rel_tomorrow", "rel_day_after", "rel_in", "rel_weekday")


def window(di: DI) -> tuple[date | None, date | None]:
    kind = di.kind
    if kind in EXACT_KINDS:
        return di.a, di.a
    if kind in ("range", "rel_next_week"):
        return di.a, di.b
    if kind in ("month", "rel_next_month"):
        first = di.a.replace(day=1)
        return first, first.replace(day=calendar.monthrange(first.year, first.month)[1])
    if kind == "after":
        return di.a, None
    if kind == "after_strict":
        return di.a + timedelta(days=1), None
    if kind == "until":
        return None, di.a
    if kind == "before":
        return None, di.a - timedelta(days=1)
    if kind == "flex":
        return di.a - timedelta(days=di.n), di.a + timedelta(days=di.n)
    if kind == "duration":  # ``a`` is the outbound date, ``n`` the number of nights
        back = di.a + timedelta(days=di.n)
        return back, back
    return None, None  # fuzzy, impossible, none


def next_occurrence(month: int, day: int, ref: date) -> date | None:
    for year in range(ref.year, ref.year + 9):
        try:
            candidate = date(year, month, day)
        except ValueError:
            continue
        if candidate >= ref:
            return candidate
    return None


def next_weekday(ref: date, weekday: int) -> date:
    """The next given weekday strictly after the reference date."""
    return ref + timedelta(days=(weekday - ref.weekday()) % 7 or 7)


# --- formatting of a single date -----------------------------------------------------------------


def _ordinal_en(day: int) -> str:
    if 10 <= day % 100 <= 20:
        return f"{day}th"
    return f"{day}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(day % 10, 'th') }"


def _year_free(d: date, ref: date) -> bool:
    """The year may be left out when the next occurrence of that day is exactly ``d``."""
    return next_occurrence(d.month, d.day, ref) == d


def _fr_day(d: date, rng: Random) -> str:
    return "1er" if d.day == 1 and rng.random() < 0.7 else str(d.day)


FR_STYLES = (
    ("long", 40), ("long_noyear", 18), ("slash", 12), ("slash_noyear", 5),
    ("abbr", 8), ("weekday", 8), ("iso", 9),
)  # fmt: skip
EN_STYLES = (("long", 40), ("us_long", 25), ("ordinal", 15), ("abbr", 10), ("iso", 10))


def _weighted(styles, rng: Random) -> str:
    total = sum(weight for _, weight in styles)
    pick = rng.uniform(0, total)
    for name, weight in styles:
        pick -= weight
        if pick <= 0:
            return name
    return styles[0][0]


def fmt_date(d: date, ref: date, rng: Random, lang: str, style: str | None = None) -> str:
    """One date as a person would write it; the year is dropped only when it is implied."""
    style = style or _weighted(FR_STYLES if lang == "fr" else EN_STYLES, rng)
    free = _year_free(d, ref)
    if lang == "fr":
        month, year = FR_MONTHS[d.month - 1], d.year
        if style == "long_noyear" and not free:
            style = "long"
        if style == "slash_noyear" and not free:
            style = "slash"
        if style == "long":
            return f"{_fr_day(d, rng)} {month} {year}"
        if style == "long_noyear":
            return f"{_fr_day(d, rng)} {month}"
        if style == "slash":
            return f"{d.day:02d}/{d.month:02d}/{year}"
        if style == "slash_noyear":
            return f"{d.day:02d}/{d.month:02d}"
        if style == "abbr":
            return f"{_fr_day(d, rng)} {FR_ABBR[d.month - 1]} {year}"
        if style == "weekday":
            weekday = FR_WEEKDAYS[d.weekday()]
            tail = f" {year}" if not free or rng.random() < 0.5 else ""
            return f"{weekday} {_fr_day(d, rng)} {month}{tail}"
        return d.isoformat()
    month = EN_MONTHS[d.month - 1]
    if style == "long":
        return f"{d.day} {month} {d.year}"
    if style == "us_long":
        return f"{month} {d.day}, {d.year}"
    if style == "ordinal":
        return f"{_ordinal_en(d.day)} of {month} {d.year}"
    if style == "abbr":
        return f"{d.day} {EN_ABBR[d.month - 1]} {d.year}"
    return d.isoformat()


def range_phrases(a: date, b: date, ref: date, rng: Random, lang: str) -> dict:
    """Ready-made 'entre le X et le Y' / 'du X au Y' phrases, and the two single dates."""
    out = {"a": fmt_date(a, ref, rng, lang), "b": fmt_date(b, ref, rng, lang)}
    if lang != "fr":
        out["between"] = f"between {out['a']} and {out['b']}"
        out["du_au"] = f"from {out['a']} to {out['b']}"
        return out
    if a.year == b.year and a.month == b.month and rng.random() < 0.75:
        month = FR_MONTHS[a.month - 1]
        tail = (
            "" if _year_free(a, ref) and _year_free(b, ref) and rng.random() < 0.5 else f" {a.year}"
        )
        out["between"] = f"entre le {_fr_day(a, rng)} et le {_fr_day(b, rng)} {month}{tail}"
        out["du_au"] = f"du {_fr_day(a, rng)} au {_fr_day(b, rng)} {month}{tail}"
        return out
    style = rng.choice(("long", "long", "abbr", "slash"))
    fa, fb = fmt_date(a, ref, rng, "fr", style), fmt_date(b, ref, rng, "fr", style)
    out["between"] = f"entre le {fa} et le {fb}"
    out["du_au"] = f"du {fa} au {fb}"
    return out


def month_text(first: date, ref: date, rng: Random, lang: str) -> str:
    """'février 2027' or just 'février' when the month is one of the next eleven."""
    gap = (first.year * 12 + first.month) - (ref.year * 12 + ref.month)
    name = FR_MONTHS[first.month - 1] if lang == "fr" else EN_MONTHS[first.month - 1]
    if 1 <= gap <= 11 and rng.random() < 0.5:
        return name
    return f"{name} {first.year}"


# --- phrasing banks ----------------------------------------------------------------------------
# Each bank has at least ten entries so that every split owns distinct phrasings.

B = {}


def _bank(key: str, *templates: str) -> None:
    B[key] = templates


_bank("fr.exact.dep",
    "Départ le {d}.", "Je pars le {d}.", "On décolle le {d}.", "Départ prévu le {d}.",
    "Nous partirions le {d}.", "Date de départ : {d}.", "On voudrait partir le {d}.",
    "L'aller se fait le {d}.", "Départ souhaité : {d}.", "Aller le {d}.")  # fmt: skip
_bank("fr.exact.ret",
    "Retour le {d}.", "On revient le {d}.", "Nous rentrons le {d}.", "Retour prévu le {d}.",
    "Je reviens le {d}.", "Date de retour : {d}.", "On aimerait rentrer le {d}.",
    "Le retour se fait le {d}.", "Retour souhaité : {d}.", "Retour : {d}.")  # fmt: skip
_bank("en.exact.dep",
    "Leaving on {d}.", "We depart on {d}.", "Departure: {d}.", "We fly out on {d}.",
    "Outbound flight on {d}.", "I'd like to leave on {d}.", "We want to go on {d}.",
    "Departing {d}.", "Flying out {d}.", "Outbound: {d}.")  # fmt: skip
_bank("en.exact.ret",
    "Returning on {d}.", "Back on {d}.", "Return: {d}.", "We come back on {d}.",
    "Return flight on {d}.", "Coming home on {d}.", "We'd return on {d}.",
    "Returning {d}.", "Flying back {d}.", "Back home {d}.")  # fmt: skip

_bank("fr.range.dep",
    "Départ {between}.", "Je peux partir {du_au}.", "Départ possible {du_au}.",
    "On est flexibles pour partir {between}.", "Départ n'importe quel jour {between}.",
    "Nous pouvons partir {between}.", "Fenêtre de départ : {du_au}.",
    "Départ au choix {between}.", "Départ libre {du_au}.", "L'aller peut se faire {between}.")  # fmt: skip
_bank("fr.range.ret",
    "Retour {between}.", "On peut rentrer {du_au}.", "Retour possible {du_au}.",
    "Nous sommes flexibles pour revenir {between}.", "Retour n'importe quel jour {between}.",
    "Nous pouvons rentrer {between}.", "Fenêtre de retour : {du_au}.",
    "Retour au choix {between}.", "Retour libre {du_au}.", "Le retour peut se faire {between}.")  # fmt: skip
_bank("en.range.dep",
    "Leaving between {a} and {b}.", "We can leave from {a} to {b}.",
    "Departure window: {a} to {b}.", "Anytime between {a} and {b} works for the outbound.",
    "Outbound between {a} and {b}.", "Flexible departure from {a} until {b}.",
    "We could fly out between {a} and {b}.", "Departing any day from {a} to {b}.",
    "Our departure can be anywhere from {a} to {b}.",
    "Outbound flight anywhere between {a} and {b}.")  # fmt: skip
_bank("en.range.ret",
    "Returning between {a} and {b}.", "We can come back from {a} to {b}.",
    "Return window: {a} to {b}.", "Anytime between {a} and {b} works for the return.",
    "Return between {a} and {b}.", "Flexible return from {a} until {b}.",
    "We could fly back between {a} and {b}.", "Coming back any day from {a} to {b}.",
    "Our return can be anywhere from {a} to {b}.",
    "Return flight anywhere between {a} and {b}.")  # fmt: skip

_bank("fr.month.dep",
    "Départ en {month}.", "On part en {month}.", "Départ au mois de {month}.",
    "Je voudrais partir en {month}.", "Nous partons en {month}.", "Départ courant {month}.",
    "L'aller se ferait en {month}.", "Départ prévu en {month}.",
    "Plutôt un départ en {month}.", "On aimerait partir en {month}.")  # fmt: skip
_bank("fr.month.ret",
    "Retour en {month}.", "On rentre en {month}.", "Retour au mois de {month}.",
    "Je voudrais revenir en {month}.", "Nous rentrons en {month}.", "Retour courant {month}.",
    "Le retour se ferait en {month}.", "Retour prévu en {month}.",
    "Plutôt un retour en {month}.", "On aimerait rentrer en {month}.")  # fmt: skip
_bank("en.month.dep",
    "Leaving in {month}.", "We'd like to go in {month}.", "Departure in {month}.",
    "Sometime in {month} for the outbound.", "We fly out in {month}.",
    "Outbound in {month}.", "Plan is to leave in {month}.", "Going in {month}.",
    "Looking at {month} for the departure.", "We want to travel in {month}.")  # fmt: skip
_bank("en.month.ret",
    "Returning in {month}.", "We'd like to come back in {month}.", "Return in {month}.",
    "Sometime in {month} for the return.", "We fly back in {month}.",
    "Return flight in {month}.", "Plan is to return in {month}.", "Back in {month}.",
    "Looking at {month} for the return.", "We want to be back in {month}.")  # fmt: skip

_bank("fr.after.dep",
    "Départ à partir du {d}.", "Je peux partir dès le {d}.", "Pas de départ avant le {d}.",
    "Disponibles pour partir à partir du {d}.", "Départ au plus tôt le {d}.",
    "On ne peut pas partir avant le {d}.", "Départ possible dès le {d}.",
    "Au plus tôt le {d} pour le départ.", "Nous partons à partir du {d}.",
    "Départ pas avant le {d}.")  # fmt: skip
_bank("fr.after.ret",
    "Retour à partir du {d}.", "Je peux rentrer dès le {d}.", "Pas de retour avant le {d}.",
    "Disponibles pour rentrer à partir du {d}.", "Retour au plus tôt le {d}.",
    "On ne peut pas rentrer avant le {d}.", "Retour possible dès le {d}.",
    "Au plus tôt le {d} pour le retour.", "Nous rentrons à partir du {d}.",
    "Retour pas avant le {d}.")  # fmt: skip
_bank("en.after.dep",
    "Earliest departure: {d}.", "Not before {d}.", "We can leave from {d} onwards.",
    "Leaving {d} or later.", "No departure before {d}.", "Outbound no earlier than {d}.",
    "We're free to leave from {d}.", "Departure from {d} at the earliest.",
    "Starting {d}, any day works.", "Leave on or after {d}.")  # fmt: skip
_bank("en.after.ret",
    "Earliest return: {d}.", "Return not before {d}.", "We can come back from {d} onwards.",
    "Returning {d} or later.", "No return before {d}.", "Return no earlier than {d}.",
    "We're free to return from {d}.", "Return from {d} at the earliest.",
    "Starting {d}, any return day works.", "Return on or after {d}.")  # fmt: skip

_bank("fr.after_strict.dep",
    "Départ après le {d}.", "Je veux partir après le {d}.", "Nous partons après le {d}.",
    "Plutôt un départ après le {d}.", "On part après le {d}.", "Départ souhaité après le {d}.",
    "Je voudrais partir après le {d}.", "Un départ après le {d}, ce serait bien.",
    "Départ postérieur au {d}.", "Après le {d} pour le départ.")  # fmt: skip
_bank("fr.after_strict.ret",
    "Retour après le {d}.", "Je veux rentrer après le {d}.", "Nous rentrons après le {d}.",
    "Plutôt un retour après le {d}.", "On rentre après le {d}.", "Retour souhaité après le {d}.",
    "Je voudrais revenir après le {d}.", "Un retour après le {d}, ce serait bien.",
    "Retour postérieur au {d}.", "Après le {d} pour le retour.")  # fmt: skip

_bank("fr.until.dep",
    "Départ au plus tard le {d}.", "Il faut partir au plus tard le {d}.",
    "Je peux partir jusqu'au {d}.", "On ne peut pas partir après le {d}.",
    "Départ le {d} au plus tard.", "Départ jusqu'au {d} inclus.",
    "Nous partons au plus tard le {d}.", "Dernier départ possible : {d}.",
    "Pas de départ après le {d}.", "Départ le {d} maximum.")  # fmt: skip
_bank("fr.until.ret",
    "Retour au plus tard le {d}.", "Il faut rentrer au plus tard le {d}.",
    "Je peux rentrer jusqu'au {d}.", "On ne peut pas rentrer après le {d}.",
    "Retour le {d} au plus tard.", "Retour jusqu'au {d} inclus.",
    "Nous rentrons au plus tard le {d}.", "Dernier retour possible : {d}.",
    "Pas de retour après le {d}.", "Retour le {d} maximum.")  # fmt: skip
_bank("en.until.dep",
    "Leave no later than {d}.", "Latest departure: {d}.", "We must leave by {d} at the latest.",
    "Departure on {d} at the latest.", "Outbound no later than {d}.",
    "We can leave up to and including {d}.", "Leaving by {d} the latest.",
    "No departure after {d}.", "Depart by {d} at the latest.", "Outbound by {d} at the latest.")  # fmt: skip
_bank("en.until.ret",
    "Return no later than {d}.", "Latest return: {d}.", "We must be back by {d} at the latest.",
    "Return on {d} at the latest.", "Return flight no later than {d}.",
    "We can return up to and including {d}.", "Back by {d} the latest.",
    "No return after {d}.", "Fly back by {d} at the latest.", "Return by {d} at the latest.")  # fmt: skip

_bank("fr.before.dep",
    "Départ avant le {d}.", "Je veux partir avant le {d}.", "Nous partons avant le {d}.",
    "Départ impérativement avant le {d}.", "Il faut partir avant le {d}.",
    "Plutôt un départ avant le {d}.", "On part avant le {d}.", "Je voudrais partir avant le {d}.",
    "Départ souhaité avant le {d}.", "Avant le {d} pour le départ.")  # fmt: skip
_bank("fr.before.ret",
    "Retour avant le {d}.", "Je veux rentrer avant le {d}.", "Nous rentrons avant le {d}.",
    "Retour impérativement avant le {d}.", "Il faut rentrer avant le {d}.",
    "Plutôt un retour avant le {d}.", "On rentre avant le {d}.",
    "Je voudrais revenir avant le {d}.", "Retour souhaité avant le {d}.",
    "Avant le {d} pour le retour.")  # fmt: skip

_bank("fr.flex.dep",
    "Départ le {d}, plus ou moins {n} jours.", "Départ le {d} à {n} jours près.",
    "Départ autour du {d}, avec {n} jours de flexibilité de part et d'autre.",
    "Date de départ : {d} ±{n} jours.", "Départ le {d}, flexible de {n} jours avant ou après.",
    "On part le {d}, quitte à décaler de {n} jours dans un sens ou dans l'autre.",
    "Départ le {d} (± {n} jours).", "Départ le {d}, {n} jours de marge avant comme après.",
    "Je pars le {d} mais je peux bouger de {n} jours avant ou après.",
    "Départ le {d} avec une tolérance de {n} jours de chaque côté.")  # fmt: skip
_bank("fr.flex.ret",
    "Retour le {d}, plus ou moins {n} jours.", "Retour le {d} à {n} jours près.",
    "Retour autour du {d}, avec {n} jours de flexibilité de part et d'autre.",
    "Date de retour : {d} ±{n} jours.", "Retour le {d}, flexible de {n} jours avant ou après.",
    "On rentre le {d}, quitte à décaler de {n} jours dans un sens ou dans l'autre.",
    "Retour le {d} (± {n} jours).", "Retour le {d}, {n} jours de marge avant comme après.",
    "Je rentre le {d} mais je peux bouger de {n} jours avant ou après.",
    "Retour le {d} avec une tolérance de {n} jours de chaque côté.")  # fmt: skip
_bank("en.flex.dep",
    "Leaving on {d}, give or take {n} days.", "Departure {d} plus or minus {n} days.",
    "Leaving {d}, flexible by {n} days either way.", "Outbound on {d} ± {n} days.",
    "We leave on {d} but can shift by {n} days either way.",
    "Departure on {d}, {n} days of leeway on each side.",
    "Flying out {d} (± {n} days).", "Leaving {d}, {n} days earlier or later is fine.",
    "Outbound {d}, with {n} days of flexibility both ways.",
    "Depart around {d} within {n} days before or after.")  # fmt: skip

_bank("fr.rel_tomorrow.dep",
    "Départ demain.", "On part demain.", "Je voudrais partir demain.", "Nous partons demain.",
    "Départ pour demain.", "Il faut partir demain.", "Départ prévu demain.",
    "Un départ demain, c'est possible ?", "On décolle demain.", "Départ demain si possible.")  # fmt: skip
_bank("fr.rel_day_after.dep",
    "Départ après-demain.", "On part après-demain.", "Je voudrais partir après-demain.",
    "Nous partons après-demain.", "Départ prévu après-demain.", "Il faut partir après-demain.",
    "On décolle après-demain.", "Un départ après-demain, c'est possible ?",
    "Départ pour après-demain.", "Départ après-demain si possible.")  # fmt: skip
_bank("fr.rel_in.dep",
    "Départ {when}.", "On part {when}.", "Je voudrais partir {when}.", "Nous partons {when}.",
    "Départ prévu {when}.", "Il faut partir {when}.", "On décolle {when}.",
    "Un départ {when}, c'est possible ?", "{when_cap}, on part.", "Départ souhaité {when}.")  # fmt: skip
_bank("fr.rel_next_month.dep",
    "Départ le mois prochain.", "On part le mois prochain.",
    "Je voudrais partir le mois prochain.", "Nous partons le mois prochain.",
    "Départ prévu le mois prochain.", "Plutôt un départ le mois prochain.",
    "On aimerait partir le mois prochain.", "Départ courant du mois prochain.",
    "Le départ se ferait le mois prochain.", "Départ souhaité le mois prochain.")  # fmt: skip
_bank("fr.rel_weekday.dep",
    "Départ {wd} prochain.", "On part {wd} prochain.", "Je voudrais partir {wd} prochain.",
    "Nous partons {wd} prochain.", "Départ prévu {wd} prochain.",
    "Le départ serait {wd} prochain.", "On décolle {wd} prochain.",
    "Un départ {wd} prochain, c'est possible ?", "Plutôt {wd} prochain pour partir.",
    "Départ souhaité {wd} prochain.")  # fmt: skip
_bank("fr.rel_next_week.dep",
    "Départ la semaine prochaine.", "On part la semaine prochaine.",
    "Je voudrais partir la semaine prochaine.", "Nous partons la semaine prochaine.",
    "Départ prévu la semaine prochaine.", "Plutôt un départ la semaine prochaine.",
    "On aimerait partir la semaine prochaine.", "Départ dans le courant de la semaine prochaine.",
    "Le départ se ferait la semaine prochaine.", "Départ souhaité la semaine prochaine.")  # fmt: skip
_bank("en.rel.dep",
    "Leaving {en_when}.", "We leave {en_when}.", "I'd like to go {en_when}.",
    "We fly out {en_when}.", "Departure {en_when}.", "We want to depart {en_when}.",
    "Going {en_when}.", "Is leaving {en_when} possible?", "Planning to leave {en_when}.",
    "Outbound {en_when}.")  # fmt: skip

_bank("fr.fuzzy.dep",
    "Départ {f}.", "Je voudrais partir {f}.", "On aimerait partir {f}.", "Nous partirions {f}.",
    "Date de départ : {f}.", "Pour le départ, ce serait {f}.", "Départ idéalement {f}.",
    "On part {f}.", "Départ envisagé {f}.", "Je partirais {f}.")  # fmt: skip
_bank("fr.fuzzy.ret",
    "Retour {f}.", "Je voudrais revenir {f}.", "On aimerait rentrer {f}.", "Nous rentrerions {f}.",
    "Date de retour : {f}.", "Pour le retour, ce serait {f}.", "Retour idéalement {f}.",
    "On rentre {f}.", "Retour envisagé {f}.", "Je reviendrais {f}.")  # fmt: skip
_bank("en.fuzzy.dep",
    "Leaving {f}.", "We'd like to go {f}.", "Departure {f}.", "We fly {f}.",
    "I want to leave {f}.", "Plan is to depart {f}.", "Going {f}.", "We'd leave {f}.",
    "Outbound {f}.", "Looking to leave {f}.")  # fmt: skip
_bank("en.fuzzy.ret",
    "Returning {f}.", "We'd like to come back {f}.", "Return {f}.", "We fly back {f}.",
    "I want to return {f}.", "Plan is to return {f}.", "Back {f}.", "We'd return {f}.",
    "Return flight {f}.", "Looking to return {f}.")  # fmt: skip

_bank("fr.impossible.dep",
    "Départ le {x}.", "Je pars le {x}.", "On décolle le {x}.", "Départ prévu le {x}.",
    "Nous partirions le {x}.", "Date de départ : {x}.", "On voudrait partir le {x}.",
    "L'aller se fait le {x}.", "Départ souhaité : {x}.", "Aller le {x}.")  # fmt: skip
_bank("fr.impossible.ret",
    "Retour le {x}.", "On revient le {x}.", "Nous rentrons le {x}.", "Retour prévu le {x}.",
    "Je reviens le {x}.", "Date de retour : {x}.", "On aimerait rentrer le {x}.",
    "Le retour se fait le {x}.", "Retour souhaité : {x}.", "Retour : {x}.")  # fmt: skip

_bank("fr.duration.ret",
    "{stay}.", "On reste {stay_inner}.", "Séjour : {stay_inner}.", "Pour {stay_inner} sur place.",
    "{stay_cap}, ensuite retour.", "Retour {stay_inner} plus tard.",
    "Sur place pendant {stay_inner}.", "Nous prévoyons {stay_inner} là-bas.",
    "Le séjour durera {stay_inner}.", "On revient après {stay_inner}.")  # fmt: skip
_bank("en.duration.ret",
    "Staying {stay_en}.", "We stay {stay_en}.", "A stay of {stay_en}, then back.",
    "We come back after {stay_en_inner}.", "Return after {stay_en_inner}.",
    "Plan to stay {stay_en}.", "We'll be there {stay_en}.", "The trip lasts {stay_en_inner}.",
    "Back after {stay_en_inner}.", "Stay duration: {stay_en_inner}.")  # fmt: skip

_bank("fr.stay_range",
    "Aller-retour {du_au}.", "Séjour {du_au}.", "Voyage {du_au}, aller-retour.",
    "On part {du_au}, avec retour.", "Vacances {du_au}.", "Dates du voyage : {du_au}.",
    "Séjour prévu {du_au}, retour inclus.", "Je pars et je reviens {du_au}.",
    "Trajet aller-retour {du_au}.", "Vacances prévues {du_au}.")  # fmt: skip
_bank("en.stay_range",
    "Round trip {du_au}.", "Stay {du_au}.", "Trip {du_au}, return included.",
    "We travel {du_au} and come back.", "Holiday {du_au}.", "Travel dates: {du_au}.",
    "Planned stay {du_au}, with return.", "Out and back {du_au}.",
    "Return trip {du_au}.", "Vacation {du_au}, round trip.")  # fmt: skip

_bank("fr.arrive.arr",
    "Arrivée au plus tard le {d}.", "Il faut qu'on soit arrivés le {d} au plus tard.",
    "Nous devons arriver sur place au plus tard le {d}.",
    "Arrivée à destination le {d} au plus tard.", "On doit être sur place au plus tard le {d}.",
    "Arrivée impérative au plus tard le {d}.", "L'arrivée doit avoir lieu le {d} au plus tard.",
    "Arriver le {d} au plus tard.", "Je dois être arrivé le {d} au plus tard.",
    "Arrivée maximum le {d}.")  # fmt: skip
_bank("en.arrive.arr",
    "Arrival by {d} at the latest.", "We must arrive by {d}.", "Latest arrival: {d}.",
    "Be there by {d} at the latest.", "We need to be there by {d}.",
    "Arrival no later than {d}.", "The outbound must land by {d}.",
    "We have to arrive on {d} at the latest.", "Must be at the destination by {d}.",
    "Arriving by {d} the latest.")  # fmt: skip

FUZZY_FR = (
    "début mars", "fin février", "mi-mars", "vers le 15 février", "autour du 20 mars",
    "à Noël", "pendant les vacances de printemps", "cet été", "au printemps",
    "dès que possible", "bientôt", "dans les prochaines semaines", "à Pâques",
    "pour le Nouvel An", "fin d'année", "au début de l'été", "en haute saison",
    "pendant les congés", "dans quelque temps", "quand les prix baissent",
)  # fmt: skip
FUZZY_EN = (
    "in early March", "in late February", "around mid-March", "around the 15th of February",
    "at Christmas", "this summer", "in the spring", "as soon as possible", "soon",
    "in the coming weeks", "over Easter", "for New Year", "at the end of the year",
    "sometime next month or so", "during the holidays", "when prices drop",
)  # fmt: skip
IMPOSSIBLE_FR = (
    "31 avril", "30 février", "32 mars", "31 juin", "31 septembre", "31 novembre",
    "15/13/2027", "31/04/2027", "30/02/2027", "29 février 2027", "0 mai",
)  # fmt: skip


# --- rendering -----------------------------------------------------------------------------------


def _stay_words(nights: int, rng: Random) -> tuple[str, str]:
    """French stay duration as 'une semaine' / '10 nuits' (with and without article form)."""
    weeks = {7: "une semaine", 14: "deux semaines", 21: "trois semaines"}
    if nights in weeks and rng.random() < 0.6:
        inner = weeks[nights]
    else:
        inner = (
            f"{nights} nuits"
            if rng.random() < 0.6 or nights > 20
            else (f"{FR_NUMBERS.get(nights, nights)} nuits")
        )
    return f"Pour {inner}", inner


def _en_stay(nights: int, rng: Random) -> tuple[str, str]:
    weeks = {7: "a week", 14: "two weeks", 21: "three weeks"}
    inner = weeks[nights] if nights in weeks and rng.random() < 0.6 else f"{nights} nights"
    return f"for {inner}", inner


def _when_fr(di: DI) -> str:
    if di.text == "huit":
        return "dans huit jours"
    if di.text == "quinze":
        return "dans quinze jours"
    if di.text == "semaine":
        return "dans une semaine" if di.n == 1 else f"dans {di.n} semaines"
    return f"dans {di.n} jours"


def _en_rel(di: DI) -> str:
    if di.kind == "rel_tomorrow":
        return "tomorrow"
    if di.kind == "rel_day_after":
        return "the day after tomorrow"
    if di.kind == "rel_next_week":
        return "next week"
    if di.kind == "rel_next_month":
        return "next month"
    if di.kind == "rel_weekday":
        return f"next {EN_WEEKDAYS[di.a.weekday()]}"
    return _when_en(di)


def _when_en(di: DI) -> str:
    if di.text == "semaine":
        return "in a week" if di.n == 1 else f"in {di.n} weeks"
    return f"in {di.n} days"


def render(di: DI, role: str, ref: date, rng: Random, pools: Pools, lang: str):
    """The sentence for one date intent and role ('dep', 'ret' or 'arr') and its tags."""
    kind = di.kind
    if kind == "none":
        return "", []
    group = kind
    if role == "arr":
        bank_key = f"{lang}.arrive.arr"
    elif lang == "en" and kind.startswith("rel_"):
        bank_key = "en.rel.dep"
    else:
        bank_key = f"{lang}.{group}.{role}"
    if bank_key not in B:  # e.g. English has no strict 'after'/'before': fall back to French
        raise KeyError(f"no phrasing bank {bank_key!r}")
    template = pools.pick(bank_key, B[bank_key], rng)
    tags = [f"date.{kind}.{role}"]
    values: dict = {}
    if kind in ("exact", "after", "after_strict", "until", "before", "flex") or role == "arr":
        values["d"] = fmt_date(di.a, ref, rng, lang)
        values["n"] = di.n
    elif kind == "range":
        values.update(range_phrases(di.a, di.b, ref, rng, lang))
    elif kind in ("month", "rel_next_month"):
        values["month"] = month_text(di.a.replace(day=1), ref, rng, lang)
    elif kind == "rel_weekday":
        values["wd"] = (FR_WEEKDAYS if lang == "fr" else EN_WEEKDAYS)[di.a.weekday()]
    elif kind == "rel_in":
        when = _when_fr(di) if lang == "fr" else _when_en(di)
        values.update(when=when, when_cap=when.capitalize(), en_when=when)
        if di.text in ("huit", "quinze"):
            tags.append("date.relative_idiom")
    elif kind == "fuzzy":
        values["f"] = di.text
    elif kind == "impossible":
        values["x"] = di.text
    elif kind == "duration":
        if lang == "fr":
            cap, inner = _stay_words(di.n, rng)
            values.update(stay=cap, stay_cap=cap, stay_inner=inner)
        else:
            phrase, inner = _en_stay(di.n, rng)
            values.update(stay_en=phrase, stay_en_inner=inner)
    if lang == "en" and kind.startswith("rel_"):
        values["en_when"] = _en_rel(di)
    return template.format(**values), tags


def render_stay(a: date, b: date, ref: date, rng: Random, pools: Pools, lang: str):
    """'Aller-retour du 15 au 25 février': one sentence carrying both exact dates."""
    key = f"{lang}.stay_range"
    template = pools.pick(key, B[key], rng)
    return template.format(**range_phrases(a, b, ref, rng, lang)), ["date.stay_range"]


# --- intent factories ---------------------------------------------------------------------------

EN_KINDS = frozenset(
    {"exact", "range", "month", "after", "until", "flex", "fuzzy", "duration", "none"}
    | {"rel_tomorrow", "rel_day_after", "rel_in", "rel_next_month", "rel_weekday", "rel_next_week"}
)  # fmt: skip


def add_months(first: date, months: int) -> date:
    index = first.year * 12 + first.month - 1 + months
    return date(index // 12, index % 12 + 1, 1)


def rand_date(ref: date, rng: Random, lo: int = 3, hi: int = 420) -> date:
    return ref + timedelta(days=rng.randint(lo, hi))


def rel_intent(kind: str, ref: date, rng: Random, lang: str = "fr") -> DI:
    if kind == "rel_tomorrow":
        return DI(kind, ref + timedelta(days=1))
    if kind == "rel_day_after":
        return DI(kind, ref + timedelta(days=2))
    if kind == "rel_in":
        mode = rng.choice(
            ("days", "weeks", "huit", "quinze") if lang == "fr" else ("days", "weeks")
        )
        if mode == "days":
            n = rng.choice([3, 4, 5, 6, 9, 10, 12, 20, 21, 30, 45])
            return DI(kind, ref + timedelta(days=n), n=n)
        if mode == "weeks":
            n = rng.randint(1, 8)
            return DI(kind, ref + timedelta(days=7 * n), n=n, text="semaine")
        days = 7 if mode == "huit" else 14
        return DI(kind, ref + timedelta(days=days), n=days, text=mode)
    if kind == "rel_next_month":
        return DI(kind, add_months(ref.replace(day=1), 1))
    if kind == "rel_weekday":
        return DI(kind, next_weekday(ref, rng.randrange(7)))
    if kind == "rel_next_week":
        monday = ref + timedelta(days=7 - ref.weekday())
        return DI(kind, monday, monday + timedelta(days=6))
    raise ValueError(kind)


def month_intent(ref: date, rng: Random, lo: int = 1, hi: int = 14) -> DI:
    """A month strictly after the reference month (so the window never starts in the past)."""
    return DI("month", add_months(ref.replace(day=1), rng.randint(lo, hi)))


def exact_intent(ref: date, rng: Random, lo: int = 3, hi: int = 420) -> DI:
    return DI("exact", rand_date(ref, rng, lo, hi))


def range_intent(ref: date, rng: Random, lo: int = 5, hi: int = 380, longest: int = 12) -> DI:
    start = rand_date(ref, rng, lo, hi)
    return DI("range", start, start + timedelta(days=rng.randint(2, longest)))


def anchor_intent(kind: str, ref: date, rng: Random, lo: int = 5, hi: int = 380) -> DI:
    """after / after_strict / until / before around a random date."""
    return DI(kind, rand_date(ref, rng, lo, hi))


def flex_intent(ref: date, rng: Random, lo: int = 12, hi: int = 380) -> DI:
    return DI("flex", rand_date(ref, rng, lo, hi), n=rng.choice((1, 2, 3, 4, 5, 7)))


def duration_intent(dep: date, rng: Random) -> DI:
    return DI("duration", dep, n=rng.choice((2, 3, 4, 5, 6, 7, 7, 10, 14, 14, 21)))


def fuzzy_intent(rng: Random, lang: str) -> DI:
    return DI("fuzzy", text=rng.choice(FUZZY_FR if lang == "fr" else FUZZY_EN))


def impossible_intent(rng: Random) -> DI:
    return DI("impossible", text=rng.choice(IMPOSSIBLE_FR))
