"""Scenario = the ground truth of one example; the label is derived from it, never typed."""

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from random import Random

from .contract import PROFILE_KEYS, REQUEST_KEYS


@dataclass
class Profile:
    """One explicitly described group. ``None`` means 'inherits the request-level value'."""

    pid: str
    count: int
    budget: Decimal | None = None
    dep_after: date | None = None
    arrival_before: date | None = None
    direct: str | None = None
    excluded: list[str] | None = None
    dep_before: date | None = None
    ret_after: date | None = None
    ret_before: date | None = None

    def label(self) -> dict:
        values = {
            "profile_id": self.pid,
            "traveller_count": self.count,
            "budget_per_person": self.budget,
            "departure_after": self.dep_after,
            "arrival_before": self.arrival_before,
            "direct_flight": self.direct,
            "excluded_suppliers": None if self.excluded is None else list(self.excluded),
            "departure_before": self.dep_before,
            "return_after": self.ret_after,
            "return_before": self.ret_before,
        }
        return {key: values[key] for key in PROFILE_KEYS}


@dataclass
class Scenario:
    origin: str | None = None
    destination: str | None = None
    travellers: int | None = None
    budget: Decimal | None = None
    indicative: Decimal | None = None  # "environ 500": an approximate amount, never a cap (P-B5)
    trip_type: str | None = None
    dep: tuple = (None, None)
    ret: tuple = (None, None)
    arrival_before: date | None = None
    direct: str = "any"
    excluded: list[str] = field(default_factory=list)
    profiles: list[Profile] = field(default_factory=list)

    def label(self) -> dict:
        values = {
            "destination": self.destination,
            "travellers": self.travellers,
            "budget_per_person": self.budget,
            "indicative_budget_per_person": self.indicative,
            "currency": "EUR",
            "departure_after": self.dep[0],
            "arrival_before": self.arrival_before,
            "direct_flight": self.direct,
            "excluded_suppliers": list(self.excluded),
            "profiles": [profile.label() for profile in self.profiles],
            "origin": self.origin,
            "trip_type": self.trip_type,
            "departure_before": self.dep[1],
            "return_after": self.ret[0],
            "return_before": self.ret[1],
        }
        return {key: values[key] for key in REQUEST_KEYS}


# P-B5 (decided by the user on 2026-12-04, revised the same day): "environ B" is extracted as an
# indicative amount B and the cap stays null; the application computes the cap (B + 50) in code.

# --- numbers and money ----------------------------------------------------------------------------

_UNITS = (
    "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix",
    "onze", "douze", "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf",
)  # fmt: skip
_TENS = {20: "vingt", 30: "trente", 40: "quarante", 50: "cinquante", 60: "soixante"}


def _below_100(n: int) -> str:
    if n < 20:
        return _UNITS[n]
    if n < 70:
        tens, unit = n // 10 * 10, n % 10
        if unit == 0:
            return _TENS[tens]
        return f"{_TENS[tens]} et un" if unit == 1 else f"{_TENS[tens]}-{_UNITS[unit]}"
    if n < 80:
        unit = n - 60
        return "soixante et onze" if unit == 11 else f"soixante-{_UNITS[unit]}"
    unit = n - 80
    return "quatre-vingts" if unit == 0 else f"quatre-vingt-{_UNITS[unit]}"


def fr_words(n: int) -> str:
    """French cardinal in words for 0 <= n < 10000 (with the plural rules of cent / vingt)."""
    if not 0 <= n < 10_000:
        raise ValueError(n)
    if n == 0:
        return "zéro"
    parts = []
    thousands, rest = divmod(n, 1000)
    if thousands:
        parts.append("mille" if thousands == 1 else f"{fr_words(thousands)} mille")
    hundreds, below = divmod(rest, 100)
    if hundreds:
        parts.append(
            "cent" if hundreds == 1 else f"{_UNITS[hundreds]} cent{'s' if not below else ''}"
        )
    if below:
        parts.append(_below_100(below))  # "quatre-vingts" keeps its s: it ends the number
    return " ".join(parts)


def money(value: Decimal, lang: str, rng: Random, words_ok: bool = False) -> tuple[str, list[str]]:
    """An amount of euros as people write it. Returns the text and its tags."""
    tags: list[str] = []
    whole = value == value.to_integral_value()
    amount = int(value)
    if words_ok and lang == "fr" and whole and amount % 10 == 0 and 10 <= amount < 10_000:
        tags.append("budget.in_words")
        return f"{fr_words(amount)} euros", tags
    if whole:
        if amount >= 1000:
            separators = (" ", "\u202f", "\u00a0", "") if lang == "fr" else (",", "")
            digits = f"{amount:,}".replace(",", rng.choice(separators))
            tags.append("budget.thousands")
        else:
            digits = str(amount)
        if rng.random() < 0.08:
            digits += ",00" if lang == "fr" else ".00"
    else:
        tags.append("budget.decimal")
        digits = f"{value:.2f}".replace(".", "," if lang == "fr" else ".")
    suffix_pool = {
        "fr": (" €", " €", " euros", " euros", "€", " EUR", " eur"),
        "en": (" EUR", " euros", " €", "€", " euro"),
    }[lang]
    suffix = rng.choice(suffix_pool)
    if rng.random() < 0.04:
        return f"€{digits}", tags
    return f"{digits}{suffix}", tags


def de_(place: str) -> str:
    """'de Lyon' / "d'Alger": the French contraction before a vowel."""
    return f"d'{place}" if place[0].lower() in "aeiouyéèêâîôû" else f"de {place}"
