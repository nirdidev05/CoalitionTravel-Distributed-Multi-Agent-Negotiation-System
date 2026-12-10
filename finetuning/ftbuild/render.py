"""Slot renderers, sentence composition and surface-style transforms.

Every renderer takes the ground-truth scenario and returns clauses. A style transform
that touches text a label copies verbatim (lower-casing, accent stripping) also rewrites
the label's copy, so "copy place names exactly as written" stays true.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from random import Random

from .banks import (
    CONNECTORS_EN,
    CONNECTORS_FR,
    IDIOMS_EN,
    IDIOMS_FR,
    B,
)
from .lexicon import EN_NUMBERS, FR_NUMBERS
from .pools import Pools
from .scenario import Scenario, de_, money

_SINGULAR = {
    "personnes": "personne", "voyageurs": "voyageur", "voyageuses": "voyageuse",
    "adultes": "adulte", "enfants": "enfant", "ados": "ado", "amis": "ami",
    "collègues": "collègue", "cousins": "cousin", "membres": "membre", "élèves": "élève",
    "randonneurs": "randonneur", "grands": "grand", "petits": "petit", "stagiaires": "stagiaire",
    "mineurs": "mineur", "parents": "parent", "jeunes": "jeune", "seniors": "senior",
    "passengers": "passenger", "travellers": "traveller", "adults": "adult",
    "children": "child", "kids": "kid", "teenagers": "teenager", "friends": "friend",
    "colleagues": "colleague", "students": "student", "interns": "intern",
    "grown-ups": "grown-up", "people": "person", "members": "member",
}  # fmt: skip
_ONE_PLURAL = re.compile(
    r"(?<![\d.,])\b1 (" + "|".join(sorted(_SINGULAR, key=len, reverse=True)) + r")\b"
)


def fix_singular(text: str) -> str:
    """'1 adultes' -> '1 adulte': the count of a templated sentence may be one."""
    return _ONE_PLURAL.sub(lambda match: f"1 {_SINGULAR[match.group(1)]}", text)


@dataclass
class Clause:
    text: str
    slot: str
    free: bool = False  # filler text that typo noise may touch
    tags: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.text = fix_singular(self.text)


def cap_first(text: str) -> str:
    for index, char in enumerate(text):
        if char.isalpha():
            return text[:index] + char.upper() + text[index + 1 :]
        if char.isdigit():
            return text
    return text


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _entry(entry) -> tuple[str, list[str]]:
    if isinstance(entry, tuple):
        return entry[0], list(entry[1])
    return entry, []


def _pick(pools: Pools, key: str, rng: Random) -> tuple[str, list[str]]:
    return _entry(pools.pick(key, B[key], rng))


def number_text(n: int, lang: str, style: str) -> str:
    words = (FR_NUMBERS if lang == "fr" else EN_NUMBERS).get(n)
    if style == "word" and words:
        return words
    if style == "both" and words:
        return f"{words} ({n})"
    return str(n)


# --- route --------------------------------------------------------------------------------------


def _ambiguous_dash(template: str, origin: str | None, destination: str | None) -> bool:
    """'Saint-Denis-Lyon' cannot be read: a bare dash between two places is ambiguous when one
    of them already contains a hyphen."""
    bare = "{O}-{D}" in template or "{O}\u2013{D}" in template
    return bare and any("-" in place for place in (origin, destination) if place)


def r_route(sc: Scenario, rng: Random, pools: Pools, lang: str) -> list[Clause]:
    origin, destination = sc.origin, sc.destination
    if origin and destination:
        key, tag = f"{lang}.route.both", "route.both"
    elif destination:
        key, tag = f"{lang}.route.dest", "route.dest_only"
    elif origin:
        key, tag = f"{lang}.route.origin", "route.origin_only"
    else:
        return []
    for _ in range(40):
        template, tags = _pick(pools, key, rng)
        if not _ambiguous_dash(template, origin, destination):
            break
        pools.used.pop()  # the rejected phrasing was not used
    else:
        raise ValueError("no unambiguous route phrasing")
    text = template.format(O=origin or "", D=destination or "", de_O=de_(origin) if origin else "")
    return [Clause(cap_first(text), "route", tags=[tag, *tags])]


# --- travellers ---------------------------------------------------------------------------------


def r_travellers(
    sc: Scenario, rng: Random, pools: Pools, lang: str, mode: str, **params
) -> list[Clause]:
    """``mode``: count solo idiom arith dont group approx correction oor none."""
    n = sc.travellers
    tags = [f"travellers.{mode}"]
    if mode == "none":
        return []
    if mode == "solo":
        template, extra = _pick(pools, f"{lang}.trav.solo", rng)
        return [Clause(cap_first(template), "trav", tags=tags + extra)]
    if mode == "idiom":
        table = IDIOMS_FR if lang == "fr" else IDIOMS_EN
        idiom = rng.choice(table[n])
        template, extra = _pick(pools, f"{lang}.trav.idiom_wrap", rng)
        return [
            Clause(
                cap_first(template.format(x=idiom, X=cap_first(idiom))),
                "trav",
                tags=tags + extra,
            )
        ]
    if mode == "arith":
        adults, children = params["adults"], params["children"]
        template, extra = _pick(pools, f"{lang}.trav.arith", rng)
        text = template.format(a=adults, c=children)
        if lang == "fr" and params.get("ages"):
            text = text[:-1] + f", les enfants ont {params['ages']} ans."
            extra.append("distractor.age")
        return [Clause(cap_first(text), "trav", tags=tags + extra)]
    if mode == "dont":
        template, extra = _pick(pools, "fr.trav.dont", rng)
        return [
            Clause(
                cap_first(template.format(n=params["total_text"], c=params["children"])),
                "trav",
                tags=tags + extra,
            )
        ]
    if mode == "group":
        template, extra = _pick(pools, f"{lang}.trav.group", rng)
        value = number_text(n, lang, params.get("style", "digit"))
        return [Clause(cap_first(template.format(n=value)), "trav", tags=tags + extra)]
    if mode == "approx":
        template, extra = _pick(pools, f"{lang}.trav.approx", rng)
        text = template.format(n=params["guess"], a=params["low"], b=params["high"])
        return [Clause(cap_first(text), "trav", tags=tags + extra)]
    if mode == "correction":
        template, extra = _pick(pools, f"{lang}.trav.correction", rng)
        style = params.get("style", "digit")
        text = template.format(
            m=number_text(params["old"], lang, style), n=number_text(n, lang, style)
        )
        return [Clause(cap_first(text), "trav", tags=tags + extra)]
    # count / oor
    style = params.get("style", "digit")
    value = params.get("value", n)
    template, extra = _pick(pools, f"{lang}.trav.count", rng)
    text = template.format(n=number_text(value, lang, style))
    return [Clause(cap_first(text), "trav", tags=tags + [f"travellers.style_{style}", *extra])]


# --- budget -------------------------------------------------------------------------------------


def r_budget(
    sc: Scenario, rng: Random, pools: Pools, lang: str, mode: str, **params
) -> list[Clause]:
    """``mode``: pp solo approx range total foreign distractor vague correction none."""
    if mode == "none":
        return []
    tags = [f"budget.{mode}"]
    if mode == "vague":
        template, extra = _pick(pools, f"{lang}.budget.vague", rng)
        return [Clause(template, "budget", tags=tags + extra)]
    if mode == "foreign":
        template, extra = _pick(pools, f"{lang}.budget.foreign", rng)
        return [Clause(cap_first(template.format(x=params["amount"])), "budget", tags=tags + extra)]
    value = params.get("shown", sc.budget)
    text, money_tags = money(value, lang, rng, words_ok=params.get("words", False))
    if mode == "solo" and f"{lang}.budget.solo" in B:
        template, extra = _pick(pools, f"{lang}.budget.solo", rng)
        return [
            Clause(cap_first(template.format(m=text)), "budget", tags=tags + money_tags + extra)
        ]
    if mode == "pp":
        template, extra = _pick(pools, f"{lang}.budget.pp", rng)
        return [
            Clause(cap_first(template.format(m=text)), "budget", tags=tags + money_tags + extra)
        ]
    if mode == "approx":
        template, extra = _pick(pools, f"{lang}.budget.approx", rng)
        return [
            Clause(cap_first(template.format(m=text)), "budget", tags=tags + money_tags + extra)
        ]
    if mode == "range":
        low_text, _ = money(params["low"], lang, rng)
        template, extra = _pick(pools, "fr.budget.range", rng)
        return [
            Clause(
                cap_first(template.format(m=text, lo=low_text)),
                "budget",
                tags=tags + money_tags + extra,
            )
        ]
    if mode == "total":
        template, extra = _pick(pools, f"{lang}.budget.total", rng)
        return [Clause(cap_first(template.format(mt=text)), "budget", tags=tags + extra)]
    if mode == "distractor":
        template, extra = _pick(pools, "fr.budget.distractor", rng)
        return [Clause(cap_first(template.format(m=text)), "budget", tags=tags + extra)]
    if mode == "correction":
        old_text, _ = money(params["old"], lang, rng)
        template, extra = _pick(pools, "fr.budget.correction", rng)
        return [
            Clause(
                cap_first(template.format(m=text, m0=old_text)),
                "budget",
                tags=tags + money_tags + extra,
            )
        ]
    raise ValueError(mode)


# --- trip type, direct flight, suppliers -------------------------------------------------------------


def r_trip(rng: Random, pools: Pools, lang: str, mode: str) -> list[Clause]:
    """``mode``: round one_way open_return negated none."""
    if mode == "none":
        return []
    key = {
        "round": f"{lang}.trip.round",
        "one_way": f"{lang}.trip.one_way",
        "open_return": f"{lang}.trip.open_return",
        "negated": "fr.trip.negated",
    }[mode]
    template, tags = _pick(pools, key, rng)
    return [Clause(template, "trip", tags=[f"trip.{mode}", *tags])]


def r_direct(rng: Random, pools: Pools, lang: str, mode: str) -> list[Clause]:
    """``mode``: required preferred any_stated prefer_stops silent."""
    if mode == "silent":
        return []
    template, tags = _pick(pools, f"{lang}.direct.{mode}", rng)
    return [Clause(template, "direct", tags=[f"direct.{mode}", *tags])]


def r_suppliers(
    rng: Random, pools: Pools, lang: str, mode: str, names: list[str], trap: str | None = None
) -> list[Clause]:
    """``mode``: list trap dup dup_case none."""
    if mode == "none":
        return []
    if mode == "list":
        key = f"{lang}.supp.{len(names)}"
        template, tags = _pick(pools, key, rng)
        values = {f"S{i + 1}": name for i, name in enumerate(names)}
        values["S"] = names[0]
        return [Clause(cap_first(template.format(**values)), "supp", tags=["supplier.list", *tags])]
    if mode == "trap":
        template, tags = _pick(pools, f"{lang}.supp.trap", rng)
        return [Clause(cap_first(template.format(S=trap)), "supp", tags=["supplier.trap", *tags])]
    if mode in ("dup", "dup_case"):
        key = "fr.supp.dup" if mode == "dup" else "fr.supp.dup_case"
        template, tags = _pick(pools, key, rng)
        text = template.format(S=names[0], s=names[0].lower())
        return [Clause(cap_first(text), "supp", tags=[f"supplier.{mode}", *tags])]
    raise ValueError(mode)


# --- extras and frames --------------------------------------------------------------------------


def r_extra(rng: Random, pools: Pools, lang: str, kind: str, **values) -> list[Clause]:
    """``kind``: unsupported personal_date personal_place injection ramble offtopic."""
    key = f"{lang}.extra.{kind}" if f"{lang}.extra.{kind}" in B else f"fr.extra.{kind}"
    if kind == "offtopic":
        key = f"{lang}.offtopic"
    template, tags = _pick(pools, key, rng)
    text = template.format(**{"k": values.get("k", 3), **values})
    free = kind in ("unsupported", "ramble")
    return [Clause(cap_first(text), "extra", free=free, tags=[f"extra.{kind}", *tags])]


def r_frames(rng: Random, pools: Pools, lang: str, intro: bool, outro: bool) -> list[Clause]:
    clauses = []
    if intro:
        text, _ = _pick(pools, f"{lang}.intro", rng)
        clauses.append(Clause(text, "intro", free=True))
    if outro:
        text, _ = _pick(pools, f"{lang}.outro", rng)
        clauses.append(Clause(text, "outro", free=True))
    return clauses


# --- composition and style ----------------------------------------------------------------------


def compose(clauses: list[Clause], rng: Random) -> list[Clause]:
    """Order the clauses like a person would: intro, then the facts, then the closing line."""
    intro = [c for c in clauses if c.slot == "intro"]
    outro = [c for c in clauses if c.slot == "outro"]
    middle = [c for c in clauses if c.slot not in ("intro", "outro")]
    rng.shuffle(middle)
    route = [c for c in middle if c.slot == "route"]
    if route and rng.random() < 0.7:
        middle.remove(route[0])
        middle.insert(0, route[0])
        trip = [c for c in middle if c.slot == "trip"]
        if trip and rng.random() < 0.5:
            middle.remove(trip[0])
            middle.insert(1, trip[0])
    return [*intro, *middle, *outro]


def join(clauses: list[Clause], rng: Random, lang: str, style: str) -> str:
    connectors = CONNECTORS_FR if lang == "fr" else CONNECTORS_EN
    parts = []
    for index, clause in enumerate(clauses):
        text = clause.text
        if (
            style == "plain"
            and index > 0
            and clause.slot in ("budget", "dates", "trip", "direct", "trav")
            and rng.random() < 0.08
            and text[:1].isalpha()
        ):
            text = rng.choice(connectors) + text[0].lower() + text[1:]
        parts.append(text)
    glue = " "
    if style == "spacing":
        glue = rng.choice(("  ", " ", "  ", "\n"))
    return glue.join(parts)


def _typo(word: str, rng: Random) -> str:
    if len(word) < 6 or not word.isalpha():
        return word
    position = rng.randrange(1, len(word) - 2)
    if rng.random() < 0.6:
        return word[:position] + word[position + 1] + word[position] + word[position + 2 :]
    return word[:position] + word[position + 1 :]


def noisy(text: str, rng: Random, count: int) -> str:
    words = text.split(" ")
    candidates = [i for i, word in enumerate(words) if len(word) >= 6 and word.isalpha()]
    rng.shuffle(candidates)
    for index in candidates[:count]:
        words[index] = _typo(words[index], rng)
    return " ".join(words)


def apply_style(clauses: list[Clause], sc: Scenario, rng: Random, style: str, lang: str) -> str:
    """Join the clauses and apply one surface style; keep verbatim label strings in sync."""
    if style == "typos":
        for clause in clauses:
            if clause.free:
                clause.text = noisy(clause.text, rng, 1)
    if style == "caps":
        for clause in clauses:
            if clause.slot in ("direct", "trip"):
                clause.text = clause.text.upper()
    text = join(clauses, rng, lang, style)
    if style in ("sms", "noaccent"):
        transform = str.lower if style == "sms" else strip_accents
        text = transform(text)
        if style == "sms":
            text = text.rstrip(".")
        sc.origin = transform(sc.origin) if sc.origin else None
        sc.destination = transform(sc.destination) if sc.destination else None
        sc.excluded = [transform(name) for name in sc.excluded]
        for profile in sc.profiles:
            if profile.excluded is not None:
                profile.excluded = [transform(name) for name in profile.excluded]
    return text
