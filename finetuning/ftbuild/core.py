"""Example assembly: ground-truth scenario + render plan -> text, label, tags, messages."""

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from random import Random

from . import dates as D
from .banks import IDIOMS_EN, IDIOMS_FR
from .contract import capture_messages, parse, serialise, status_of
from .lexicon import CORE_PLACES, PLACES, SUPPLIERS
from .pools import Pools
from .render import (
    Clause,
    apply_style,
    compose,
    r_budget,
    r_direct,
    r_extra,
    r_frames,
    r_route,
    r_suppliers,
    r_travellers,
    r_trip,
)
from .rules import policies_for
from .rules import rationale as explain
from .scenario import Scenario


def cycle(rng: Random, options):
    """Round-robin over the recipe's example index, so small splits still see every variant."""
    index = getattr(rng, "example_index", None)
    return options[index % len(options)] if index is not None else rng.choice(options)


def weighted(rng: Random, pairs):
    total = sum(weight for _, weight in pairs)
    pick = rng.uniform(0, total)
    for value, weight in pairs:
        pick -= weight
        if pick <= 0:
            return value
    return pairs[-1][0]


def place_pool(split: str) -> list[str]:
    extra = {
        "train": PLACES["train"],
        "validation": PLACES["validation"] * 2 + PLACES["train"][:12],
        "test": PLACES["test"] * 2,
    }[split]
    return [*CORE_PLACES * 3, *extra]


def supplier_pool(split: str) -> list[str]:
    return {
        "train": list(SUPPLIERS["train"]),
        "validation": [*SUPPLIERS["validation"], *SUPPLIERS["train"][:8]],
        "test": list(SUPPLIERS["test"]),
    }[split]


SUPPLIER_POOLS = {split: supplier_pool(split) for split in ("train", "validation", "test")}


class Unsatisfied(Exception):
    """A recipe asked for a tag (``?any:a|b``) that the drawn phrasings did not produce."""


@dataclass
class Plan:
    """How each slot of the scenario is worded."""

    route: bool = True
    trav: tuple = ("count", {})
    budget: tuple = ("pp", {})
    dep: D.DI = D.NONE
    ret: D.DI = D.NONE
    arr: D.DI = D.NONE
    stay: bool = False
    trip: str = "none"
    direct: str = "silent"
    supp: tuple = ("none", {})
    extras: list = field(default_factory=list)
    extra_clauses: list = field(default_factory=list)  # Clause or callable(rng, pools, lang)
    pre: list = field(default_factory=list)  # callables run before rendering
    intro: bool = False
    outro: bool = False
    style: str = "plain"
    suppress: set = field(default_factory=set)
    tags: list = field(default_factory=list)
    policy: list = field(default_factory=list)
    rationale: str = ""


@dataclass
class Example:
    id: str = field(default="", init=False)
    split: str
    category: str
    recipe: str
    ref: date
    lang: str
    text: str
    scenario: Scenario
    tags: list
    policy: list
    rationale: str
    templates: list
    style: str
    dep_kind: str = ""
    ret_kind: str = ""
    label: dict = field(default_factory=dict)
    assistant: str = ""
    messages: list = field(default_factory=list)
    status: str = ""
    missing: tuple = ()
    errors: tuple = ()


# --- plain scenario -------------------------------------------------------------------------------

TRAVELLER_WEIGHTS = (
    (1, 8), (2, 30), (3, 15), (4, 15), (5, 8), (6, 7), (7, 3), (8, 4), (9, 2), (10, 3),
    (12, 2), (15, 1), (20, 1),
)  # fmt: skip
BASE_BUDGETS = (90, 100, 120, 150, 180, 200, 220, 250, 300, 350, 400, 450, 500, 600, 700, 800,
                900, 1000, 1200, 1500, 2000)  # fmt: skip


def random_budget(rng: Random) -> Decimal:
    value = Decimal(rng.choice(BASE_BUDGETS))
    roll = rng.random()
    if roll < 0.18:
        value += Decimal(rng.choice((5, 10, 15, 20, 25, 30, 40, 45)))
    elif roll < 0.24:
        value += Decimal(rng.choice(("0.5", "0.9", "0.99", "0.50", "0.90")))
    return value


def pick_dep(rng: Random, ref: date, lang: str) -> D.DI:
    kind = weighted(
        rng,
        [("exact", 40), ("range", 14), ("month", 10), ("after", 6), ("until", 4), ("flex", 4),
         ("rel", 10), ("fuzzy", 2), ("none", 6)],
    )  # fmt: skip
    if kind == "exact":
        return D.exact_intent(ref, rng)
    if kind == "range":
        return D.range_intent(ref, rng)
    if kind == "month":
        return D.month_intent(ref, rng)
    if kind in ("after", "until"):
        return D.anchor_intent(kind, ref, rng)
    if kind == "flex":
        return D.flex_intent(ref, rng)
    if kind == "rel":
        rel = rng.choice(("rel_tomorrow", "rel_day_after", "rel_in", "rel_in", "rel_next_month",
                          "rel_weekday", "rel_next_week"))  # fmt: skip
        return D.rel_intent(rel, ref, rng, lang)
    if kind == "fuzzy":
        return D.fuzzy_intent(rng, lang)
    return D.NONE


def make_ret(dep: D.DI, rng: Random, ref: date, kind: str | None = None) -> D.DI:
    """A return intent that comes after the outbound window."""
    low, high = D.window(dep)
    anchor = high or low or ref + timedelta(days=45)
    kind = kind or weighted(
        rng,
        [("exact", 45), ("range", 15), ("month", 10), ("after", 5), ("until", 8),
         ("duration", 12), ("none", 5)],
    )  # fmt: skip
    if kind == "duration" and dep.kind not in D.EXACT_KINDS:
        kind = "exact"
    if kind == "exact":
        return D.DI("exact", anchor + timedelta(days=rng.randint(2, 25)))
    if kind == "range":
        start = anchor + timedelta(days=rng.randint(2, 15))
        return D.DI("range", start, start + timedelta(days=rng.randint(2, 8)))
    if kind == "month":
        return D.DI("month", D.add_months(anchor.replace(day=1), rng.randint(1, 3)))
    if kind == "after":
        return D.DI("after", anchor + timedelta(days=rng.randint(2, 20)))
    if kind == "until":
        return D.DI("until", anchor + timedelta(days=rng.randint(5, 40)))
    if kind == "duration":
        return D.duration_intent(dep.a, rng)
    return D.NONE


def plain(rng: Random, split: str, ref: date, lang: str) -> tuple[Scenario, Plan]:
    """A realistic, complete request. Recipes then break one thing at a time."""
    sc, plan = Scenario(), Plan()
    places = place_pool(split)
    sc.origin = rng.choice(places)
    sc.destination = rng.choice([p for p in places if p != sc.origin])
    n = weighted(rng, TRAVELLER_WEIGHTS)
    sc.travellers = n
    idioms = IDIOMS_FR if lang == "fr" else IDIOMS_EN
    roll = rng.random()
    if n == 1:
        plan.trav = ("solo", {})
    elif roll < 0.60:
        plan.trav = ("count", {"style": rng.choice(("digit", "digit", "digit", "word"))})
    elif roll < 0.74 and n in idioms:
        plan.trav = ("idiom", {})
    elif roll < 0.82 and n >= 3:
        children = rng.randint(1, min(4, n - 1))
        plan.trav = ("arith", {"adults": n - children, "children": children})
    elif roll < 0.88:
        plan.trav = ("group", {"style": rng.choice(("digit", "word"))})
    else:
        plan.trav = ("count", {"style": "digit"})
    sc.budget = random_budget(rng)
    plan.budget = ("solo" if n == 1 and rng.random() < 0.5 else "pp", {})

    mode = weighted(rng, [("round", 50), ("one_way", 28), ("none", 22)])
    dep = pick_dep(rng, ref, lang)
    ret = D.NONE
    if mode == "round":
        sc.trip_type = "round_trip"
        ret = make_ret(dep, rng, ref) if rng.random() < 0.85 else D.NONE
        if ret.kind == "none":
            plan.trip = rng.choice(("open_return", "round"))
        else:
            plan.trip = "round" if rng.random() < 0.55 else "none"
    elif mode == "one_way":
        sc.trip_type, plan.trip = "one_way", "one_way"
    plan.dep, plan.ret = dep, ret
    if dep.kind == "exact" and ret.kind == "exact" and rng.random() < 0.2:
        plan.stay = True
    sc.dep, sc.ret = D.window(dep), D.window(ret)
    high = sc.dep[1]
    if high and rng.random() < 0.07:
        plan.arr = D.DI("exact", high + timedelta(days=rng.randint(0, 3)))
        sc.arrival_before = plan.arr.a

    plan.direct = weighted(
        rng, [("silent", 52), ("any_stated", 12), ("preferred", 18), ("required", 18)]
    )
    sc.direct = plan.direct if plan.direct in ("required", "preferred") else "any"
    if rng.random() < 0.28:
        names = rng.sample(SUPPLIER_POOLS[split], rng.choice((1, 1, 2, 3)))
        sc.excluded = list(names)
        plan.supp = ("list", {"names": names})
    plan.intro, plan.outro = rng.random() < 0.40, rng.random() < 0.25
    return sc, plan


# --- assembly -------------------------------------------------------------------------------------


def _date_clauses(plan: Plan, ref: date, rng: Random, pools: Pools, lang: str) -> list[Clause]:
    clauses: list[Clause] = []
    if plan.stay:
        text, tags = D.render_stay(plan.dep.a, plan.ret.a, ref, rng, pools, lang)
        return [Clause(text, "dates", tags=tags)]
    for role, di in (("dep", plan.dep), ("ret", plan.ret)):
        text, tags = D.render(di, role, ref, rng, pools, lang)
        if text:
            clauses.append(Clause(text, "dates", tags=tags))
    return clauses


def field_tags(sc: Scenario) -> list[str]:
    """Tags describing the label value of every field: they feed the coverage matrix."""
    tags = [
        f"field.origin.{'set' if sc.origin else 'null'}",
        f"field.destination.{'set' if sc.destination else 'null'}",
        f"field.travellers.{'set' if sc.travellers else 'null'}",
        f"field.budget.{'set' if sc.budget else 'null'}",
        f"field.trip_type.{sc.trip_type or 'null'}",
        f"field.direct_flight.{sc.direct}",
        f"field.excluded.{min(len(sc.excluded), 3)}",
        f"field.profiles.{len(sc.profiles) if sc.profiles else 0}",
        f"field.departure.{'closed' if all(sc.dep) else 'open' if any(sc.dep) else 'null'}",
        f"field.return.{'closed' if all(sc.ret) else 'open' if any(sc.ret) else 'null'}",
        f"field.arrival_before.{'set' if sc.arrival_before else 'null'}",
    ]
    return tags


def assemble(
    rng: Random,
    split: str,
    category: str,
    recipe: str,
    ref: date,
    lang: str,
    sc: Scenario,
    plan: Plan,
) -> Example:
    pools = Pools(split)
    clauses: list[Clause] = []
    for hook in plan.pre:  # may change the scenario and the plan, and add clauses
        clauses += hook(sc, plan, rng, pools, ref, lang)
    sup = plan.suppress
    if plan.route:
        clauses += r_route(sc, rng, pools, lang)
    if "trav" not in sup:
        clauses += r_travellers(sc, rng, pools, lang, plan.trav[0], **plan.trav[1])
    if "budget" not in sup:
        clauses += r_budget(sc, rng, pools, lang, plan.budget[0], **plan.budget[1])
    if "dates" not in sup:
        clauses += _date_clauses(plan, ref, rng, pools, lang)
    if "arr" not in sup and plan.arr.kind != "none":
        text, tags = D.render(plan.arr, "arr", ref, rng, pools, lang)
        clauses.append(Clause(text, "dates", tags=tags))
    if "trip" not in sup:
        clauses += r_trip(rng, pools, lang, plan.trip)
    if "direct" not in sup:
        clauses += r_direct(rng, pools, lang, plan.direct)
    if "supp" not in sup:
        mode, params = plan.supp
        clauses += r_suppliers(rng, pools, lang, mode, params.get("names", []), params.get("trap"))
    for kind, values in plan.extras:
        clauses += r_extra(rng, pools, lang, kind, **values)
    for item in plan.extra_clauses:
        clauses += item(rng, pools, lang) if callable(item) else [item]
    clauses += r_frames(rng, pools, lang, plan.intro, plan.outro)
    if not clauses:
        raise ValueError("an example needs at least one clause")
    ordered = compose(clauses, rng)
    tags = [t for clause in ordered for t in clause.tags]
    text = apply_style(ordered, sc, rng, plan.style, lang).strip()
    requirements = [t for t in plan.tags if t.startswith("?any:")]
    plan_tags = [t for t in plan.tags if not t.startswith("?any:")]
    for requirement in requirements:
        if not set(requirement[5:].split("|")) & set(tags + plan_tags):
            raise Unsatisfied(requirement)
    all_tags = sorted(
        {
            *tags,
            *plan_tags,
            *field_tags(sc),
            f"lang.{lang}",
            f"style.{plan.style}",
            f"category.{category}",
            f"recipe.{recipe}",
        }
    )
    example = Example(
        split=split,
        category=category,
        recipe=recipe,
        ref=ref,
        lang=lang,
        text=text,
        scenario=sc,
        tags=all_tags,
        policy=sorted({*plan.policy, *policies_for(all_tags)}),
        rationale=explain(all_tags, plan.rationale),
        templates=sorted(set(pools.used)),
        style=plan.style,
        dep_kind=plan.dep.kind,
        ret_kind=plan.ret.kind,
    )
    finalise(example)
    return example


def finalise(example: Example) -> None:
    """Serialise the label, validate it with the production contract, capture the messages."""
    example.label = example.scenario.label()
    example.assistant = serialise(example.label)
    draft = parse(example.assistant)  # the real TravelRequestDraft validation
    if draft.travellers != example.scenario.travellers:
        raise AssertionError("travellers changed during serialisation")
    example.status, example.missing, example.errors = status_of(draft, example.ref)
    messages = capture_messages(example.text, example.ref)
    example.messages = [
        messages[0],
        messages[1],
        {"role": "assistant", "content": example.assistant},
    ]


_WHITESPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    return _WHITESPACE.sub(" ", text.casefold()).strip()
