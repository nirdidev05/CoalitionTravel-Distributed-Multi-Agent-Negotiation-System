"""Recipes for categories 3 (profiles and preferences) and 4 (places and budgets)."""

from decimal import Decimal
from random import Random

from . import dates as D
from .core import SUPPLIER_POOLS, Plan, cycle, make_ret, place_pool, plain
from .lexicon import ALIASES, CODES, CORE_PLACES, PLACES
from .profiles import CASES
from .recipes_a import set_dates, set_trav
from .render import Clause, _pick, cap_first, r_budget, r_route, r_suppliers, strip_accents
from .scenario import Scenario

# --- category 3: profiles and preferences -----------------------------------------------------

SUPPRESS = {
    "budget_split": {"trav", "budget"},
    "direct_split": {"trav", "direct"},
    "supplier_split": {"trav", "supp"},
    "date_override": {"trav", "dates", "trip", "arr"},
    "three_groups": {"trav", "budget"},
    "families_same": {"trav"},
    "remainder": {"trav", "budget"},
    "same_needs": {"trav"},
    "ambiguous_count": {"trav"},
}


def clear_slots(sc: Scenario, plan: Plan, slots: set) -> None:
    """Reset the scenario values of slots that a profile case will word and set itself."""
    if "trav" in slots:
        sc.travellers = None
        if plan.budget[0] == "solo":
            plan.budget = ("pp", {})
    if "budget" in slots:
        sc.budget = None
    if "direct" in slots:
        sc.direct = "any"
    if "supp" in slots:
        sc.excluded = []
    if "dates" in slots:
        sc.dep, sc.ret = (None, None), (None, None)
        plan.dep = plan.ret = D.NONE
        plan.stay = False
    if "arr" in slots:
        sc.arrival_before = None
    if "trip" in slots:
        sc.trip_type = None


def profile_recipe(case: str):
    def build(rng, split, ref, lang):
        sc, plan = plain(rng, split, ref, lang)

        def pre(sc, plan, rng, pools, ref, lang):
            clear_slots(sc, plan, SUPPRESS[case])
            result = CASES[case](sc, rng, pools, ref, lang, SUPPLIER_POOLS)
            if result.suppress != SUPPRESS[case]:
                raise AssertionError(f"suppress set of {case} drifted")
            plan.suppress |= result.suppress
            if not result.total_stated:
                # Only the size of the exceptional group is written: say the total in the
                # ordinary head-count sentence, as the label (total and rest of the group) needs.
                plan.suppress.discard("trav")
                plan.trav = ("count", {"style": rng.choice(("digit", "digit", "digit", "word"))})
            plan.tags += result.tags
            plan.policy += result.policy
            plan.rationale = result.rationale
            return result.clauses

        plan.pre.append(pre)
        return sc, plan, ref

    return build


def pref_direct(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    modes = ["required", "preferred", "any_stated", "required", "preferred", "any_stated"]
    if lang == "fr":
        modes += ["prefer_stops", "prefer_stops"]
    mode = cycle(rng, modes)
    plan.direct = mode
    sc.direct = mode if mode in ("required", "preferred") else "any"
    if rng.random() < 0.5:  # half of them must use a negated, soft or unrepresentable wording
        plan.tags.append(
            "?any:direct.negated_form|direct.negated_requirement|direct.soft|direct.unrepresentable"
        )
        if mode == "prefer_stops":
            plan.policy.append("P-F1")
    return sc, plan, ref


def pref_suppliers(rng, split, ref, lang, only=None):
    sc, plan = plain(rng, split, ref, lang)
    pool = SUPPLIER_POOLS[split]
    variants = ["list", "trap", "trap_list"] + (["dup", "dup_case"] if lang == "fr" else [])
    variant = cycle(rng, tuple(v for v in variants if only is None or v in only))
    if variant == "list":
        names = rng.sample(pool, rng.choice((1, 1, 2, 2, 3)))
        sc.excluded, plan.supp = list(names), ("list", {"names": names})
    elif variant == "trap":
        sc.excluded, plan.supp = [], ("trap", {"trap": rng.choice(pool)})
    elif variant == "trap_list":
        mentioned, excluded = rng.sample(pool, 2)
        sc.excluded, plan.supp = [excluded], ("list", {"names": [excluded]})
        plan.extra_clauses.append(
            lambda rng, pools, lang, s=mentioned: r_suppliers(rng, pools, lang, "trap", [], trap=s)
        )
    else:
        name = rng.choice(pool)
        sc.excluded, plan.supp = [name], (variant, {"names": [name]})
    return sc, plan, ref


def pref_combined(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    mode = rng.choice(("required", "preferred", "any_stated"))
    plan.direct = mode
    sc.direct = mode if mode in ("required", "preferred") else "any"
    names = rng.sample(SUPPLIER_POOLS[split], rng.choice((1, 2, 3)))
    sc.excluded, plan.supp = list(names), ("list", {"names": names})
    dep = D.exact_intent(ref, rng, 10, 330)
    set_dates(sc, plan, dep, make_ret(dep, rng, ref, kind="exact"), trip="round")
    plan.tags.append("pref.combined")
    return sc, plan, ref


# --- category 4: places ------------------------------------------------------------------------------

SURFACES = {
    "Lyon": (("LYS", "place.code"), ("Lyons", "place.alias")),
    "Marseille": (("MRS", "place.code"), ("Marseilles", "place.alias")),
    "Alger": (("ALG", "place.code"), ("Algiers", "place.alias"), ("Argel", "place.alias")),
}
KNOWN = (
    {strip_accents(p).lower() for p in (*CORE_PLACES, *sum(PLACES.values(), ()))}
    | {alias.lower() for aliases in ALIASES.values() for alias in aliases}
    | {code.lower() for code in CODES.values()}
)


def typo(place: str, rng: Random) -> str:
    positions = [
        i for i in range(1, len(place) - 1) if place[i].isalpha() and place[i - 1].isalpha()
    ]
    for _ in range(60):
        i = rng.choice(positions)
        kind = rng.choice(("drop", "double", "swap"))
        if kind == "drop":
            mutated = place[:i] + place[i + 1 :]
        elif kind == "double":
            mutated = place[:i] + place[i] + place[i:]
        else:
            mutated = place[:i] + place[i + 1] + place[i] + place[i + 2 :]
        if mutated != place and len(mutated) >= 3 and strip_accents(mutated).lower() not in KNOWN:
            return mutated
    return place + place[-1]


def multiword_pool(split: str) -> list[str]:
    pool = {
        "train": PLACES["train"],
        "validation": (*PLACES["validation"], *PLACES["train"]),
        "test": PLACES["test"],
    }[split]
    return [p for p in pool if " " in p or "-" in p]


def two_places(rng: Random, split: str, pool=None):
    pool = pool or place_pool(split)
    origin = rng.choice(pool)
    return origin, rng.choice([p for p in pool if p != origin])


def l_route_formats(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    plan.tags.append("place.plain")
    return sc, plan, ref


def l_alias_code(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    first, second = rng.sample(CORE_PLACES, 2)

    def surface(name):
        if rng.random() < 0.25:
            return name, None
        return rng.choice(SURFACES[name])

    sc.origin, tag_o = surface(first)
    sc.destination, tag_d = surface(second)
    plan.tags += [t for t in (tag_o, tag_d) if t] + ["?any:place.alias|place.code"]
    return sc, plan, ref


def l_multiword(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    multi = multiword_pool(split)
    pool = place_pool(split)
    chosen = rng.choice(multi)
    other = rng.choice([p for p in (*pool, *multi) if p != chosen])
    sc.origin, sc.destination = (chosen, other) if rng.random() < 0.5 else (other, chosen)
    plan.tags.append("place.multiword")
    return sc, plan, ref


def l_typo(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    if rng.random() < 0.5:
        sc.origin = typo(sc.origin, rng)
    else:
        sc.destination = typo(sc.destination, rng)
    plan.tags.append("place.typo")
    plan.policy.append("P-L1")
    return sc, plan, ref


def l_case_style(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    style = cycle(rng, ("sms", "upper", "noaccent"))
    if style == "noaccent":
        accented = [p for p in place_pool(split) if strip_accents(p) != p]
        sc.destination = rng.choice(accented)
        if sc.origin == sc.destination:
            sc.origin = rng.choice([p for p in place_pool(split) if p != sc.destination])
        plan.style = "noaccent"
    elif style == "sms":
        plan.style = "sms"
    else:
        sc.origin, sc.destination = sc.origin.upper(), sc.destination.upper()
        plan.tags.append("place.uppercase")
    return sc, plan, ref


def l_unknown(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    pool = [p for p in place_pool(split) if p not in CORE_PLACES]
    sc.origin, sc.destination = two_places(rng, split, pool)
    plan.tags.append("place.not_in_catalog")
    return sc, plan, ref


def l_origin_missing(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    sc.origin = None
    plan.tags.append("route.origin_missing")
    return sc, plan, ref


def l_destination_missing(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    sc.destination = None
    plan.tags.append("route.destination_missing")
    return sc, plan, ref


def _other_place(rng, split, sc):
    return rng.choice([p for p in place_pool(split) if p not in (sc.origin, sc.destination)])


def _origin_then(kind: str, fill, tag: str):
    """Pre-hook: the origin sentence, then a sentence about the destination (negation...)."""

    def pre(sc, plan, rng, pools, ref, lang):
        clauses = r_route(Scenario(origin=sc.origin), rng, pools, lang)
        template, tags = _pick(pools, f"{lang}.route.{kind}", rng)
        clauses.append(Clause(cap_first(template.format(**fill(sc))), "route", tags=[tag, *tags]))
        return clauses

    return pre


def l_negated(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    wrong = _other_place(rng, split, sc)
    plan.route = False
    plan.pre.append(
        _origin_then("negated", lambda s: {"N": wrong, "D": s.destination}, "place.negated")
    )
    return sc, plan, ref


def l_correction(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    old = _other_place(rng, split, sc)
    plan.route = False
    plan.pre.append(
        _origin_then("correction", lambda s: {"D0": old, "D": s.destination}, "place.correction")
    )
    return sc, plan, ref


def l_either(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    first = sc.destination
    second = _other_place(rng, split, sc)
    sc.destination = None
    plan.route = False
    plan.pre.append(
        _origin_then("either", lambda s: {"D1": first, "D2": second}, "place.either_or")
    )
    plan.policy.append("P-L2")
    return sc, plan, ref


def l_distractor_place(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    others = [p for p in place_pool(split) if p not in (sc.origin, sc.destination)]
    plan.extras = [("personal_place", {"P": rng.choice(others)})]
    if rng.random() < 0.35:
        plan.extras.append(("personal_place", {"P": rng.choice(others)}))
    return sc, plan, ref


# --- category 4: budgets -------------------------------------------------------------------------


def b_pp(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    plan.budget = ("pp", {})
    return sc, plan, ref


def b_words(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    sc.budget = Decimal(rng.randrange(50, 2000, 10))
    plan.budget = ("pp", {"words": True})
    return sc, plan, ref


def b_decimal_thousands(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    if rng.random() < 0.5:
        sc.budget = Decimal(
            rng.choice((1200, 1250, 1500, 1800, 2000, 2300, 2500, 3000, 4500, 5000))
        )
    else:
        sc.budget = Decimal(
            rng.choice(("149.9", "199.5", "249.9", "79.5", "329.99", "499.9", "89.9", "119.5"))
        )
    plan.budget = ("pp", {})
    plan.tags.append("?any:budget.thousands|budget.decimal")
    return sc, plan, ref


def b_total(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    if sc.travellers == 1:  # a "group budget" needs a group
        set_trav(sc, plan, rng.randint(2, 8), "count", style="digit")
    sc.budget = None
    plan.budget = ("total", {"shown": Decimal(rng.randrange(400, 8000, 50))})
    plan.policy.append("P-B2")
    return sc, plan, ref


def b_foreign(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    sc.budget = None
    amount = rng.choice((120, 200, 350, 500, 800, 1500, 20000, 45000))
    plan.budget = ("foreign", {"amount": str(amount)})
    plan.policy.append("P-B3")
    return sc, plan, ref


def b_distractor(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    amount = Decimal(rng.choice((60, 80, 95, 120, 250, 300, 450, 700)))
    if cycle(rng, (True, False)):  # no budget at all, only unrelated prices
        sc.budget = None
        plan.budget = ("distractor", {"shown": amount})
    else:  # a real budget and an unrelated price: the budget wins
        plan.budget = ("pp", {})
        plan.extra_clauses.append(
            lambda rng, pools, lang, a=amount: r_budget(
                Scenario(), rng, pools, lang, "distractor", shown=a
            )
        )
        plan.tags.append("budget.distractor_with_budget")
    return sc, plan, ref


def b_vague(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    sc.budget = None
    plan.budget = ("vague", {})
    return sc, plan, ref


def b_range(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    sc.budget = Decimal(rng.choice((200, 250, 300, 400, 500, 600, 800, 1000, 1500)))
    low = sc.budget - Decimal(rng.choice((50, 100, 150)))
    plan.budget = ("range", {"low": max(low, Decimal(50))})
    plan.policy.append("P-B4")
    return sc, plan, ref


def b_approx(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    stated = sc.budget  # what the person writes ("environ 500")
    sc.budget = None  # an approximate amount is not a cap...
    sc.indicative = stated  # ...it is indicative; the application makes the cap (P-B5)
    plan.budget = ("approx", {"shown": stated})
    plan.policy.append("P-B5")
    return sc, plan, ref


def b_correction(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    old = sc.budget + Decimal(rng.choice((-100, -50, 50, 100, 150)))
    old = old if old > 0 and old != sc.budget else sc.budget + 100
    plan.budget = ("correction", {"old": old})
    return sc, plan, ref


def b_absent(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    sc.budget = None
    plan.budget = ("none", {})
    return sc, plan, ref
