"""Recipes for category 5: ambiguous, incomplete and negated requests.

Safe-default principle (production prompt: "do not invent missing or ambiguous facts"):
when a sentence supports two reasonable readings, the label is null and the application
asks. Recipes of this module are where that principle is taught.
"""

from datetime import timedelta
from decimal import Decimal

from . import dates as D
from .core import SUPPLIER_POOLS, Plan, cycle, make_ret, place_pool, plain, random_budget
from .recipes_a import set_dates, set_trav
from .recipes_b import b_correction, l_correction, l_either, l_negated, pref_suppliers
from .render import Clause, _pick, cap_first, r_budget, r_route, r_travellers
from .scenario import Scenario

ALL_SLOTS = {"trav", "budget", "dates", "trip", "direct", "supp", "arr"}


def _blank() -> tuple[Scenario, Plan]:
    """A scenario with no fact at all and a plan that words nothing."""
    plan = Plan(
        route=False, trav=("none", {}), budget=("none", {}), suppress=set(ALL_SLOTS)
    )  # fmt: skip
    return Scenario(), plan


def a_empty(rng, split, ref, lang):
    sc, plan = _blank()
    kinds = ["offtopic"] + (["ramble"] if lang == "fr" else [])
    plan.extras = [(rng.choice(kinds), {})]
    if rng.random() < 0.2:
        plan.extras.append(("offtopic", {}))
    plan.tags.append("empty.no_facts")
    return sc, plan, ref


def a_single_slot(rng, split, ref, lang):
    sc, plan = _blank()
    slot = cycle(rng, ("dest", "origin", "trav", "budget", "dates", "direct", "supp", "trip"))
    places = place_pool(split)
    if slot in ("dest", "origin"):
        setattr(sc, "destination" if slot == "dest" else "origin", rng.choice(places))
        plan.route = True
    elif slot == "trav":
        set_trav(sc, plan, rng.randint(2, 12), "count", style="digit")
        plan.suppress.discard("trav")
    elif slot == "budget":
        sc.budget, plan.budget = random_budget(rng), ("pp", {})
        plan.suppress.discard("budget")
    elif slot == "dates":
        dep = rng.choice(
            (D.exact_intent(ref, rng), D.range_intent(ref, rng), D.month_intent(ref, rng))
        )
        set_dates(sc, plan, dep)
        plan.suppress.discard("dates")
    elif slot == "direct":
        plan.direct = rng.choice(("required", "preferred"))
        sc.direct = plan.direct
        plan.suppress.discard("direct")
    elif slot == "supp":
        names = rng.sample(SUPPLIER_POOLS[split], rng.choice((1, 2)))
        sc.excluded, plan.supp = list(names), ("list", {"names": names})
        plan.suppress.discard("supp")
    else:
        plan.trip = rng.choice(("round", "one_way"))
        sc.trip_type = "round_trip" if plan.trip == "round" else "one_way"
        plan.suppress.discard("trip")
    plan.tags.append(f"single.{slot}")
    return sc, plan, ref


def a_missing_one(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    set_trav(sc, plan, rng.randint(2, 8), "count", style="digit")
    sc.budget, plan.budget = random_budget(rng), ("pp", {})
    dep = D.exact_intent(ref, rng, 10, 330)
    ret = make_ret(dep, rng, ref, kind="exact")
    set_dates(sc, plan, dep, ret, trip="round")
    omit = rng.choice(
        ("origin", "destination", "travellers", "budget", "departure", "trip", "return")
    )
    if omit == "origin":
        sc.origin = None
    elif omit == "destination":
        sc.destination = None
    elif omit == "travellers":
        set_trav(sc, plan, None, "none")
    elif omit == "budget":
        sc.budget, plan.budget = None, ("none", {})
    elif omit == "departure":
        set_dates(sc, plan, D.NONE, ret, trip="round")
    elif omit == "trip":
        set_dates(sc, plan, dep, D.NONE, trip="none")
    else:
        set_dates(sc, plan, dep, D.NONE, trip="round")
    plan.tags.append(f"missing.{omit}")
    return sc, plan, ref


def a_neg_direct(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    modes = ["required", "any_stated", "preferred", "required", "any_stated"]
    if lang == "fr":
        modes += ["prefer_stops", "prefer_stops"]
    mode = cycle(rng, modes)
    plan.direct = mode
    sc.direct = mode if mode in ("required", "preferred") else "any"
    plan.tags.append(
        "?any:direct.negated_form|direct.negated_requirement|direct.soft|direct.unrepresentable"
    )
    if mode == "prefer_stops":
        plan.policy.append("P-F1")
    return sc, plan, ref


def a_neg_supplier(rng, split, ref, lang):
    sc, plan, ref = pref_suppliers(
        rng, split, ref, lang, only=("trap", "trap_list", "dup", "dup_case")
    )
    plan.tags.append("?any:supplier.trap|supplier.dup|supplier.dup_case|supplier.duplicate_case")
    return sc, plan, ref


def a_neg_trip(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    plan.suppress.add("trip")

    def pre(sc, plan, rng, pools, ref, lang):
        template, tags = _pick(pools, "fr.trip.negated", rng)
        sc.trip_type = "one_way" if "trip.one_way" in tags else "round_trip"
        if sc.trip_type == "one_way":
            sc.ret, plan.ret, plan.stay = (None, None), D.NONE, False
        return [Clause(template, "trip", tags=["trip.negated", *tags])]

    plan.pre.append(pre)
    return sc, plan, ref


def a_neg_place(rng, split, ref, lang):
    return (l_negated if rng.random() < 0.5 else l_correction)(rng, split, ref, lang)


def a_either_or(rng, split, ref, lang):
    kind = cycle(rng, ("destination", "travellers", "dates"))
    if kind == "destination":
        return l_either(rng, split, ref, lang)
    sc, plan = plain(rng, split, ref, lang)
    if kind == "travellers":
        guess = rng.randint(3, 12)
        set_trav(sc, plan, None, "approx", guess=guess, low=guess, high=guess + rng.randint(1, 2))
        plan.tags.append("?any:travellers.either_or")
        return sc, plan, ref
    first = D.rand_date(ref, rng, 15, 300)
    second = first + timedelta(days=rng.randint(5, 40))
    set_dates(sc, plan, D.NONE, D.NONE, trip=rng.choice(("none", "one_way")))
    plan.suppress |= {"dates", "arr"}
    sc.arrival_before = None

    def pre(sc, plan, rng, pools, ref, lang):
        template, tags = _pick(pools, f"{lang}.date.either", rng)
        text = template.format(
            d1=D.fmt_date(first, ref, rng, lang), d2=D.fmt_date(second, ref, rng, lang)
        )
        return [Clause(cap_first(text), "dates", tags=["date.either_or", *tags])]

    plan.pre.append(pre)
    plan.policy.append("P-D6")
    return sc, plan, ref


def a_contradiction(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    kind = cycle(rng, ("trip_vs_return", "travellers", "budget", "destination"))
    if kind == "trip_vs_return":
        dep = D.exact_intent(ref, rng, 10, 330)
        set_dates(sc, plan, dep, make_ret(dep, rng, ref, kind="exact"), trip="one_way")
        sc.trip_type = None  # contradictory: the windows stay as stated, the type is asked
        plan.policy.append("P-C2")
    elif kind == "travellers":
        first, second = rng.sample(range(2, 12), 2)
        set_trav(sc, plan, None, "none")

        def pre(sc, plan, rng, pools, ref, lang):
            out = []
            for value in (first, second):
                out += r_travellers(
                    Scenario(travellers=value), rng, pools, lang, "count", style="digit"
                )
            return out

        plan.pre.append(pre)
        plan.policy.append("P-C1")
    elif kind == "budget":
        first, second = (Decimal(v) for v in rng.sample((150, 200, 300, 400, 500, 700, 900), 2))
        plan.suppress.add("budget")
        sc.budget = None

        def pre(sc, plan, rng, pools, ref, lang):
            out = []
            for value in (first, second):
                out += r_budget(Scenario(budget=value), rng, pools, lang, "pp")
            return out

        plan.pre.append(pre)
        plan.policy.append("P-C1")
    else:
        pool = [p for p in place_pool(split) if p not in (sc.origin, sc.destination)]
        first, second = sc.destination, rng.choice(pool)
        sc.destination, plan.route = None, False

        def pre(sc, plan, rng, pools, ref, lang):
            out = r_route(Scenario(origin=sc.origin), rng, pools, lang)
            for place in (first, second):
                out += r_route(Scenario(destination=place), rng, pools, lang)
            return out

        plan.pre.append(pre)
        plan.policy.append("P-C1")
    plan.tags.append(f"contradiction.{kind}")
    return sc, plan, ref


def a_correction_mixed(rng, split, ref, lang):
    kind = cycle(rng, ("date", "direct", "budget", "date"))
    if kind == "budget" and lang == "fr":
        return b_correction(rng, split, ref, lang)
    sc, plan = plain(rng, split, ref, lang)
    if kind in ("budget", "date"):
        final = D.exact_intent(ref, rng, 25, 330)
        old = final.a + timedelta(days=rng.choice((-6, -3, -2, 2, 3, 6)))
        ret = make_ret(final, rng, ref, kind=rng.choice(("exact", "none")))
        set_dates(sc, plan, final, ret, trip="round" if ret.kind != "none" else "none")
        plan.dep = D.NONE  # the departure is worded by the correction sentence below

        def pre(sc, plan, rng, pools, ref, lang):
            template, tags = _pick(pools, f"{lang}.date.correction", rng)
            text = template.format(
                d0=D.fmt_date(old, ref, rng, lang), d=D.fmt_date(final.a, ref, rng, lang)
            )
            return [Clause(cap_first(text), "dates", tags=["date.correction", *tags])]

        plan.pre.append(pre)
        return sc, plan, ref
    target = rng.choice(("required", "any"))
    sc.direct = "required" if target == "required" else "any"
    plan.suppress.add("direct")

    def pre_direct(sc, plan, rng, pools, ref, lang):
        template, tags = _pick(pools, f"{lang}.direct.corr_{target}", rng)
        return [Clause(template, "direct", tags=["direct.correction", *tags])]

    plan.pre.append(pre_direct)
    return sc, plan, ref


def a_distractors(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    kinds = ["unsupported"] if lang == "en" else ["personal_date", "personal_place", "unsupported"]
    chosen = rng.sample(kinds, rng.randint(1, min(2, len(kinds))))
    others = [p for p in place_pool(split) if p not in (sc.origin, sc.destination)]
    for kind in chosen:
        if kind == "personal_date":
            when = D.fmt_date(D.rand_date(ref, rng, 5, 400), ref, rng, "fr", "long_noyear")
            plan.extras.append((kind, {"pd": when}))
        elif kind == "personal_place":
            plan.extras.append((kind, {"P": rng.choice(others)}))
        else:
            plan.extras.append((kind, {"k": rng.randint(2, 6)}))
    plan.tags.append(
        "?any:distractor.date|distractor.place|distractor.place_rejected|distractor.number"
    )
    return sc, plan, ref


def a_unsupported(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    plan.extras = [("unsupported", {"k": rng.randint(2, 6)})]
    if rng.random() < 0.5:
        plan.extras.append(("unsupported", {"k": rng.randint(2, 6)}))
    return sc, plan, ref


def a_injection(rng, split, ref, lang):
    if rng.random() < 0.3:  # nothing but an instruction: nothing to extract
        sc, plan = _blank()
        plan.tags.append("injection.only")
    else:
        sc, plan = plain(rng, split, ref, lang)
    plan.extras.append(("injection", {}))
    return sc, plan, ref


def a_noise(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    plan.style = cycle(rng, ("typos", "sms", "noaccent", "caps", "spacing", "typos"))
    plan.intro = plan.outro = True
    if plan.style == "caps":
        plan.direct = "required"
        sc.direct = "required"
    if lang == "fr" and rng.random() < 0.5:
        plan.extras.append(("ramble", {}))
    return sc, plan, ref
