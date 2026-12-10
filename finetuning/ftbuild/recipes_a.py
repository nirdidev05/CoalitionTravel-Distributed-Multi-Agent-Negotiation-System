"""Recipes for categories 1 (travellers) and 2 (dates).

A recipe takes ``(rng, split, ref, lang)`` and returns ``(scenario, plan, ref)``. It starts
from a complete plausible request (``plain``) and changes one thing at a time.
"""

from datetime import date, timedelta
from random import Random

from . import dates as D
from .banks import IDIOMS_EN, IDIOMS_FR
from .core import TRAVELLER_WEIGHTS, Plan, cycle, make_ret, plain, weighted
from .lexicon import FR_NUMBERS, REFERENCE_DATES
from .scenario import Scenario


def set_trav(sc: Scenario, plan: Plan, n, mode: str, **params) -> None:
    sc.travellers = n
    plan.trav = (mode, params)
    if plan.budget[0] == "solo" and n != 1:  # "Budget : 300 €" is ambiguous for a group
        plan.budget = ("pp", {})


def pick_ref(rng: Random, split: str, low: date | None = None, high: date | None = None) -> date:
    pool = [
        ref
        for ref in REFERENCE_DATES[split]
        if (low is None or ref >= low) and (high is None or ref <= high)
    ]
    return rng.choice(pool or list(REFERENCE_DATES[split]))


def small_or_any(rng: Random) -> int:
    if rng.random() < 0.5:
        return rng.randint(2, 20)
    return weighted(rng, [(n, w) for n, w in TRAVELLER_WEIGHTS if n > 1])


# --- category 1: travellers ----------------------------------------------------------------------


def v_digit(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    set_trav(sc, plan, small_or_any(rng), "count", style="digit")
    return sc, plan, ref


def v_word(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    set_trav(sc, plan, small_or_any(rng), "count", style=rng.choice(("word", "word", "both")))
    return sc, plan, ref


def v_idiom(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    table = IDIOMS_FR if lang == "fr" else IDIOMS_EN
    set_trav(sc, plan, rng.choice(sorted(table)), "idiom")
    return sc, plan, ref


def v_arith(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    adults, children = rng.randint(1, 6), rng.randint(1, 5)
    params = {"adults": adults, "children": children}
    if lang == "fr" and children == 2 and rng.random() < 0.4:
        first, second = rng.sample(range(2, 17), 2)
        params["ages"] = f"{first} et {second}"
    set_trav(sc, plan, adults + children, "arith", **params)
    return sc, plan, ref


def v_dont(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    n = rng.randint(4, 16)
    children = rng.randint(1, n - 2)
    total = n if rng.random() < 0.75 else FR_NUMBERS.get(n, n)
    set_trav(sc, plan, n, "dont", total_text=total, children=children)
    return sc, plan, ref


def v_group(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    set_trav(sc, plan, rng.randint(3, 20), "group", style=rng.choice(("digit", "word")))
    return sc, plan, ref


def v_distractor(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    n = rng.randint(2, 9)
    numbers = [k for k in range(2, 7) if k != n]
    if cycle(rng, (True, False)):  # count stated: the numbers around it must be ignored
        set_trav(sc, plan, n, "count", style="digit")
        plan.tags.append("travellers.distractor_with_count")
    else:  # the count is absent: a number that is not a head count must not become one
        set_trav(sc, plan, None, "none")
        plan.tags.append("travellers.absent_with_distractor")
    plan.tags.append("?any:distractor.number")
    plan.extras = [("unsupported", {"k": rng.choice(numbers)})]
    if rng.random() < 0.4:
        plan.extras.append(("unsupported", {"k": rng.choice(numbers)}))
    return sc, plan, ref


def v_absent(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    set_trav(sc, plan, None, "none")
    return sc, plan, ref


def v_approx(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    guess = rng.randint(4, 15)
    set_trav(sc, plan, None, "approx", guess=guess, low=guess - 1, high=guess + 1)
    return sc, plan, ref


def v_correction(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    n = rng.randint(2, 12)
    old = n + rng.choice((-3, -2, -1, 1, 2, 3))
    old = old if old >= 1 and old != n else n + 4
    set_trav(sc, plan, n, "correction", old=old, style=rng.choice(("digit", "digit", "word")))
    return sc, plan, ref


def v_oor(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    set_trav(sc, plan, None, "oor", value=rng.randint(21, 60))
    plan.policy.append("P-T1")
    return sc, plan, ref


def v_singular(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    set_trav(sc, plan, 1, "solo")
    plan.budget = ("solo", {}) if rng.random() < 0.7 else ("pp", {})
    return sc, plan, ref


# --- category 2: dates --------------------------------------------------------------------------


def set_dates(
    sc: Scenario,
    plan: Plan,
    dep: D.DI,
    ret: D.DI = D.NONE,
    trip: str = "none",
    stay: bool = False,
    arr: D.DI = D.NONE,
) -> None:
    """Install date intents and keep the trip type, its cue and the windows consistent.

    ``trip``: ``round`` (say "aller-retour"), ``one_way``, ``open_return`` or ``none``. Any
    mentioned return (even a vague one) makes the request a round trip.
    """
    plan.dep, plan.ret, plan.arr, plan.stay = dep, ret, arr, stay
    sc.dep, sc.ret = D.window(dep), D.window(ret)
    sc.arrival_before = D.window(arr)[0] if arr.kind != "none" else None
    has_return = ret.kind != "none"
    if trip == "one_way":
        plan.trip, sc.trip_type = "one_way", "one_way"
    elif trip == "open_return":
        plan.trip, sc.trip_type = "open_return", "round_trip"
    elif has_return or stay or trip == "round":
        plan.trip, sc.trip_type = ("round" if trip == "round" else "none"), "round_trip"
    else:
        plan.trip, sc.trip_type = "none", None


def d_exact(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    dep = D.exact_intent(ref, rng)
    roll = rng.random()
    if roll < 0.20:  # one way
        set_dates(sc, plan, dep, trip="one_way")
    elif roll < 0.35:  # nothing said about the way: trip type stays unknown
        set_dates(sc, plan, dep, trip="none")
    else:
        ret = make_ret(dep, rng, ref, kind="exact")
        stay = rng.random() < 0.2
        set_dates(sc, plan, dep, ret, trip="round" if rng.random() < 0.5 else "none", stay=stay)
    return sc, plan, ref


def d_range(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    if rng.random() < 0.55:
        dep = D.range_intent(ref, rng)
        ret = make_ret(dep, rng, ref, kind=rng.choice(("range", "exact", "none")))
    else:
        dep = D.exact_intent(ref, rng)
        ret = make_ret(dep, rng, ref, kind="range")
    set_dates(sc, plan, dep, ret, trip="round" if ret.kind != "none" else "none")
    return sc, plan, ref


def d_month(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    dep = D.month_intent(ref, rng, 1, 14)
    kind = rng.choice(("month", "month", "exact", "none"))
    ret = make_ret(dep, rng, ref, kind=kind)
    set_dates(sc, plan, dep, ret, trip="round" if ret.kind != "none" else "none")
    return sc, plan, ref


def d_leap(rng, split, ref, lang):
    ref = pick_ref(rng, split, date(2027, 3, 1), date(2028, 2, 27))
    sc, plan = plain(rng, split, ref, lang)
    leap = date(2028, 2, 29)
    if rng.random() < 0.5 or leap - ref < timedelta(days=12):
        dep = D.DI("exact", leap)
        ret = make_ret(dep, rng, ref, kind=rng.choice(("exact", "none")))
    else:
        dep = D.DI("exact", leap - timedelta(days=rng.randint(3, 10)))
        ret = D.DI("exact", leap)
    set_dates(sc, plan, dep, ret, trip="round" if ret.kind != "none" else "none")
    plan.tags.append("date.leap_day")
    return sc, plan, ref


def d_open(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    kinds = ("after", "until") if lang == "en" else ("after", "until", "after_strict", "before")
    dep_kind = cycle(rng, kinds)
    dep = D.anchor_intent(dep_kind, ref, rng, 10, 330)
    if rng.random() < 0.5:
        ret = make_ret(dep, rng, ref, kind="none")
        set_dates(sc, plan, dep, ret, trip=rng.choice(("none", "one_way", "round")))
    else:
        ret_kind = rng.choice(kinds)
        base = D.window(dep)[1] or D.window(dep)[0]
        ret = D.DI(ret_kind, base + timedelta(days=rng.randint(8, 40)))
        set_dates(sc, plan, dep, ret, trip="round")
    if {dep_kind, ret.kind} & {"before", "after_strict"}:
        plan.policy.append("P-D1")
    return sc, plan, ref


def d_flex(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    dep = D.flex_intent(ref, rng)
    ret = make_ret(dep, rng, ref, kind=rng.choice(("exact", "exact", "none", "range")))
    set_dates(sc, plan, dep, ret, trip="round" if ret.kind != "none" else "none")
    return sc, plan, ref


def d_relative(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    kind = cycle(
        rng,
        ("rel_tomorrow", "rel_day_after", "rel_in", "rel_next_month", "rel_weekday", "rel_in",
         "rel_next_week", "rel_weekday"),
    )  # fmt: skip
    dep = D.rel_intent(kind, ref, rng, lang)
    ret_kind = rng.choice(("duration", "exact", "none")) if kind in D.EXACT_KINDS else "none"
    ret = make_ret(dep, rng, ref, kind=ret_kind)
    set_dates(sc, plan, dep, ret, trip="round" if ret.kind != "none" else "none")
    plan.policy += ["P-D2"] if kind in ("rel_weekday", "rel_next_week") else []
    return sc, plan, ref


def d_duration(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    dep = D.exact_intent(ref, rng, 5, 360)
    ret = D.duration_intent(dep.a, rng)
    set_dates(sc, plan, dep, ret, trip="round" if rng.random() < 0.5 else "none")
    return sc, plan, ref


def d_stay(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    dep = D.exact_intent(ref, rng, 5, 360)
    ret = make_ret(dep, rng, ref, kind="exact")
    set_dates(sc, plan, dep, ret, trip="none", stay=True)
    return sc, plan, ref


def d_fuzzy(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    fuzzy = D.fuzzy_intent(rng, lang)
    variant = cycle(rng, ("dep", "ret", "dep", "both"))
    if variant == "dep":  # fuzzy departure, nothing else
        set_dates(sc, plan, fuzzy, D.NONE, trip=rng.choice(("none", "one_way", "round")))
    elif variant == "ret":  # exact departure, fuzzy return
        set_dates(sc, plan, D.exact_intent(ref, rng), fuzzy, trip="round")
    else:  # both fuzzy
        set_dates(sc, plan, fuzzy, D.fuzzy_intent(rng, lang), trip="round")
    plan.policy.append("P-D3")
    return sc, plan, ref


def d_impossible(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    bad = D.impossible_intent(rng)
    if rng.random() < 0.6:
        dep = bad
        ret = make_ret(D.exact_intent(ref, rng), rng, ref, kind=rng.choice(("exact", "none")))
        set_dates(sc, plan, dep, ret, trip="round" if ret.kind != "none" else "none")
    else:
        set_dates(sc, plan, D.exact_intent(ref, rng), bad, trip="round")
    plan.policy.append("P-D4")
    return sc, plan, ref


def d_arrival(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    dep = D.exact_intent(ref, rng) if rng.random() < 0.6 else D.range_intent(ref, rng, 10, 330, 6)
    limit = (D.window(dep)[1] or D.window(dep)[0]) + timedelta(days=rng.randint(0, 3))
    ret = make_ret(dep, rng, ref, kind=rng.choice(("exact", "none", "none")))
    set_dates(
        sc, plan, dep, ret, trip="round" if ret.kind != "none" else "none", arr=D.DI("exact", limit)
    )
    return sc, plan, ref


def d_contradiction(rng, split, ref, lang):
    sc, plan = plain(rng, split, ref, lang)
    variant = cycle(rng, ("ret_before_dep", "past", "reversed"))
    if variant == "ret_before_dep":  # the return comes before the departure: extracted as stated
        dep = D.exact_intent(ref, rng, 25, 330)
        ret = D.DI("exact", dep.a - timedelta(days=rng.randint(2, 20)))
        set_dates(sc, plan, dep, ret, trip="round")
        plan.tags.append("date.return_before_departure")
    elif variant == "reversed":  # "entre le 20 et le 10": the window is empty as written
        first = D.rand_date(ref, rng, 30, 330)
        dep = D.DI("range", first + timedelta(days=rng.randint(3, 12)), first)
        set_dates(sc, plan, dep, D.NONE, trip="one_way")  # nothing else missing: status "invalid"
        plan.tags.append("date.reversed_range")
    else:  # an explicit year puts the date in the past: extracted as stated
        past = D.DI("exact", ref - timedelta(days=rng.randint(20, 240)))
        set_dates(sc, plan, past, D.NONE, trip="one_way")
        plan.tags.append("date.explicit_past")
    plan.policy.append("P-D7")
    return sc, plan, ref
