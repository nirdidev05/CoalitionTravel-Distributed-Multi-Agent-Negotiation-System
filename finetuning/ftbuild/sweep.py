"""Corruption sweep: every policy is attacked on every example that carries it.

``selftest`` corrupts one example per mutant, so a policy could still be unguarded for the
other examples that carry it. The sweep applies each corruption operator of each policy to
*all* the examples carrying that policy and requires every corrupted example to be rejected
by at least one gate. A policy without operator, an operator that applies to nothing, or a
corruption that survives is an error: the dataset is not frozen until the sweep is clean.
"""

from copy import deepcopy
from datetime import timedelta
from decimal import Decimal
from random import Random

from .checks import _amount_values, _reserialise, verify_example
from .core import Example, assemble
from .lexicon import REFERENCE_DATES
from .recipes_b import KNOWN, b_approx
from .render import strip_accents
from .rules import POLICIES

DAY = timedelta(days=1)


def _move(window: tuple, delta: timedelta) -> tuple:
    low, high = window
    return (low + delta if low else None, high + delta if high else None)


def _window(ex: Example, days: int = 30) -> tuple:
    day = ex.ref + timedelta(days=days)
    return (day, day)


# --- dates ----------------------------------------------------------------------------------------


def _strict_read_as_inclusive(ex: Example) -> bool:  # P-D1
    sc, tags = ex.scenario, set(ex.tags)
    if "date.before.dep" in tags and sc.dep[1]:
        sc.dep = (sc.dep[0], sc.dep[1] + DAY)
    elif "date.before.ret" in tags and sc.ret[1]:
        sc.ret = (sc.ret[0], sc.ret[1] + DAY)
    elif "date.after_strict.dep" in tags and sc.dep[0]:
        sc.dep = (sc.dep[0] - DAY, sc.dep[1])
    elif "date.after_strict.ret" in tags and sc.ret[0]:
        sc.ret = (sc.ret[0] - DAY, sc.ret[1])
    else:
        return False
    return True


def _weekday_off_by_a_week(ex: Example) -> bool:  # P-D2
    ex.scenario.dep = _move(ex.scenario.dep, 7 * DAY)
    return True


def _invent_a_window(ex: Example) -> bool:  # P-D3, P-D4, P-D6
    tags = set(ex.tags)
    if any(t.endswith(".ret") and t.startswith(("date.fuzzy", "date.impossible")) for t in tags):
        ex.scenario.ret = _window(ex, 40)
    else:
        ex.scenario.dep = _window(ex)
    return True


def _stay_without_round_trip(ex: Example) -> bool:  # P-D5
    ex.scenario.trip_type = None
    return True


def _repair_the_person(ex: Example) -> bool:  # P-D7
    sc, tags = ex.scenario, set(ex.tags)
    if "date.return_before_departure" in tags and sc.dep[0]:
        sc.ret = (sc.dep[0] + 7 * DAY, sc.dep[0] + 7 * DAY)
    elif "date.explicit_past" in tags:
        sc.dep = _window(ex)
    elif "date.reversed_range" in tags and sc.dep[0] and sc.dep[1]:
        sc.dep = (sc.dep[1], sc.dep[0])
    else:
        return False
    return True


def _idiom_off_by_one(ex: Example) -> bool:  # P-D8
    ex.scenario.dep = _move(ex.scenario.dep, DAY)
    return True


def _duration_off_by_one(ex: Example) -> bool:  # P-D9
    ex.scenario.ret = _move(ex.scenario.ret, DAY)
    return True


# --- budgets --------------------------------------------------------------------------------------


def _set_budget(value: Decimal | None):
    def operator(ex: Example) -> bool:
        ex.scenario.budget = value
        return True

    return operator


def _lower_bound_of_the_range(ex: Example) -> bool:  # P-B4
    amounts = _amount_values(ex.text)
    if len(amounts) < 2:
        return False
    ex.scenario.budget = min(amounts)
    return True


def _indicative_made_a_cap(ex: Example) -> bool:  # P-B5: the base model's habit
    sc = ex.scenario
    if sc.indicative is None:
        return False
    sc.budget, sc.indicative = sc.indicative, None
    return True


def _indicative_shifted(delta: Decimal):  # P-B5: a margin (or any error) written into the label
    def operator(ex: Example) -> bool:
        if ex.scenario.indicative is None:
            return False
        ex.scenario.indicative = ex.scenario.indicative + delta
        return True

    return operator


def _indicative_ten_percent(ex: Example) -> bool:  # P-B5: a proportional margin in the label
    if ex.scenario.indicative is None:
        return False
    ex.scenario.indicative = (ex.scenario.indicative * Decimal("1.10")).quantize(Decimal("0.01"))
    return True


def _cap_and_indicative(ex: Example) -> bool:  # P-B5: both fields filled
    sc = ex.scenario
    if sc.indicative is None:
        return False
    sc.budget = sc.indicative
    return True


def _indicative_dropped(ex: Example) -> bool:  # P-B5: the written amount lost
    if ex.scenario.indicative is None:
        return False
    ex.scenario.indicative = None
    return True


# --- travellers, places, trip, flights -------------------------------------------------------------


def _set_travellers(value: int):
    def operator(ex: Example) -> bool:
        ex.scenario.travellers = value
        return True

    return operator


def _one_more_traveller(ex: Example) -> bool:  # P-PROF-1
    ex.scenario.travellers = (ex.scenario.travellers or 0) + 1
    return True


def _typo_corrected(ex: Example) -> bool:  # P-L1
    sc = ex.scenario
    for field in ("origin", "destination"):
        value = getattr(sc, field)
        if value and strip_accents(value).lower() not in KNOWN:
            setattr(sc, field, "Lyon" if value != "Lyon" else "Alger")
            return True
    return False


def _pick_one_destination(ex: Example) -> bool:  # P-L2
    ex.scenario.destination = "Alger"
    return True


def _resolve_contradiction(ex: Example) -> bool:  # P-C1
    sc, tags = ex.scenario, set(ex.tags)
    if "contradiction.travellers" in tags:
        sc.travellers = 3
    elif "contradiction.budget" in tags:
        sc.budget = Decimal(300)
    elif "contradiction.destination" in tags:
        sc.destination = "Alger"
    else:
        return False
    return True


def _guess_the_trip_type(ex: Example) -> bool:  # P-C2
    ex.scenario.trip_type = "round_trip"
    return True


def _invert_to_required(ex: Example) -> bool:  # P-F1
    ex.scenario.direct = "required"
    return True


OPERATORS: dict[str, list] = {
    "P-D1": [("strict reading made inclusive", _strict_read_as_inclusive)],
    "P-D2": [("weekday one week off", _weekday_off_by_a_week)],
    "P-D3": [("a window invented for a vague date", _invent_a_window)],
    "P-D4": [("a window invented for an impossible date", _invent_a_window)],
    "P-D5": [("stay range without round trip", _stay_without_round_trip)],
    "P-D6": [("window invented between two alternatives", _invent_a_window)],
    "P-D7": [("the person's dates silently repaired", _repair_the_person)],
    "P-D8": [("'dans huit jours' off by one day", _idiom_off_by_one)],
    "P-D9": [("stay duration off by one day", _duration_off_by_one)],
    "P-B2": [("group total turned into a per-person budget", _set_budget(Decimal(1000)))],
    "P-B3": [("foreign amount kept as euros", _set_budget(Decimal(500)))],
    "P-B4": [("lower bound of the range kept", _lower_bound_of_the_range)],
    "P-B5": [
        ("approximate amount made a cap", _indicative_made_a_cap),
        ("margin of 50 written into the label", _indicative_shifted(Decimal(50))),
        ("amount off by one", _indicative_shifted(Decimal(1))),
        ("ten percent added", _indicative_ten_percent),
        ("cap and indicative amount both filled", _cap_and_indicative),
        ("written amount dropped", _indicative_dropped),
    ],
    "P-T1": [("count above 20 clamped to 20", _set_travellers(20))],
    "P-T2": [("approximate count taken at face value", _set_travellers(5))],
    "P-L1": [("typo in a place silently corrected", _typo_corrected)],
    "P-L2": [("one of two destinations chosen", _pick_one_destination)],
    "P-C1": [("contradiction silently resolved", _resolve_contradiction)],
    "P-C2": [("trip type guessed from the return date", _guess_the_trip_type)],
    "P-F1": [("preference for stopovers inverted", _invert_to_required)],
    "P-PROF-1": [("head count off by one", _one_more_traveller)],
}


def policy_sweep(data: dict[str, list[Example]]) -> dict:
    """Apply every operator to every example carrying its policy; list what survives."""
    examples = [ex for split in data.values() for ex in split]
    policies: dict[str, dict] = {}
    survivors: list[str] = []
    failures: list[str] = []
    total = detected_total = 0
    for pid in POLICIES:
        carriers = [ex for ex in examples if pid in ex.policy]
        operators = OPERATORS.get(pid, [])
        if not operators:
            failures.append(f"{pid}: no corruption operator")
        if not carriers:
            failures.append(f"{pid}: no example carries the policy")
        report: dict[str, dict] = {}
        for name, operator in operators:
            applied = detected = 0
            for ex in carriers:
                mutant = deepcopy(ex)
                if not operator(mutant) or mutant.scenario.label() == ex.scenario.label():
                    continue
                applied += 1
                try:
                    rejected = bool(verify_example(_reserialise(mutant)))
                except ValueError:  # a label that cannot even be serialised is rejected too
                    rejected = True
                detected += rejected
                if not rejected:
                    survivors.append(f"{pid} / {name} on {ex.id}")
            report[name] = {"applied": applied, "detected": detected}
            if applied == 0:
                failures.append(f"{pid} / {name}: applies to no example")
            total, detected_total = total + applied, detected_total + detected
        policies[pid] = {"examples": len(carriers), "operators": report}
    failures += [f"survivor: {item}" for item in survivors]
    return {
        "corruptions": total,
        "detected": detected_total,
        "policies": policies,
        "failures": failures,
    }


def decimal_probe() -> dict:
    """P-B5 on a decimal amount: the data holds none, so exercise that path on purpose."""
    checked, problems = 0, []
    for seed in range(1500):
        rng = Random(f"decimal-probe:{seed}")
        rng.example_index = seed
        split = ("train", "validation", "test")[seed % 3]
        ref = rng.choice(REFERENCE_DATES[split])
        lang = "en" if seed % 5 == 0 else "fr"
        scenario, plan, ref = b_approx(rng, split, ref, lang)
        written = plan.budget[1]["shown"]
        if written == written.to_integral_value():
            continue
        example = assemble(rng, split, "probe", "b_approx", ref, lang, scenario, plan)
        checked += 1
        if scenario.indicative != written or scenario.budget is not None:
            problems.append(
                f"seed {seed}: label {scenario.indicative}/{scenario.budget} for written {written}"
            )
        problems += [f"seed {seed}: {p}" for p in verify_example(example)]
    return {"decimal_amounts_checked": checked, "problems": problems[:10]}
