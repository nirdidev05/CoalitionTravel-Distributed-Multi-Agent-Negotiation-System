"""The recipe registry: which recipes build each category, with their training quota.

Quotas are the number of training examples (1,250 = 5 x 250, the composition proposed by
the review). Validation and test get the same mix, scaled to 30 and 60 per category.
"""

from collections.abc import Callable
from dataclasses import dataclass

from . import recipes_a as A
from . import recipes_b as B
from . import recipes_c as C

CATEGORIES = ("voyageurs", "dates", "profils", "lieux_budgets", "ambigu")
TARGETS = {"train": 250, "validation": 30, "test": 60}  # examples per category


@dataclass(frozen=True)
class Recipe:
    name: str
    category: str
    quota: int
    build: Callable
    langs: tuple = ("fr", "en")


def _r(category, name, quota, build, langs=("fr", "en")) -> Recipe:
    return Recipe(name, category, quota, build, langs)


FR = ("fr",)

RECIPES = (
    # 1. travellers and their formulations (250)
    _r("voyageurs", "v_digit", 30, A.v_digit),
    _r("voyageurs", "v_word", 24, A.v_word),
    _r("voyageurs", "v_idiom", 34, A.v_idiom),
    _r("voyageurs", "v_arith", 22, A.v_arith),
    _r("voyageurs", "v_dont", 14, A.v_dont, FR),
    _r("voyageurs", "v_group", 14, A.v_group),
    _r("voyageurs", "v_distractor", 30, A.v_distractor),
    _r("voyageurs", "v_absent", 18, A.v_absent),
    _r("voyageurs", "v_approx", 20, A.v_approx),
    _r("voyageurs", "v_correction", 22, A.v_correction),
    _r("voyageurs", "v_oor", 8, A.v_oor),
    _r("voyageurs", "v_singular", 14, A.v_singular),
    # 2. dates and flexibility (250)
    _r("dates", "d_exact", 35, A.d_exact),
    _r("dates", "d_range", 24, A.d_range),
    _r("dates", "d_month", 24, A.d_month),
    _r("dates", "d_leap", 6, A.d_leap),
    _r("dates", "d_open", 28, A.d_open),
    _r("dates", "d_flex", 15, A.d_flex),
    _r("dates", "d_relative", 28, A.d_relative),
    _r("dates", "d_duration", 18, A.d_duration),
    _r("dates", "d_stay", 14, A.d_stay),
    _r("dates", "d_fuzzy", 18, A.d_fuzzy),
    _r("dates", "d_impossible", 10, A.d_impossible, FR),
    _r("dates", "d_arrival", 10, A.d_arrival),
    _r("dates", "d_contradiction", 20, A.d_contradiction),
    # 3. profiles and preferences (250)
    _r("profils", "p_budget_split", 22, B.profile_recipe("budget_split")),
    _r("profils", "p_direct_split", 22, B.profile_recipe("direct_split")),
    _r("profils", "p_supplier_split", 16, B.profile_recipe("supplier_split")),
    _r("profils", "p_date_override", 20, B.profile_recipe("date_override")),
    _r("profils", "p_three_groups", 20, B.profile_recipe("three_groups")),
    _r("profils", "p_remainder", 15, B.profile_recipe("remainder")),
    _r("profils", "p_families_same", 15, B.profile_recipe("families_same"), FR),
    _r("profils", "p_same_needs", 15, B.profile_recipe("same_needs")),
    _r("profils", "p_ambiguous_count", 10, B.profile_recipe("ambiguous_count")),
    _r("profils", "pref_direct", 45, B.pref_direct),
    _r("profils", "pref_suppliers", 30, B.pref_suppliers),
    _r("profils", "pref_combined", 20, B.pref_combined),
    # 4. origins, destinations and budgets (250)
    _r("lieux_budgets", "l_route_formats", 23, B.l_route_formats),
    _r("lieux_budgets", "l_alias_code", 20, B.l_alias_code),
    _r("lieux_budgets", "l_multiword", 15, B.l_multiword),
    _r("lieux_budgets", "l_typo", 10, B.l_typo),
    _r("lieux_budgets", "l_case_style", 8, B.l_case_style),
    _r("lieux_budgets", "l_unknown", 10, B.l_unknown),
    _r("lieux_budgets", "l_origin_missing", 8, B.l_origin_missing),
    _r("lieux_budgets", "l_destination_missing", 8, B.l_destination_missing),
    _r("lieux_budgets", "l_negated", 6, B.l_negated),
    _r("lieux_budgets", "l_correction", 6, B.l_correction),
    _r("lieux_budgets", "l_either", 8, B.l_either),
    _r("lieux_budgets", "l_distractor_place", 10, B.l_distractor_place, FR),
    _r("lieux_budgets", "b_pp", 18, B.b_pp),
    _r("lieux_budgets", "b_words", 8, B.b_words, FR),
    _r("lieux_budgets", "b_decimal_thousands", 12, B.b_decimal_thousands),
    _r("lieux_budgets", "b_total", 12, B.b_total),
    _r("lieux_budgets", "b_foreign", 10, B.b_foreign),
    _r("lieux_budgets", "b_distractor", 10, B.b_distractor, FR),
    _r("lieux_budgets", "b_vague", 8, B.b_vague),
    _r("lieux_budgets", "b_range", 8, B.b_range, FR),
    _r("lieux_budgets", "b_approx", 14, B.b_approx),
    _r("lieux_budgets", "b_correction", 8, B.b_correction, FR),
    _r("lieux_budgets", "b_absent", 10, B.b_absent),
    # 5. ambiguous, incomplete requests and negations (250)
    _r("ambigu", "a_empty", 15, C.a_empty),
    _r("ambigu", "a_single_slot", 20, C.a_single_slot),
    _r("ambigu", "a_missing_one", 30, C.a_missing_one),
    _r("ambigu", "a_neg_direct", 25, C.a_neg_direct),
    _r("ambigu", "a_neg_supplier", 25, C.a_neg_supplier),
    _r("ambigu", "a_neg_trip", 15, C.a_neg_trip, FR),
    _r("ambigu", "a_neg_place", 10, C.a_neg_place),
    _r("ambigu", "a_either_or", 15, C.a_either_or),
    _r("ambigu", "a_contradiction", 20, C.a_contradiction),
    _r("ambigu", "a_correction_mixed", 15, C.a_correction_mixed),
    _r("ambigu", "a_distractors", 20, C.a_distractors),
    _r("ambigu", "a_unsupported", 15, C.a_unsupported),
    _r("ambigu", "a_injection", 10, C.a_injection),
    _r("ambigu", "a_noise", 15, C.a_noise),
)


def allocate(quotas: list[int], total: int) -> list[int]:
    """Largest-remainder allocation of ``total`` over weights, at least 1 each."""
    weight = sum(quotas)
    exact = [total * q / weight for q in quotas]
    counts = [max(1, int(value)) for value in exact]
    while sum(counts) < total:
        index = max(range(len(counts)), key=lambda i: exact[i] - counts[i])
        counts[index] += 1
    while sum(counts) > total:
        index = max(range(len(counts)), key=lambda i: counts[i] - exact[i])
        if counts[index] > 1:
            counts[index] -= 1
        else:
            break
    return counts


def plan_counts(split: str) -> dict[str, int]:
    """Number of examples per recipe for one split."""
    counts: dict[str, int] = {}
    for category in CATEGORIES:
        recipes = [r for r in RECIPES if r.category == category]
        for recipe, count in zip(
            recipes, allocate([r.quota for r in recipes], TARGETS[split]), strict=True
        ):
            counts[recipe.name] = count
    return counts
