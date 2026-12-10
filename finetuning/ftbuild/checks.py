"""Quality gates: every label is re-checked against its own text, independently.

The generator derives text and label from the same intent, so a bug there could make both
wrong in the same way. These checks therefore re-read the *text*: they look for the date
that must be cited, the name that must be copied, the year that must be implied, and for
the facts that the label must *not* contain. ``selftest`` then mutates examples on purpose
to prove that each gate fails when it should.
"""

import json
import re
from collections import Counter
from copy import deepcopy
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from .contract import (
    MAX_INPUT_CHARS,
    PROFILE_KEYS,
    REQUEST_KEYS,
    SYSTEM_PROMPT,
    capture_messages,
    parse,
    status_of,
)
from .core import Example, normalise
from .dates import next_occurrence, next_weekday
from .lexicon import (
    EN_ABBR,
    EN_MONTHS,
    EN_NUMBERS,
    FR_ABBR,
    FR_MONTHS,
    FR_NUMBERS,
    PLACES,
    SUPPLIERS,
)
from .recipes_b import KNOWN
from .render import strip_accents
from .rules import RULES, rules_for

# --- text probes -----------------------------------------------------------------------------------


def month_names(month: int) -> set[str]:
    names = {
        FR_MONTHS[month - 1],
        strip_accents(FR_MONTHS[month - 1]),
        FR_ABBR[month - 1].rstrip("."),
        EN_MONTHS[month - 1],
        EN_ABBR[month - 1],
    }
    return {name.lower() for name in names}


def mentions_date(day: date, text: str) -> bool:
    """Does the text cite this calendar day (ISO, dd/mm, '15 février', 'February 15'...)?"""
    low = text.lower()
    if day.isoformat() in low or f"{day.day:02d}/{day.month:02d}" in low:
        return True
    number = rf"(?<![\d/])0?{day.day}(?:er|st|nd|rd|th)?(?![\d/])"
    any_day = r"\d{1,2}(?:er|st|nd|rd|th)?"
    for name in month_names(day.month):
        escaped = re.escape(name)
        if re.search(number + rf"\s*(?:of\s+|de\s+)?{escaped}", low):
            return True
        if re.search(escaped + rf"\.?\s*{number}", low):
            return True
        if re.search(
            number + rf"\s+(?:au|et|to|and)\s+(?:le\s+|the\s+)?{any_day}\s+(?:of\s+)?{escaped}", low
        ):
            return True
    return False


def mentions_month(month: int, text: str) -> bool:
    low = text.lower()
    return any(re.search(rf"\b{re.escape(name)}\b", low) for name in month_names(month))


_DATE_LIKE = re.compile(
    r"\d{4}-\d{2}-\d{2}|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|\b\d{1,2}(?:er|st|nd|rd|th)?\s+(?:of\s+|de\s+)?(?:"
    + "|".join(sorted({n for m in range(1, 13) for n in month_names(m)}, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)
_MONEY = re.compile(r"\d\s?(?:€|eur\b|euros?\b)|€\s?\d", re.IGNORECASE)
_COUNT_WORDS = "|".join(sorted({*FR_NUMBERS.values(), *EN_NUMBERS.values()}, key=len, reverse=True))
_PEOPLE = re.compile(
    rf"\b(?:\d{{1,2}}|{_COUNT_WORDS})\s+(?:personnes?|voyageurs?|people|travell?ers?|passengers?)\b",
    re.IGNORECASE,
)

NULL_DATES_OK = (
    "distractor.date", "date.fuzzy", "date.impossible", "date.either_or", "extra.personal_date",
    "style.", "injection",
)  # fmt: skip
NULL_TRAV_OK = (
    "travellers.oor", "travellers.approx", "travellers.either_or", "travellers.lower_bound",
    "travellers.upper_bound", "travellers.uncertain", "travellers.unknown",
    "contradiction.travellers", "profiles.ambiguous_count", "injection", "distractor.",
)  # fmt: skip
NULL_BUDGET_OK = (
    "budget.total", "budget.foreign", "budget.distractor", "budget.vague", "budget.unlimited",
    "contradiction.budget", "injection", "profiles.budget_split", "profiles.three_groups",
    "profiles.remainder_dont",
)  # fmt: skip


def _has(tags, prefixes) -> bool:
    return any(tag.startswith(prefix) for tag in tags for prefix in prefixes)


# --- one example -------------------------------------------------------------------------------------


def verify_example(ex: Example) -> list[str]:
    """Every problem found in one example (an empty list means it passes)."""
    problems: list[str] = []
    sc, text, tags = ex.scenario, ex.text, ex.tags
    # format
    if ex.text != ex.text.strip() or not ex.text or len(ex.text) > MAX_INPUT_CHARS:
        problems.append("text is blank, padded or too long")
    expected = capture_messages(ex.text, ex.ref)
    if len(ex.messages) != 3 or ex.messages[0]["content"] != SYSTEM_PROMPT:
        problems.append("system prompt differs from production")
    if ex.messages[1] != expected[1]:
        problems.append("user message differs from what the production adapter sends")
    if ex.messages[2] != {"role": "assistant", "content": ex.assistant}:
        problems.append("assistant message differs from the label")
    payload = json.loads(ex.assistant)
    if tuple(payload) != REQUEST_KEYS:
        problems.append("label keys are not in transport-schema order")
    for profile in payload["profiles"]:
        if tuple(profile) != PROFILE_KEYS:
            problems.append("profile keys are not in transport-schema order")
    try:
        draft = parse(ex.assistant)
    except ValueError as exc:  # pydantic.ValidationError
        problems.append(f"label rejected by TravelRequestDraft: {str(exc)[:120]}")
        return problems
    if sc.budget is not None and Decimal(str(payload["budget_per_person"])) != sc.budget:
        problems.append("budget is not exactly representable as a JSON number")
    if (
        sc.indicative is not None
        and Decimal(str(payload["indicative_budget_per_person"])) != sc.indicative
    ):
        problems.append("indicative budget is not exactly representable as a JSON number")
    if draft.profiles and sum(p.traveller_count for p in draft.profiles) != draft.travellers:
        problems.append("profile counts do not sum to travellers")
    # grounding: what the label copies must be in the text
    for field, value in (("origin", sc.origin), ("destination", sc.destination)):
        if value and value not in text:
            problems.append(f"{field} {value!r} is not written verbatim in the text")
    names = [*sc.excluded, *(n for p in sc.profiles for n in (p.excluded or []))]
    for name in names:
        if name not in text:
            problems.append(f"supplier {name!r} is not written verbatim in the text")
    written = sc.indicative if sc.indicative is not None else sc.budget
    if written is not None and not _has(tags, ("budget.in_words",)):
        digits = re.sub(r"[\s  ,.]", "", text)
        if str(int(written)) not in digits:
            problems.append("budget digits are not in the text")
    if (
        sc.travellers
        and _has(tags, ("travellers.count",))
        and not _has(tags, ("travellers.correction",))
    ):
        style = next((t for t in tags if t.startswith("travellers.style_")), "")
        words = FR_NUMBERS.get(sc.travellers, "") + "|" + EN_NUMBERS.get(sc.travellers, "")
        if style.endswith("digit") and not re.search(rf"(?<!\d){sc.travellers}(?!\d)", text):
            problems.append("travellers digits are not in the text")
        if style.endswith("word") and not re.search(rf"\b(?:{words})\b", text.lower()):
            problems.append("travellers word is not in the text")
    # dates, re-read from the text
    for role, window, kind in (("dep", sc.dep, ex.dep_kind), ("ret", sc.ret, ex.ret_kind)):
        problems += _check_window(role, window, kind, ex)
    if sc.arrival_before and not mentions_date(sc.arrival_before, text):
        problems.append("arrival_before is not cited in the text")
    # the year must be the implied one when the text gives none
    for value in (*sc.dep, *sc.ret, sc.arrival_before):
        if value and str(value.year) not in text and value.isoformat() not in text:
            if _has(
                tags, ("date.rel", "date.flex", "date.duration", "date.before", "date.after_strict")
            ):
                continue
            if next_occurrence(value.month, value.day, ex.ref) != value:
                problems.append(f"year of {value} is not the next occurrence after {ex.ref}")
    # non-invention: what the label leaves empty must not be stated in the text
    no_date = not any((*sc.dep, *sc.ret, sc.arrival_before))
    if no_date and _DATE_LIKE.search(text) and not _has(tags, NULL_DATES_OK):
        problems.append("no date in the label but the text carries one")
    if sc.travellers is None and _PEOPLE.search(text) and not _has(tags, NULL_TRAV_OK):
        problems.append("travellers is null but the text states a head count")
    if (
        sc.budget is None
        and sc.indicative is None
        and _MONEY.search(text)
        and not _has(tags, NULL_BUDGET_OK)
    ):
        problems.append("budget is null but the text states an amount")
    if sc.profiles and not _has(tags, ("profiles.",)):
        problems.append("profiles present without a profile tag")
    spoken = ("travellers.count", "travellers.solo", "travellers.idiom", "travellers.arith",
              "travellers.dont", "travellers.group", "travellers.correction", "profiles.")  # fmt: skip
    if sc.travellers is not None and not _has(tags, spoken):
        problems.append("travellers is set but no sentence states a head count")
    problems += _check_profile_headcount(ex)
    if (sc.budget is not None or sc.indicative is not None) and not _has(
        tags, ("budget.", "profiles.")
    ):
        problems.append("budget is set but no sentence states a budget")
    problems += check_policies(ex)
    return problems


_WEEKDAYS = {
    "lundi": 0, "mardi": 1, "mercredi": 2, "jeudi": 3, "vendredi": 4, "samedi": 5, "dimanche": 6,
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
}  # fmt: skip
_COUNT_VALUES = {
    **{word: n for n, word in FR_NUMBERS.items()},
    **{word: n for n, word in EN_NUMBERS.items()},
    "a": 1,
    "une": 1,
}  # fmt: skip
_NUMBER = r"(\d{1,3}(?:[ \u202f\u00a0,]\d{3})+|\d+)(?:[.,](\d{1,2}))?"
_AMOUNT = re.compile(rf"€\s?{_NUMBER}|{_NUMBER}\s?(?:€|eur\b|euros?\b)", re.IGNORECASE)
_PEOPLE_PARTS = re.compile(r"\b(\d+)\s+(?:adultes?|enfants?)\b")
_SMALL_NUMBER = re.compile(
    r"(?<![\d,.\-/€$])(\d{1,2})(?![\d/]|[.,]\d)"
    r"(?!\s?(?:jours?|days?|semaines?|weeks?|nuits?|nights?|mois|months?|ans?|years?|h\b|%))",
    re.IGNORECASE,
)


def written_counts(text: str) -> Counter:
    """The small whole numbers a request writes, in digits or in words; dates and amounts are blanked."""
    plain = _AMOUNT.sub(" ", _DATE_LIKE.sub(" ", text))
    counts: Counter = Counter(int(digits) for digits in _SMALL_NUMBER.findall(plain))
    low = plain.lower()
    for word, value in _COUNT_VALUES.items():
        if word not in ("a", "une"):  # articles before a noun, not numbers
            counts[value] += len(re.findall(rf"(?<!\w){re.escape(word)}(?!\w)", low))
    return counts


def _check_profile_headcount(ex: Example) -> list[str]:
    """A label with profiles carries the total and every group's size: the text must write them.

    "2 d'entre nous ne partent pas avant le 28" does not tell that the group has 5 people: a label
    that says so teaches the model to invent a head count. The text must write the total, or the
    size of every group (each size as many times as it is needed).
    """
    sc = ex.scenario
    if not sc.profiles or sc.travellers is None:
        return []
    written = written_counts(ex.text)
    sizes = Counter(profile.count for profile in sc.profiles)
    if written[sc.travellers] or all(written[size] >= times for size, times in sizes.items()):
        return []
    message = (
        f"profiles: the text states neither the head count ({sc.travellers}) nor the size of "
        f"every group {sorted(sizes.elements())}"
    )
    return [message]


_STAY = re.compile(
    r"(\d+|[a-zé-]+)\s+(?:nuits?|nights?)|(une|deux|trois|a|two|three)\s+(?:semaines?|weeks?)",
    re.IGNORECASE,
)


def _amount_values(text: str) -> list[Decimal]:
    """Every amount written with a euro marker, before ('€500') or after ('500 euros')."""
    values = []
    for match in _AMOUNT.finditer(text):
        whole, cents = (
            (match.group(1), match.group(2)) if match.group(1) else (match.group(3), match.group(4))
        )
        whole = re.sub(r"[ \u202f\u00a0,]", "", whole)
        values.append(Decimal(f"{whole}.{cents}") if cents else Decimal(whole))
    return values


def check_policies(ex: Example) -> list[str]:
    """Does the label obey every policy that the example carries? Written from POLICIES.md."""
    problems: list[str] = []
    tags, sc, text, ref = set(ex.tags), ex.scenario, ex.text, ex.ref
    low = text.lower()

    def need(condition, message: str) -> None:
        if not condition:
            problems.append(message)

    if "travellers.oor" in tags:  # P-T1
        need(sc.travellers is None, "P-T1: a head count above 20 must be null")
        need(
            re.search(r"(?<!\d)(2[1-9]|[3-9]\d)(?!\d)", text), "P-T1: no count above 20 in the text"
        )
    if tags & {
        "travellers.approximate",
        "travellers.either_or",
        "travellers.lower_bound",
        "travellers.upper_bound",
        "travellers.uncertain",
        "travellers.unknown",
    }:  # P-T2
        need(sc.travellers is None, "P-T2: an approximate or alternative head count must be null")
    if "budget.total" in tags:  # P-B2
        need(sc.budget is None, "P-B2: a group total is never divided into a per-person budget")
    if "budget.foreign" in tags:  # P-B3
        need(sc.budget is None, "P-B3: a foreign currency amount must leave the budget null")
    if "budget.range" in tags:  # P-B4: the cap is the larger stated amount
        amounts = _amount_values(text)
        need(
            sc.budget is not None and amounts and sc.budget == max(amounts),
            "P-B4: a range must give its upper bound",
        )
    if "budget.approx" in tags:  # P-B5: the amount is indicative; the cap stays null
        amounts = _amount_values(text)
        need(
            len(amounts) == 1 and sc.indicative == amounts[0] and sc.budget is None,
            "P-B5: 'environ B' must fill the indicative amount with B and leave the cap null",
        )
    need(
        sc.indicative is None or "budget.approx" in tags,
        "P-B5: an indicative amount needs an approximation marker in the text",
    )
    if "date.rel_weekday.dep" in tags:  # P-D2
        named = re.search(
            r"\b("
            + "|".join(_WEEKDAYS)
            + r")\s+prochain|\bnext\s+("
            + "|".join(_WEEKDAYS)
            + r")\b",
            low,
        )
        word = (named.group(1) or named.group(2)) if named else None
        expected = next_weekday(ref, _WEEKDAYS[word]) if word else None
        need(
            expected and sc.dep == (expected, expected),
            "P-D2: weekday is not the next one after the reference date",
        )
    if "date.rel_next_week.dep" in tags:
        monday = ref + timedelta(days=7 - ref.weekday())
        need(
            sc.dep == (monday, monday + timedelta(days=6)),
            "P-D2: 'next week' is Monday to Sunday of the following week",
        )
    if "date.stay_range" in tags:  # P-D5
        need(
            sc.trip_type == "round_trip" and sc.dep[0] == sc.dep[1] and sc.ret[0] == sc.ret[1],
            "P-D5: a stay range is an exact departure, an exact return and a round trip",
        )
    if "date.either_or" in tags:  # P-D6
        need(not any(sc.dep), "P-D6: two alternative dates must leave the window empty")
    if "date.relative_idiom" in tags:  # P-D8
        days = 7 if "huit jours" in low else 14 if "quinze jours" in low else None
        expected = ref + timedelta(days=days) if days else None
        need(
            expected and sc.dep == (expected, expected),
            "P-D8: 'dans huit/quinze jours' is 7/14 days",
        )
    if "date.duration.ret" in tags and sc.dep[0]:  # P-D9
        match = _STAY.search(text)
        count = None
        if match and match.group(1):
            word = match.group(1).lower()
            count = int(word) if word.isdigit() else _COUNT_VALUES.get(word)
        elif match:
            count = 7 * _COUNT_VALUES.get(match.group(2).lower(), 0)
        expected = sc.dep[0] + timedelta(days=count) if count else None
        need(
            expected and sc.ret == (expected, expected),
            "P-D9: return is the departure plus the stated nights",
        )
    if "place.either_or" in tags:  # P-L2
        need(
            sc.destination is None,
            "P-L2: two alternative destinations must leave the destination null",
        )
    if "contradiction.travellers" in tags:  # P-C1
        need(sc.travellers is None, "P-C1: contradictory head counts must be null")
    if "contradiction.budget" in tags:
        need(sc.budget is None, "P-C1: contradictory budgets must be null")
    if "contradiction.destination" in tags:
        need(sc.destination is None, "P-C1: contradictory destinations must be null")
    if "contradiction.trip_vs_return" in tags:  # P-C2
        need(
            sc.trip_type is None and any(sc.ret),
            "P-C2: one-way with a return date keeps the windows, not the type",
        )
    if "direct.unrepresentable" in tags:  # P-F1
        need(sc.direct == "any", "P-F1: a preference for stopovers must never become 'required'")
    if "profiles.families_same" in tags:  # P-PROF-1
        stated = sum(int(n) for n in _PEOPLE_PARTS.findall(text))
        need(not sc.profiles, "P-PROF-1: families without different needs must create no profile")
        need(
            sc.travellers == stated, "P-PROF-1: travellers must be the sum of the people described"
        )
    if tags & {"date.return_before_departure", "date.explicit_past", "date.reversed_range"}:  # P-D7
        need(
            ex.status == "invalid",
            "P-D7: dates written wrongly must reach the validation as written",
        )
    if "place.typo" in tags:  # P-L1
        need(
            any(strip_accents(p).lower() not in KNOWN for p in (sc.origin, sc.destination) if p),
            "P-L1: a typo in a place name must be copied, not corrected",
        )
    return problems


def _check_window(role: str, window: tuple, kind: str, ex: Example) -> list[str]:
    low, high = window
    text = ex.text
    problems: list[str] = []
    label = f"{role} window {low}..{high}"
    if kind in ("none", "") and (low or high):
        for bound in (low, high):
            if bound and not mentions_date(bound, text):
                problems.append(f"{label}: date not cited")
        return problems
    if kind in ("fuzzy", "impossible") and (low or high):
        problems.append(f"{label}: expected no window for a {kind} date")
    elif kind == "exact" and not (low and low == high and mentions_date(low, text)):
        problems.append(f"{label}: exact date not cited")
    elif kind == "range" and not (
        low and high and mentions_date(low, text) and mentions_date(high, text)
    ):
        problems.append(f"{label}: range ends not cited")
    elif kind == "month" and not (low and mentions_month(low.month, text)):
        problems.append(f"{label}: month not cited")
    elif kind == "after" and not (low and mentions_date(low, text)):
        problems.append(f"{label}: 'after' date not cited")
    elif kind == "until" and not (high and mentions_date(high, text)):
        problems.append(f"{label}: 'until' date not cited")
    elif kind == "after_strict" and not (low and mentions_date(low - timedelta(days=1), text)):
        problems.append(f"{label}: 'après le' date not cited")
    elif kind == "before" and not (high and mentions_date(high + timedelta(days=1), text)):
        problems.append(f"{label}: 'avant le' date not cited")
    elif kind == "flex":
        centre = low + (high - low) / 2 if low and high else None
        if centre is None or not mentions_date(centre, text):
            problems.append(f"{label}: flex centre not cited")
    return problems


# --- the whole dataset ---------------------------------------------------------------------------


def shingles(text: str, size: int = 3) -> set:
    words = re.findall(r"\w+", normalise(text))
    return {tuple(words[i : i + size]) for i in range(max(1, len(words) - size + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def existing_evaluation_texts(root: Path) -> list[tuple[str, str]]:
    found = []
    for path in sorted((root / "data" / "eval").glob("request_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                found.append((f"{path.name}:{record.get('id')}", record["text"]))
    return found


def max_similarity(left: list[tuple[str, set]], right: list[tuple[str, set]]) -> tuple[float, str]:
    best, pair = 0.0, ""
    for name_a, set_a in left:
        for name_b, set_b in right:
            score = jaccard(set_a, set_b)
            if score > best:
                best, pair = score, f"{name_a} ~ {name_b}"
    return best, pair


def verify_dataset(data: dict[str, list[Example]], root: Path) -> dict:
    """Dataset-level gates. ``errors`` fail the build, ``warnings`` are reported."""
    errors: list[str] = []
    warnings: list[str] = []
    report: dict = {}
    for split, examples in data.items():
        bad = {ex.id: problems for ex in examples if (problems := verify_example(ex))}
        report[f"{split}_example_problems"] = len(bad)
        for example_id, problems in list(bad.items())[:20]:
            errors.append(f"{example_id}: {'; '.join(problems)}")
    # unique texts, across splits
    seen: dict[str, str] = {}
    for split, examples in data.items():
        for ex in examples:
            key = normalise(ex.text)
            if key in seen:
                errors.append(f"duplicate text between {seen[key]} and {ex.id}")
            seen[key] = ex.id
    # near duplicates across splits and against the existing evaluation sets
    grams = {
        split: [(ex.id, shingles(ex.text)) for ex in examples] for split, examples in data.items()
    }
    for held_out in ("validation", "test"):
        best, pair = max_similarity(grams[held_out], grams["train"])
        report[f"max_similarity_train_vs_{held_out}"] = round(best, 3)
        if best > 0.75:
            errors.append(f"{held_out} too close to train ({best:.2f}): {pair}")
    old = [(name, shingles(text)) for name, text in existing_evaluation_texts(root)]
    for split in data:
        best, pair = max_similarity(grams[split], old)
        report[f"max_similarity_{split}_vs_existing_eval"] = round(best, 3)
        if best > 0.5:
            errors.append(f"{split} overlaps an existing evaluation set ({best:.2f}): {pair}")
    # isolation of what must be unseen
    used = {split: {t for ex in examples for t in ex.templates} for split, examples in data.items()}
    if used["train"] & used["test"] or used["validation"] & used["test"]:
        errors.append("a phrasing template of the test split is also used by train/validation")
    report["templates"] = {split: len(items) for split, items in used.items()}
    refs = {split: {ex.ref for ex in examples} for split, examples in data.items()}
    if refs["train"] & refs["test"] or refs["train"] & refs["validation"]:
        errors.append("a reference date is shared between train and held-out splits")
    held_places = set(PLACES["test"]) | set(PLACES["validation"])
    held_suppliers = set(SUPPLIERS["test"]) | set(SUPPLIERS["validation"])
    for ex in data["train"]:
        used_names = {ex.scenario.origin, ex.scenario.destination, *ex.scenario.excluded}
        if (used_names - {None}) & (held_places | held_suppliers):
            errors.append(f"{ex.id}: a held-out place or supplier leaked into train")
            break
    report.update(distribution(data))
    errors += distribution_errors(report)
    report["coverage"] = coverage(data)
    for gap in report["coverage"]["gaps"]:
        (errors if gap["fatal"] else warnings).append(
            f"rule {gap['rule']} ({gap['title']}): train={gap['train']} validation={gap['validation']} test={gap['test']}"
        )
    return {"errors": errors, "warnings": warnings, "report": report}


def distribution(data: dict[str, list[Example]]) -> dict:
    out: dict = {}
    for split, examples in data.items():
        total = len(examples)
        count = Counter(
            t for ex in examples for t in ex.tags if t.startswith(("field.", "lang.", "style."))
        )
        out[f"{split}_fields"] = {tag: round(n / total, 3) for tag, n in sorted(count.items())}
        out[f"{split}_status"] = dict(Counter(ex.status for ex in examples))
        out[f"{split}_policies"] = dict(Counter(p for ex in examples for p in ex.policy))
    return out


def distribution_errors(report: dict) -> list[str]:
    fields = report["train_fields"]
    status = report["train_status"]
    total = sum(status.values())
    bounds = {
        "field.origin.null": (0.03, 0.30), "field.destination.null": (0.03, 0.30),
        "field.travellers.null": (0.06, 0.40), "field.budget.null": (0.06, 0.40),
        "field.trip_type.null": (0.08, 0.50), "field.trip_type.one_way": (0.10, 0.60),
        "field.trip_type.round_trip": (0.20, 0.80), "field.direct_flight.required": (0.08, 0.50),
        "field.direct_flight.preferred": (0.08, 0.50), "field.direct_flight.any": (0.20, 0.80),
        "field.excluded.0": (0.40, 0.90), "field.profiles.0": (0.65, 0.92),
        "lang.en": (0.08, 0.30),
    }  # fmt: skip
    errors = []
    for tag, (low, high) in bounds.items():
        share = fields.get(tag, 0.0)
        if not low <= share <= high:
            errors.append(f"train share of {tag} is {share:.3f}, expected in [{low}, {high}]")
    for name in ("ready", "needs_clarification", "invalid"):
        if status.get(name, 0) / total < 0.01:
            errors.append(f"train has fewer than 1% of '{name}' requests")
    return errors


def coverage(data: dict[str, list[Example]]) -> dict:
    """How many examples of every rule each split holds (the 'all the cases' evidence)."""
    triggered = {
        split: Counter(rule.id for ex in examples for rule in rules_for(ex.tags))
        for split, examples in data.items()
    }
    rows, gaps = [], []
    for rule in RULES:
        counts = {split: triggered[split][rule.id] for split in data}
        rows.append({"rule": rule.id, "group": rule.group, "title": rule.title, **counts})
        if counts["train"] < 3 or counts["test"] < 1:
            gaps.append(
                {"rule": rule.id, "title": rule.title, **counts, "fatal": counts["train"] < 3}
            )
    return {"rules": rows, "gaps": gaps}


# --- mutation self-test -------------------------------------------------------------------------------


def selftest(data: dict[str, list[Example]], root: Path) -> dict:
    """Corrupt examples on purpose: every mutant must be caught by a gate."""
    train = data["train"]

    def pick(predicate):
        return next(deepcopy(ex) for ex in train if predicate(ex))

    caught: dict[str, bool] = {}

    def check(name: str, example: Example) -> None:
        caught[name] = bool(verify_example(example))

    ex = pick(lambda e: e.scenario.destination and e.lang == "fr")
    ex.scenario.destination = "Atlantide"
    ex.label = ex.scenario.label()
    check("destination not in text", _reserialise(ex))

    ex = pick(
        lambda e: e.scenario.budget and "budget.in_words" not in e.tags and e.scenario.budget > 150
    )
    ex.scenario.budget = ex.scenario.budget + Decimal(7777)
    check("budget not in text", _reserialise(ex))

    ex = pick(lambda e: e.dep_kind == "exact" and e.scenario.dep[0])
    ex.scenario.dep = (
        ex.scenario.dep[0] + timedelta(days=3),
        ex.scenario.dep[0] + timedelta(days=3),
    )
    check("departure date moved", _reserialise(ex))

    ex = pick(lambda e: e.dep_kind == "until")
    ex.scenario.dep = (None, ex.scenario.dep[1] + timedelta(days=1))
    check("'au plus tard' off by one", _reserialise(ex))

    ex = pick(lambda e: e.dep_kind == "before")
    ex.scenario.dep = (None, ex.scenario.dep[1] + timedelta(days=1))
    check("'avant le' read as inclusive", _reserialise(ex))

    ex = pick(lambda e: e.dep_kind == "exact" and "date.exact.dep" in e.tags and e.lang == "fr")
    day = ex.scenario.dep[0]
    wrong_year = day.replace(year=day.year + 1) if day.month != 2 or day.day != 29 else day
    ex.scenario.dep = (wrong_year, wrong_year)
    check("wrong year", _reserialise(ex))

    ex = pick(
        lambda e: e.scenario.travellers is None and "travellers.absent_with_distractor" in e.tags
    )
    ex.scenario.travellers = 3
    check("distractor number read as head count", _reserialise(ex))

    ex = pick(
        lambda e: (
            not any(e.scenario.dep) and not any(e.scenario.ret) and e.recipe == "a_single_slot"
        )
    )
    ex.scenario.dep = (date(2027, 6, 1), date(2027, 6, 1))
    check("reference date invented as departure", _reserialise(ex))

    ex = pick(lambda e: e.scenario.excluded)
    ex.scenario.excluded = [*ex.scenario.excluded, "Skynet Air"]
    check("invented supplier", _reserialise(ex))

    ex = pick(lambda e: e.messages)
    ex.messages[0] = {"role": "system", "content": ex.messages[0]["content"] + " Be brief."}
    check("system prompt drifted", ex)

    ex = pick(lambda e: e.messages)
    ex.messages[1] = {
        "role": "user",
        "content": ex.messages[1]["content"].replace("Reference date", "Date"),
    }
    check("user template drifted", ex)

    ex = pick(lambda e: e.assistant)
    payload = json.loads(ex.assistant)
    ex.assistant = json.dumps(dict(reversed(list(payload.items()))), ensure_ascii=False)
    ex.messages[2] = {"role": "assistant", "content": ex.assistant}
    check("keys out of transport order", ex)

    ex = pick(lambda e: e.assistant)
    payload = json.loads(ex.assistant)
    payload["direct_flight"] = None
    ex.assistant = json.dumps(payload, ensure_ascii=False)
    ex.messages[2] = {"role": "assistant", "content": ex.assistant}
    check("direct_flight null (the v0.1.0 defect)", ex)

    ex = pick(lambda e: e.scenario.profiles)
    ex.scenario.travellers = (ex.scenario.travellers or 0) + 1
    check("profiles do not sum to travellers", _reserialise(ex))

    ex = pick(lambda e: e.scenario.profiles)  # sizes and total stay consistent, the text does not
    ex.scenario.profiles[-1].count += 1
    ex.scenario.travellers += 1
    caught["profile sizes not written in the text"] = any(
        "states neither the head count" in problem for problem in verify_example(_reserialise(ex))
    )

    ex = pick(lambda e: "budget.total" in e.tags)
    ex.scenario.budget = Decimal(1000)
    check("P-B2 total budget divided", _reserialise(ex))

    ex = pick(lambda e: "budget.approx" in e.tags)
    ex.scenario.budget, ex.scenario.indicative = ex.scenario.indicative, None
    check("P-B5 'environ B' kept as a cap (the base model's habit)", _reserialise(ex))

    ex = pick(lambda e: "budget.approx" in e.tags)
    ex.scenario.indicative = ex.scenario.indicative + Decimal(50)
    check("P-B5 margin written into the indicative amount", _reserialise(ex))

    ex = pick(lambda e: "budget.approx" in e.tags)
    ex.scenario.budget = ex.scenario.indicative
    check("P-B5 both the cap and the indicative amount filled", _reserialise(ex))

    ex = pick(lambda e: "travellers.oor" in e.tags)
    ex.scenario.travellers = 20
    check("P-T1 count above 20 clamped to 20", _reserialise(ex))

    ex = pick(lambda e: "direct.unrepresentable" in e.tags)
    ex.scenario.direct = "required"
    check("P-F1 preference for stopovers inverted", _reserialise(ex))

    ex = pick(lambda e: "date.relative_idiom" in e.tags and e.scenario.dep[0])
    shifted = ex.scenario.dep[0] + timedelta(days=1)
    ex.scenario.dep = (shifted, shifted)
    check("P-D8 'dans huit jours' off by one", _reserialise(ex))

    ex = pick(lambda e: "profiles.families_same" in e.tags)
    ex.scenario.travellers = (ex.scenario.travellers or 0) + 1
    check("P-PROF-1 head count off by one", _reserialise(ex))

    # a train text copied into the test split
    copy = deepcopy(data)
    copy["test"][0].text = copy["train"][0].text
    errors = verify_dataset(copy, root)["errors"]
    caught["duplicate across splits"] = any("duplicate text" in message for message in errors)
    return {"mutants": len(caught), "caught": sum(caught.values()), "detail": caught}


def _reserialise(ex: Example) -> Example:
    """Rebuild the assistant message from a mutated scenario (text stays unchanged)."""
    from .contract import serialise

    ex.label = ex.scenario.label()
    ex.assistant = serialise(ex.label)
    ex.messages[2] = {"role": "assistant", "content": ex.assistant}
    try:
        ex.status, ex.missing, ex.errors = status_of(parse(ex.assistant), ex.ref)
    except ValueError:  # the mutated label is invalid: verify_example reports it
        pass
    return ex
