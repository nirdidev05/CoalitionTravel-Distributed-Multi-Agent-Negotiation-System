"""One conversation about one travel request: understand, ground, ask, validate (final mission, P3).

The clarification loop used to live inside the ``plan_trip`` command (``_Command.from_text``). The API
and the interface need the same loop, one question at a time, so it is extracted here without a change
of rule: the command is now a thin driver of this session (its tests are the proof of equivalence).

How it works (audit of 2026-12-04, kept):

1. the model extracts a first draft (``understand_request``); the draft is *grounded* in the text
   (``ground_draft``) and then kept as the state of the request;
2. each answer is read deterministically first (``read_answer``); the model is called again only for
   what the answer did not settle, and may only fill empty fields;
3. a head count that only the model gave is asked back, never assumed (audit of 2026-12-08), and a
   head count the text hedges, conditions, extends or restricts counts as not given
   (``head_count``, safety layer);
4. at most ``MAX_CLARIFICATION_ROUNDS`` questions; then the session ends with ``needs_clarification``.

The session does no input or output: ``start`` and ``answer`` return an outcome, and the caller (the
command, the API) shows the question and brings the answer back. It never validates the request on the
person's behalf: ``assume_yes`` only means that no confirmation can be asked, so a head count that
needs one ends the session with ``needs_clarification`` instead of being accepted (``--yes`` never
accepts a critical ambiguity).

Every step is recorded in ``events`` (structured, no secret): the extraction with the exact model calls,
the grounding, each question, each answer and what was read from it. The history stores them.
"""

import asyncio
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from coalition_travel.application.clarification import (
    clear_travellers,
    find_travellers,
    ground_draft,
    merge_extraction,
    merge_missing,
    read_answer,
    replace_travellers,
)
from coalition_travel.application.head_count import (
    profile_conflict,
    read_total,
    travellers_provenance,
)
from coalition_travel.application.request_contracts import TravelRequestDraft, is_route_request
from coalition_travel.application.request_understanding import (
    RequestInputError,
    StructuredOutputError,
    understand_request,
    validate_request_draft,
    with_indicative_cap,
)

MAX_CLARIFICATION_ROUNDS = 3
ACCEPTED_ANSWERS = frozenset({"o", "oui"})
REJECTED_ANSWERS = frozenset({"n", "non"})
# A head count that only the model gave (the text does not say it) is asked back, never assumed
# (audit of 2026-12-08). Only for the real model: a recorded draft is not a guess.
CONFIRM_TRAVELLERS = (
    "Je n'ai pas trouvé le nombre de voyageurs dans votre demande (proposition : {proposed}). "
    "Combien de personnes voyagent ? Répondez par le nombre, ou « o » pour confirmer {proposed}."
)
CONFIRM_TRAVELLERS_OTHER = (
    "Votre demande semble indiquer {read} voyageur(s), mais {proposed} ont été compris. "
    "Combien de personnes voyagent ? Répondez par le nombre, ou « o » pour garder {proposed}."
)
CONFLICT_ONE_PROFILE = (
    "Contradiction : le profil « {profile} » compte {size} personne(s), "
    "plus que les {count} annoncée(s). "
)
CONFLICT_PROFILES = "Contradiction : les profils décrits comptent {size} personne(s), pas {count}. "

# A leading word of correction in the answer to the confirmation question ("non, 4"): the person
# is answering the question, so the number after it is the answer, not an ambiguous retraction.
_CORRECTING_WORD = re.compile(
    r"^\s*(?:non pardon|no sorry|non|no|plutôt|plutot|rather|finalement|en fait|correction)\b"
    r"[\s,:;.!-]*",
    re.IGNORECASE,
)

Status = Literal[
    "ready", "question", "needs_clarification", "invalid", "unknown_place", "forbidden_terms"
]
QuestionKind = Literal["missing_fields", "confirm_travellers", "unknown_place"]


@dataclass(frozen=True)
class Question:
    kind: QuestionKind
    text: str  # the whole prompt, "Précision n/3 : ..." included, as the command prints it
    round: int  # 1-based number of the question
    fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class Outcome:
    status: Status
    request: TravelRequestDraft | None = None  # ready: the request to validate
    question: Question | None = None  # question: what to ask
    missing_fields: tuple[str, ...] = ()  # needs_clarification
    errors: tuple[str, ...] = ()  # invalid
    unknown_fields: tuple[str, ...] = ()  # unknown_place
    forbidden_paths: tuple[str, ...] = ()  # forbidden_terms
    rounds: int = 0
    route: bool = False  # the request carries the route fields (I4)
    notes: Mapping[str, str] = field(
        default_factory=dict
    )  # where a value of the summary comes from


class RequestSession:
    """The state of one request across its clarification rounds (no input, no output)."""

    def __init__(
        self,
        extractor,
        reference_date: date,
        *,
        source: str = "llm",
        assume_yes: bool = False,
        places=None,
        forbidden_fields: Callable[[TravelRequestDraft], tuple[str, ...]] = lambda _: (),
        clarification_questions: Mapping[str, str] | None = None,
        unknown_place_message: Callable[[tuple[str, ...], tuple[str, ...]], str] | None = None,
    ):
        self.extractor = extractor
        self.reference_date = reference_date
        self.source = source
        self.assume_yes = assume_yes
        self.places = places  # a place directory (resolve, names); None for a v1 request
        self.forbidden_fields = forbidden_fields
        self.clarification_questions = clarification_questions or {}
        self.unknown_place_message = unknown_place_message
        self.route = False
        self.events: list[dict] = []
        self.text = ""
        self.state: TravelRequestDraft | None = None
        self.confirmed: int | None = None  # the head count the person gave or confirmed
        self.notice = ""
        self.rounds = 0
        self._pending: tuple | None = None  # (kind, fields) of the question being asked

    # --- observability ----------------------------------------------------------------------

    def _record(self, step: str, **details) -> None:
        self.events.append({"step": step, "round": self.rounds, **details})

    def _calls_since(self, before: int) -> list[dict]:
        log = getattr(self.extractor, "call_log", None)
        return [] if log is None else [call.to_dict() for call in list(log)[before:]]

    def _call_count(self) -> int:
        return len(getattr(self.extractor, "call_log", ()) or ())

    # --- entry points -----------------------------------------------------------------------

    def start(self, text: str) -> Outcome:
        """First extraction and grounding; returns the first question or the end of the session."""
        self.text = text
        before = self._call_count()
        try:
            result = asyncio.run(
                understand_request(text, self.extractor, self.reference_date, finalise=False)
            )
        except RequestInputError as exc:
            self._record("extraction", status="invalid", errors=[str(exc)])
            return Outcome("invalid", errors=(str(exc),), route=self.route)
        except Exception as exc:
            self._record(
                "extraction", status="error", error=type(exc).__name__,
                llm_calls=self._calls_since(before),
            )  # fmt: skip
            raise
        self._record(
            "extraction",
            status=result.status,
            missing_fields=list(result.missing_fields),
            model=result.model,
            latency_ms=result.latency_ms,
            llm_calls=self._calls_since(before),
        )
        if result.request is None:
            return Outcome("invalid", errors=tuple(result.errors), route=self.route)
        self.state = ground_draft(result.request, text, self.reference_date)
        self._record(
            "grounding",
            travellers_model=result.request.travellers,
            travellers_grounded=self.state.travellers,
        )
        self.notice = self._profile_notice(self.state, read_total(text).value)
        return self._advance()

    def answer(self, line: str) -> Outcome:
        """The person's answer to the pending question. ``""`` is the end of the input."""
        if self._pending is None or self.state is None:
            raise RuntimeError("no question is pending")
        kind, fields = self._pending
        self._pending = None
        if line == "":  # end of input: the question stays unanswered, the session ends
            self._record("answer", kind=kind, end_of_input=True)
            if kind == "unknown_place":
                return Outcome("unknown_place", unknown_fields=fields, route=self.route)
            return Outcome(
                "needs_clarification", missing_fields=fields, rounds=self.rounds, route=self.route
            )
        typed = line.rstrip("\n")
        self.text = self.text + "\n" + typed
        if kind == "unknown_place":
            self.state = self._answer_places(self.state, fields, line)
            self._record("answer", kind=kind, chars=len(typed))
        elif kind == "confirm_travellers":
            self.state, self.confirmed, self.notice = self._read_confirmation(self.state, line)
            self._record("answer", kind=kind, chars=len(typed), confirmed=self.confirmed)
        else:
            self._answer_missing(fields, line)
        self.rounds += 1
        return self._advance()

    def answer_text(self, text: str) -> Outcome:
        """``answer`` for a typed text (a blank text is an empty line, not the end of input)."""
        return self.answer(text.rstrip("\n") + "\n")

    # --- the loop -----------------------------------------------------------------------------

    def _advance(self) -> Outcome:
        state = self.state
        request = with_indicative_cap(state)  # after grounding; the state itself stays raw
        result = validate_request_draft(request, self.reference_date)
        self.route = is_route_request(request)
        forbidden = tuple(self.forbidden_fields(request))
        if forbidden:
            self._record("validation", status="forbidden_terms", fields=list(forbidden))
            return Outcome("forbidden_terms", forbidden_paths=forbidden, route=self.route)
        if self.route:
            resolved, unknown = self._resolve_places(request)
            if unknown:  # a clarification round that lists the known places
                self._record("validation", status="unknown_place", fields=list(unknown))
                if self.rounds == MAX_CLARIFICATION_ROUNDS:
                    return Outcome("unknown_place", unknown_fields=unknown, route=self.route)
                message = self.unknown_place_message(unknown, tuple(self.places.names))
                return self._ask(
                    "unknown_place", f"Précision {self.rounds + 1}/{MAX_CLARIFICATION_ROUNDS} : "
                    f"{message} ", unknown,
                )  # fmt: skip
            request = resolved
        if result.status == "ready":
            question = self._total_to_confirm(state)
            if question is None:
                notes = self._origin_notes(state)
                self._record("validation", status="ready", notes=dict(notes))
                return Outcome("ready", request=request, rounds=self.rounds, route=self.route,
                               notes=notes)  # fmt: skip
            self._record("validation", status="needs_confirmation", question=question)
            prefix = f"Précision {self.rounds + 1}/{MAX_CLARIFICATION_ROUNDS} : {self.notice}"
            if self.assume_yes or self.rounds == MAX_CLARIFICATION_ROUNDS:
                return Outcome("needs_clarification", missing_fields=("travellers",),
                               rounds=self.rounds, route=self.route)  # fmt: skip
            return self._ask("confirm_travellers", f"{prefix}{question} ", ("travellers",))
        if result.status == "invalid":
            self._record("validation", status="invalid", errors=list(result.errors))
            return Outcome("invalid", errors=tuple(result.errors), route=self.route)
        missing = tuple(result.missing_fields)
        self._record("validation", status="needs_clarification", missing_fields=list(missing))
        if self.rounds == MAX_CLARIFICATION_ROUNDS:
            return Outcome("needs_clarification", missing_fields=missing, rounds=self.rounds,
                           route=self.route)  # fmt: skip
        questions = " ".join(self.clarification_questions[name] for name in missing)
        prefix = f"Précision {self.rounds + 1}/{MAX_CLARIFICATION_ROUNDS} : {self.notice}"
        self.notice = ""
        return self._ask("missing_fields", f"{prefix}{questions} ", missing)

    def _ask(self, kind: QuestionKind, text: str, fields: tuple[str, ...]) -> Outcome:
        self._pending = (kind, fields)
        question = Question(kind, text, self.rounds + 1, tuple(fields))
        self._record("question", kind=kind, fields=list(fields), text=text)
        return Outcome("question", question=question, rounds=self.rounds, route=self.route)

    def _answer_missing(self, missing: tuple[str, ...], line: str) -> None:
        # "non, 4" answers the question as "4" does: a leading word of correction is conversation
        values = read_answer(_CORRECTING_WORD.sub("", line, count=1), missing, self.reference_date)
        self.state = merge_missing(self.state, values)
        if "travellers" in values:
            if self.state.travellers == values["travellers"]:
                self.confirmed = self.state.travellers  # the person said it
            else:
                self.notice = self._profile_notice(self.state, values["travellers"])
        unsettled = [name for name in missing if getattr(self.state, name) is None]
        used_model = False
        if len(unsettled) == len(missing):  # nothing read: the model as a fallback
            before = self._call_count()
            extracted = self._fallback_extraction(self.text)
            used_model = True
            if extracted is not None:
                self.state = merge_extraction(self.state, extracted, unsettled)
            self._record("fallback_extraction", filled=extracted is not None,
                         llm_calls=self._calls_since(before))  # fmt: skip
        self._record(
            "answer",
            kind="missing_fields",
            fields=list(missing),
            read=sorted(values),
            settled=[name for name in missing if getattr(self.state, name) is not None],
            model_fallback=used_model,
        )

    # --- helpers (the former methods of the command) ----------------------------------------------

    def _resolve_places(self, draft):
        """D-I4-9: canonical names for a route request, or the unknown place fields."""
        unknown, names = [], {}
        for name in ("origin", "destination"):
            spelling = getattr(draft, name)
            if spelling is None:
                continue
            canonical = self.places.resolve(spelling)
            if canonical is None:
                unknown.append(name)
            else:
                names[name] = canonical
        if unknown:
            return None, tuple(unknown)
        return TravelRequestDraft.model_validate(draft.model_dump(mode="json") | names), ()

    def _profile_notice(self, state, count) -> str:
        """A stated total that the profiles contradict, worded for the next question."""
        if state.travellers is not None or count is None:
            return ""
        conflict = profile_conflict(state, count)
        if conflict is None:
            return ""
        if conflict.profile_id is not None:
            return CONFLICT_ONE_PROFILE.format(
                profile=conflict.profile_id, size=conflict.represented, count=count
            )
        return CONFLICT_PROFILES.format(size=conflict.represented, count=count)

    def _total_to_confirm(self, state):
        """The question asking back a head count that only the model gave, else None."""
        if self.source != "llm" or state.travellers is None or state.travellers == self.confirmed:
            return None
        if travellers_provenance(state, self.text) != "model_only":
            return None
        read = read_total(self.text).value
        if read is not None and read != state.travellers:
            return CONFIRM_TRAVELLERS_OTHER.format(read=read, proposed=state.travellers)
        return CONFIRM_TRAVELLERS.format(proposed=state.travellers)

    def _read_confirmation(self, state, answer):
        """(state, confirmed head count, notice) after the answer to the confirmation question."""
        proposed = state.travellers
        reply = answer.strip().casefold()
        if reply in ACCEPTED_ANSWERS:
            return state, proposed, ""
        if reply in REJECTED_ANSWERS:
            return clear_travellers(state), None, ""
        # the natural way to correct the proposal: "non, 4", "non pardon 4", "plutôt 5"
        answer = _CORRECTING_WORD.sub("", answer, count=1)
        count = find_travellers(answer, bare_number_allowed=True)
        if count is None:
            return state, None, ""  # not understood: the question comes back
        if count == proposed:
            return state, proposed, ""
        replaced = replace_travellers(state, count)
        if replaced.travellers == count:
            return replaced, count, ""
        return replaced, None, self._profile_notice(replaced, count)

    def _origin_notes(self, state) -> dict[str, str]:
        """Where the head count of the validated request comes from, when it is worth saying."""
        said = self.source == "llm" and state.travellers not in (None, self.confirmed)
        if said and travellers_provenance(state, self.text) == "derived":
            return {"travellers": "derived"}
        return {}

    def _fallback_extraction(self, text):
        """The model on the accumulated text; a schema-invalid output is no progress."""
        try:
            result = asyncio.run(
                understand_request(text, self.extractor, self.reference_date, finalise=False)
            )
        except (RequestInputError, StructuredOutputError):
            return None
        if result.request is None:
            return None
        return ground_draft(result.request, text, self.reference_date)

    def _answer_places(self, state, unknown, answer):
        """An unknown place is replaced by the answer when it names a known place."""
        spelling = answer.strip()
        if len(unknown) == 1 and self.places.resolve(spelling) is not None:
            values = {unknown[0]: spelling}
        else:
            extracted = self._fallback_extraction(self.text)
            if extracted is None:
                return state
            values = {name: getattr(extracted, name) for name in unknown}
        values = {name: value for name, value in values.items() if value is not None}
        try:
            return TravelRequestDraft.model_validate(state.model_dump(mode="python") | values)
        except ValueError:
            return state
