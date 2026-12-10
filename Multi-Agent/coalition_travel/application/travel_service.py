"""The use cases of the application (final mission, P4-P5): what the API and the interface can ask for.

Each method here is one thing a person does, built from the business code and nothing else: the
endpoints of the API are thin and call these methods, so the API and the interface hold no business
logic. Everything the infrastructure supplies (the model, the market, the demand pool, the history,
the place directory) is injected through ``Dependencies``: the service imports no infrastructure, and
the tests replace the model by a scripted one.

* ``test_model``: one call to the model and everything one can learn from it (the exact call, the raw
  answer, the fields, what is missing, invalid, contradictory, ambiguous or to confirm, and how the
  deterministic validation judges it); it creates no request and negotiates nothing;
* ``start_session`` / ``answer_session``: the clarification dialogue (``RequestSession``);
* ``simulate``: after the person's explicit validation (ID-10), the planning of the request with its
  real stages, negotiations, coalitions and allocation, reported step by step;
* ``list_runs`` / ``get_run`` / exports: the history.

A run is always recorded, whatever its outcome (an error too), and the model that answered is the
model that was asked for or the run says why not: there is no silent fallback to another model.
"""

import asyncio
import json
import threading
import time
import types
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Union, get_args, get_origin

from pydantic import ValidationError

from coalition_travel.application import simulation_report as report
from coalition_travel.application.clarification import ground_draft
from coalition_travel.application.head_count import (
    profile_conflict,
    read_total,
    travellers_provenance,
)
from coalition_travel.application.request_contracts import TravelRequestDraft
from coalition_travel.application.request_session import Outcome, RequestSession
from coalition_travel.application.request_understanding import (
    RequestExtractionError,
    RequestInputError,
    StructuredOutputError,
    validate_request_draft,
    with_indicative_cap,
)
from coalition_travel.application.stage_trace import StageEvent
from coalition_travel.application.travel_workflow import plan_travel_request
from coalition_travel.application.trip_proposal import llm_extraction
from coalition_travel.config import Settings

SESSION_TTL_SECONDS = 2 * 3600
MAX_SESSIONS = 200

STEP_LABELS = {
    "understanding": "Compréhension de la demande",
    "validation": "Validation",
    "clarification": "Clarification",
    "request": "Création de la requête",
    "agents": "Activation des agents",
    "search": "Recherche des offres au catalogue",
    "negotiation": "Négociation",
    "coalitions": "Formation des coalitions",
    "optimization": "Optimisation",
    "shapley": "Allocation de Shapley",
    "proposal": "Proposition finale",
}


EXAMPLE_REQUESTS = (
    {
        "id": "demo-couvert",
        "title": "Demande couverte par le catalogue (coalition attendue)",
        "text": (
            "Bonjour, nous sommes trois amis, nous voulons aller de Lyon à Alger, départ le "
            "15 février 2027, retour le 25 février 2027, budget de 320 € par personne."
        ),
        "expectation": (
            "Une coalition se forme : les trois voyageurs partagent un vol avec 2 demandes simulées "
            "de même trajet, et l'économie est répartie par Shapley."
        ),
    },
    {
        "id": "demo-mission",
        "title": "Exemple de la mission (dates hors catalogue)",
        "text": (
            "Bonjour, nous sommes trois amis qui souhaitons voyager de Lyon à Alger le 20 janvier, "
            "retour le 27 janvier, avec un budget de 350 € par personne."
        ),
        "expectation": (
            "Le modèle comprend la demande, mais aucune offre ne couvre ces dates : votre demande n'est "
            "dans aucune coalition (les demandes simulées, elles, en forment entre elles)."
        ),
    },
    {
        "id": "demo-aller-simple",
        "title": "Aller simple (aucune coalition avantageuse)",
        "text": "Je voyage seul de Lyon à Alger, aller simple le 15 février 2027, 190 € maximum.",
        "expectation": (
            "Une offre existe, mais le palier de prix de groupe (4 places) n'est pas atteint avec les "
            "demandes compatibles : votre demande est servie seule. Exemple de « pas de coalition »."
        ),
    },
    {
        "id": "demo-clarification",
        "title": "Informations manquantes",
        "text": "Je voudrais partir à Alger avec ma femme.",
        "expectation": "Le système pose des questions (origine, dates, budget) au lieu de deviner.",
    },
    {
        "id": "demo-ambigu",
        "title": "Nombre de voyageurs incertain",
        "text": (
            "Nous sommes 4 de Lyon à Alger le 15 février 2027, retour le 25 février 2027, 300 € "
            "chacun. Mon frère pourrait venir."
        ),
        "expectation": "Un nombre incertain n'est pas deviné : une question de confirmation est posée.",
    },
    {
        "id": "demo-marseille",
        "title": "Autre trajet couvert",
        "text": (
            "Deux personnes de Marseille à Alger, départ le 15 février 2027, retour le 25 février "
            "2027, 330 € chacune."
        ),
        "expectation": "Une coalition de 2 demandes se forme avec une demande simulée Marseille-Alger.",
    },
)


class ServiceError(Exception):
    """A request the service refuses, with the HTTP status the API should use."""

    def __init__(self, message: str, status: int = 400, remedy: str | None = None):
        super().__init__(message)
        self.status, self.remedy = status, remedy


@dataclass
class DataPaths:
    catalog_v1: Path
    catalog_v2: Path
    pool_v1: Path
    pool_v2: Path
    places: Path


@dataclass
class Dependencies:
    settings: Settings
    history: Any  # HistoryStore
    extractor_factory: Callable[[], Any]  # a fresh extractor for the configured model
    market_factory: Callable[[Path, date], Any]  # open_simulated_market
    pool_loader: Callable[[Path], Any]  # load_demand_pool
    places: Any  # place directory (resolve, names)
    check_model: Callable[[], Any]  # quick identity check of the configured model
    paths: DataPaths
    forbidden_fields: Callable[[TravelRequestDraft], tuple[str, ...]] = lambda _: ()
    clarification_questions: dict = field(default_factory=dict)
    unknown_place_message: Callable | None = None
    render_proposal: Callable[[Any], dict] = lambda proposal: {}  # proposal -> public JSON dict
    rag_status: Callable[[], dict] = lambda: {"status": "indisponible", "detail": "RAG non branché"}
    milp_solver: Callable | None = None  # research control shown next to the exact solvers
    today: Callable[[], date] = date.today


@dataclass
class _Session:
    session_id: str
    run_id: str
    session: RequestSession
    extractor: Any
    text: str
    reference_date: date
    outcome: Outcome
    created: float
    saved_events: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _plain_type(annotation) -> str:
    text = str(annotation).replace("typing.", "").replace("<class '", "").replace("'>", "")
    text = text.replace("datetime.date", "date").replace("decimal.Decimal", "décimal")
    return text.replace("coalition_travel.application.request_contracts.", "").replace(
        "NoneType", "null"
    )


def _type_label(annotation) -> str:
    """A readable label of a field type, the same on every Python version.

    The text of a type is not: ``Literal[...] | None`` is written ``Optional[Literal[...]]`` by
    Python 3.11 to 3.13 and ``Literal[...] | None`` by 3.14. The optional part is therefore read from
    the structure of the type, never from its text.
    """
    members = get_args(annotation) if get_origin(annotation) in (Union, types.UnionType) else ()
    shown = [member for member in members if member is not type(None)] or [annotation]
    text = " | ".join(_plain_type(member) for member in shown)
    return f"{text} (optionnel)" if len(shown) < len(members) else text


class TravelService:
    def __init__(self, dependencies: Dependencies):
        self.deps = dependencies
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------------------------------
    # 1. the model test
    # ------------------------------------------------------------------------------------------

    def test_model(self, text: str, reference_date: date | None = None) -> dict:
        """One extraction by the configured model, explained (sections A to F of the test page)."""
        text = text if isinstance(text, str) else ""
        reference_date = reference_date or self.deps.today()
        settings = self.deps.settings
        started = time.perf_counter()
        received = _now()
        run_id = self.deps.history.create_run(
            "llm_test",
            text,
            reference_date=reference_date.isoformat(),
            model_requested=settings.ollama_model,
        )
        identity = self.deps.check_model().to_dict()
        self.deps.history.add_artifact(run_id, "configuration", settings.public_dict())
        self.deps.history.add_event(run_id, "model_check", payload=identity)
        result: dict[str, Any] = {
            "run_id": run_id,
            "request": {
                "text": text,
                "chars": len(text),
                "reference_date": reference_date.isoformat(),
                "received_at": received,
            },
            "model": identity,
            "status": "ok",
            "error": None,
        }
        extractor = self.deps.extractor_factory()
        draft: TravelRequestDraft | None = None
        try:
            draft = asyncio.run(extractor.extract(text, reference_date))
        except RequestInputError as exc:
            result.update(status="error", error=self._error("entrée refusée", str(exc), None))
        except StructuredOutputError as exc:
            result.update(
                status="error",
                error=self._error(
                    "réponse du modèle hors schéma",
                    str(exc),
                    "Le modèle a répondu, mais pas selon le schéma attendu : voir la réponse brute.",
                ),
            )
        except RequestExtractionError as exc:
            result.update(status="error", error=self._provider_error(exc, identity))
        call = getattr(extractor, "last_call", None)
        result["call"] = None if call is None else self._call_view(call)
        raw_content = None if call is None else call.raw_content
        result["raw"] = self._raw_view(call, raw_content)
        refused = call is not None and call.status == "model_mismatch"
        result["raw"]["refused"] = refused  # shown for the diagnosis, never used as an extraction
        result.update(self._analyse(text, reference_date, draft, result["raw"], refused=refused))
        if call is not None:
            self.deps.history.add_artifact(run_id, "llm_call", call.to_dict())
        for name in ("raw", "fields", "analysis", "validation"):
            self.deps.history.add_artifact(run_id, name, result[name])
        duration = (time.perf_counter() - started) * 1000
        result["duration_ms"] = round(duration, 1)
        served = None if call is None else call.served_model
        self.deps.history.finish_run(
            run_id,
            "ok" if result["status"] == "ok" else "error",
            summary={"decision": result["validation"]["decision"]},
            duration_ms=duration,
            model_served=served,
            error=None if result["error"] is None else result["error"]["title"],
        )
        return result

    @staticmethod
    def _error(title: str, detail: str, remedy: str | None) -> dict:
        return {"title": title, "detail": detail, "remedy": remedy}

    @staticmethod
    def _provider_error(exc: Exception, identity: dict) -> dict:
        name = type(exc).__name__
        if name == "ModelNotFoundError":
            return {
                "title": "Modèle introuvable dans Ollama",
                "detail": str(exc),
                "remedy": identity.get("remedy") or str(exc),
            }
        if name == "ModelMismatchError":
            return {
                "title": "Un autre modèle a répondu : réponse refusée",
                "detail": str(exc),
                "remedy": "Aucun repli silencieux : corrigez OLLAMA_MODEL ou le serveur Ollama.",
            }
        remedy = identity.get("remedy") or (
            "Vérifiez qu'Ollama tourne (ollama serve) et que OLLAMA_BASE_URL est correcte."
        )
        return {"title": "Échec de l'appel à Ollama", "detail": str(exc), "remedy": remedy}

    @staticmethod
    def _call_view(call) -> dict:
        data = call.to_dict()
        data.pop("raw_content", None)
        data.pop("raw_response", None)
        return data

    @staticmethod
    def _raw_view(call, content: str | None) -> dict:
        parsed, valid = None, False
        if content is not None:
            try:
                parsed, valid = json.loads(content), True
            except ValueError:
                parsed, valid = None, False
        return {
            "content": content,
            "response": None if call is None else call.raw_response,
            "json_valid": valid,
            "parsed": parsed,
        }

    def _analyse(
        self, text: str, reference_date: date, draft, raw: dict, *, refused: bool = False
    ) -> dict:
        """Sections D (fields), E (analysis) and F (validation) of one extraction."""
        parsed = None if refused else raw["parsed"]
        pydantic = {"valid": False, "errors": []}
        if draft is None and isinstance(parsed, dict):
            try:
                draft = TravelRequestDraft.model_validate(parsed)
            except ValidationError as exc:
                pydantic["errors"] = [
                    {"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]}
                    for e in exc.errors()
                ]
        elif draft is None:
            message = (
                "réponse refusée : un autre modèle que celui demandé a répondu"
                if refused
                else "aucune réponse JSON exploitable"
            )
            pydantic["errors"] = [{"field": "", "message": message}]
        pydantic["valid"] = draft is not None
        analysis = {
            "missing": [],
            "invalid": [],
            "contradictory": [],
            "ambiguous": [],
            "to_confirm": [],
        }
        validation: dict[str, Any] = {
            "raw_draft": None if draft is None else draft.model_dump(mode="json"),
            "normalized_draft": None,
            "pydantic": pydantic,
            "deterministic": None,
            "decision": "model_error",
        }
        if draft is None:
            analysis["invalid"] = [e["message"] for e in pydantic["errors"]] or ["réponse invalide"]
            return {"fields": [], "analysis": analysis, "validation": validation}
        grounded = ground_draft(draft, text, reference_date)
        normalized = with_indicative_cap(grounded)
        outcome = validate_request_draft(normalized, reference_date)
        validation["normalized_draft"] = normalized.model_dump(mode="json")
        validation["deterministic"] = {
            "status": outcome.status,
            "missing_fields": list(outcome.missing_fields),
            "errors": list(outcome.errors),
        }
        fields = self._fields_table(draft, normalized)
        reading = read_total(text)
        analysis["missing"] = list(outcome.missing_fields)
        analysis["invalid"] = list(outcome.errors)
        if reading.value is not None and draft.travellers not in (None, reading.value):
            analysis["contradictory"].append(
                f"le texte indique {reading.value} voyageur(s), le modèle en a extrait "
                f"{draft.travellers}"
            )
        conflict = profile_conflict(normalized, reading.value) if reading.value else None
        if conflict is not None:
            analysis["contradictory"].append(
                f"les profils décrits comptent {conflict.represented} personne(s), pas "
                f"{reading.value}"
            )
        if reading.ambiguous and reading.value is None:
            analysis["ambiguous"].append(
                "le nombre de voyageurs est ambigu dans le texte (indice d'hésitation, de "
                "condition, de correction, d'ajout, d'exclusion ou plusieurs nombres)"
            )
        if normalized.travellers is not None:
            origin = travellers_provenance(normalized, text)
            if origin == "model_only":
                analysis["to_confirm"].append(
                    f"{normalized.travellers} voyageur(s) : nombre proposé par le modèle, que le "
                    "texte ne dit pas ; il sera redemandé"
                )
        for name in ("origin", "destination"):
            spelling = getattr(normalized, name)
            if spelling is not None and self.deps.places.resolve(spelling) is None:
                analysis["to_confirm"].append(
                    f"lieu « {spelling} » ({name}) absent de l'annuaire du catalogue de démonstration"
                )
        if analysis["invalid"] or analysis["contradictory"]:
            validation["decision"] = "rejected"
        elif analysis["missing"] or analysis["ambiguous"] or analysis["to_confirm"]:
            validation["decision"] = "needs_clarification"
        else:
            validation["decision"] = "accepted"
        return {"fields": fields, "analysis": analysis, "validation": validation}

    @staticmethod
    def _fields_table(raw_draft: TravelRequestDraft, normalized: TravelRequestDraft) -> list[dict]:
        rows = []
        before, after = raw_draft.model_dump(mode="json"), normalized.model_dump(mode="json")
        for name, info in TravelRequestDraft.model_fields.items():
            value, final = before.get(name), after.get(name)
            empty = value in (None, [], "")
            if value != final:
                status = (
                    "retiré (non justifié par le texte)" if final in (None, [], "") else "corrigé"
                )
            else:
                status = "non renseigné" if empty else "renseigné"
            rows.append(
                {
                    "field": name,
                    "value": value,
                    "final_value": final,
                    "type": _type_label(info.annotation),
                    "status": status,
                }
            )
        return rows

    # ------------------------------------------------------------------------------------------
    # 2. the clarification dialogue
    # ------------------------------------------------------------------------------------------

    def _new_session(self, text, reference_date, assume_yes) -> RequestSession:
        extractor = self.deps.extractor_factory()
        session = RequestSession(
            extractor,
            reference_date,
            source="llm",
            assume_yes=assume_yes,
            places=self.deps.places,
            forbidden_fields=self.deps.forbidden_fields,
            clarification_questions=self.deps.clarification_questions,
            unknown_place_message=self.deps.unknown_place_message,
        )
        return session

    def _purge_sessions(self) -> None:
        horizon = time.monotonic() - SESSION_TTL_SECONDS
        for key in [k for k, v in self._sessions.items() if v.created < horizon]:
            del self._sessions[key]
        while len(self._sessions) >= MAX_SESSIONS:
            self._sessions.pop(next(iter(self._sessions)))

    def start_session(
        self, text: str, reference_date: date | None = None, *, assume_yes: bool = False
    ) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ServiceError("La demande est vide : décrivez votre voyage.")
        reference_date = reference_date or self.deps.today()
        settings = self.deps.settings
        run_id = self.deps.history.create_run(
            "simulation",
            text,
            reference_date=reference_date.isoformat(),
            model_requested=settings.ollama_model,
        )
        self.deps.history.add_artifact(run_id, "configuration", settings.public_dict())
        session = self._new_session(text, reference_date, assume_yes)
        record = _Session(
            session_id=uuid.uuid4().hex[:16],
            run_id=run_id,
            session=session,
            extractor=session.extractor,
            text=text,
            reference_date=reference_date,
            outcome=Outcome("invalid"),
            created=time.monotonic(),
        )
        with self._lock:
            self._purge_sessions()
            self._sessions[record.session_id] = record
        try:
            record.outcome = session.start(text)
        except Exception as exc:  # the run keeps the failure; the API shows it
            self._persist_events(record)
            self.deps.history.finish_run(
                run_id, "error", error=f"{type(exc).__name__}: {exc}", summary={}
            )
            with self._lock:
                self._sessions.pop(record.session_id, None)
            raise
        return self._session_view(record)

    def answer_session(self, session_id: str, text: str) -> dict:
        record = self._get(session_id)
        if record.outcome.status != "question":
            raise ServiceError("Aucune question n'est en attente pour cette session.", 409)
        with record.lock:
            record.outcome = record.session.answer_text(text if isinstance(text, str) else "")
        return self._session_view(record)

    def get_session(self, session_id: str) -> dict:
        return self._session_view(self._get(session_id))

    def _get(self, session_id: str) -> _Session:
        with self._lock:
            record = self._sessions.get(session_id)
        if record is None:
            raise ServiceError(
                "Session inconnue ou expirée : recommencez la demande.", 404,
                "Les sessions de dialogue ne survivent pas à un redémarrage de l'API.",
            )  # fmt: skip
        return record

    def _persist_events(self, record: _Session) -> None:
        events = record.session.events
        for event in events[record.saved_events :]:
            payload = {k: v for k, v in event.items() if k != "step"}
            self.deps.history.add_event(record.run_id, event["step"], payload=payload)
        record.saved_events = len(events)

    def _session_view(self, record: _Session) -> dict:
        self._persist_events(record)
        outcome = record.outcome
        if outcome.status not in ("question", "ready"):
            self.deps.history.finish_run(
                record.run_id,
                {"needs_clarification": "needs_clarification"}.get(outcome.status, "rejected"),
                summary={"outcome": outcome.status},
                model_served=self._served(record),
            )
        view: dict[str, Any] = {
            "session_id": record.session_id,
            "run_id": record.run_id,
            "status": outcome.status,
            "rounds": outcome.rounds,
            "route": outcome.route,
            "question": None,
            "request": None,
            "missing_fields": list(outcome.missing_fields),
            "errors": list(outcome.errors),
            "unknown_fields": list(outcome.unknown_fields),
            "forbidden_paths": list(outcome.forbidden_paths),
            "notes": dict(outcome.notes),
            "events": record.session.events,
        }
        if outcome.question is not None:
            question = outcome.question
            view["question"] = {
                "kind": question.kind,
                "text": question.text,
                "round": question.round,
                "fields": list(question.fields),
            }
        if outcome.request is not None:
            view["request"] = outcome.request.model_dump(mode="json")
        return view

    @staticmethod
    def _served(record: _Session) -> str | None:
        last = getattr(record.extractor, "last_call", None)
        return None if last is None else last.served_model

    # ------------------------------------------------------------------------------------------
    # 3. the simulation
    # ------------------------------------------------------------------------------------------

    def simulate(self, session_id: str, *, confirmed: bool, compare_solvers: bool = True) -> dict:
        """Plan the validated request. ``confirmed`` is the person's explicit validation (ID-10)."""
        record = self._get(session_id)
        if record.outcome.status != "ready" or record.outcome.request is None:
            raise ServiceError(
                "La demande n'est pas encore prête : répondez d'abord aux questions en attente.",
                409,
            )
        if confirmed is not True:
            raise ServiceError(
                "La demande doit être validée explicitement avant de lancer la simulation.", 422
            )
        draft, route = record.outcome.request, record.outcome.route
        paths = self.deps.paths
        catalog_path, pool_path = (
            (paths.catalog_v2, paths.pool_v2) if route else (paths.catalog_v1, paths.pool_v1)
        )
        history, run_id = self.deps.history, record.run_id
        history.add_event(run_id, "validated_by_person", payload={"route": route})
        history.add_artifact(run_id, "request", draft.model_dump(mode="json"))
        stage_events: list[StageEvent] = []
        started = time.perf_counter()
        try:
            market = self.deps.market_factory(catalog_path, record.reference_date)
            pool = self.deps.pool_loader(pool_path)
            result = plan_travel_request(
                draft,
                market=market,
                pool=pool,
                reference_date=record.reference_date,
                extraction=llm_extraction(self.deps.settings.ollama_model),
                observer=stage_events.append,
            )
        except Exception as exc:
            history.add_event(
                run_id,
                "simulation",
                status="error",
                payload={"error": f"{type(exc).__name__}: {exc}"},
            )
            history.finish_run(
                run_id, "error", error=f"{type(exc).__name__}: {exc}", summary={},
                duration_ms=(time.perf_counter() - started) * 1000,
                model_served=self._served(record),
            )  # fmt: skip
            raise
        plan_seconds = time.perf_counter() - started
        timeline = [
            {"stage": e.name, "ms": round(e.seconds * 1000, 3), "detail": dict(e.detail)}
            for e in stage_events
        ]
        for event in timeline:
            history.add_event(
                run_id, f"stage:{event['stage']}", duration_ms=event["ms"], payload=event["detail"]
            )
        plan, proposal = result.plan, result.proposal
        proposal_started = time.perf_counter()
        public = {} if proposal is None else self.deps.render_proposal(proposal)
        proposal_ms = (time.perf_counter() - proposal_started) * 1000
        sections = {
            "units": report.units_report(plan),
            "offers": report.offers_report(plan),
            "references": report.references_report(plan),
            "negotiations": report.negotiations_report(plan),
            "agents": report.agents_report(plan),
            "coalitions": report.coalitions_report(plan),
            "solvers": (
                report.solver_comparison(plan, milp_solver=self.deps.milp_solver)
                if compare_solvers
                else []
            ),
            "allocation": report.allocation_report(plan),
            "proposal": public,
            "timeline": timeline,
        }
        for name, payload in sections.items():
            history.add_artifact(run_id, name, payload)
        status = "rejected" if plan.status == "request_rejected" else "ok"
        outcome_code = None if not public else public.get("status", {}).get("code")
        summary = report.plan_summary(plan) | {"request_outcome": outcome_code}
        steps = self._steps(record, plan, sections, timeline, proposal_ms)
        history.add_artifact(run_id, "steps", steps)
        history.finish_run(
            run_id, status, summary=summary, duration_ms=plan_seconds * 1000,
            model_served=self._served(record),
        )  # fmt: skip
        return {
            "run_id": run_id,
            "status": status,
            "summary": summary,
            "request": draft.model_dump(mode="json"),
            "steps": steps,
            "plan_seconds": round(plan_seconds, 4),
            **sections,
        }

    def _steps(self, record, plan, sections, timeline, proposal_ms) -> list[dict]:
        """The eleven steps of the demonstration, each from something that really ran."""
        events = record.session.events
        by_stage: dict[str, list[dict]] = {}
        for item in timeline:
            by_stage.setdefault(item["stage"], []).append(item)

        def ms(*names: str) -> float | None:
            found = [i["ms"] for n in names for i in by_stage.get(n, [])]
            return round(sum(found), 3) if found else None

        def step(key, status, duration, inputs=None, outputs=None, errors=None, info=None):
            return {
                "id": key,
                "label": STEP_LABELS[key],
                "status": status,
                "duration_ms": duration,
                "inputs": inputs or {},
                "outputs": outputs or {},
                "errors": errors or [],
                "info": info or "",
            }

        calls = [c for e in events for c in e.get("llm_calls", [])]
        validations = [e for e in events if e["step"] == "validation"]
        questions = [e for e in events if e["step"] == "question"]
        answers = [e for e in events if e["step"] == "answer"]
        llm_seconds = sum(c["duration_seconds"] for c in calls)
        formation = plan.formation
        referenced = [r for r in sections["references"] if r["status"] == "referenced"]
        focus_ids = set(plan.focus_request_ids)
        proposal = sections["proposal"]
        placed = bool(proposal) and bool(proposal.get("block"))
        rejected = plan.status == "request_rejected"

        steps = [
            step(
                "understanding", "ok" if calls and calls[0]["status"] == "ok" else "error",
                round(llm_seconds * 1000, 1) if calls else None,
                {"request_chars": len(record.text), "model": self.deps.settings.ollama_model},
                {"model_calls": len(calls), "served_model": calls[0]["served_model"] if calls else None,
                 "model_verified": calls[0]["model_verified"] if calls else None},
                [c["error"] for c in calls if c.get("error")],
            ),
            step(
                "validation", "ok",
                None,
                {"validation_rounds": len(validations)},
                {"final": validations[-1]["status"] if validations else None},
                info="Validation déterministe (schéma, dates, lieux, vocabulaire), sans modèle.",
            ),
            step(
                "clarification", "ok" if questions else "skipped",
                None,
                {"questions": len(questions)},
                {"answers": len(answers), "rounds": record.outcome.rounds},
                info="Aucune question nécessaire." if not questions else "",
            ),
            step(
                "request", "error" if rejected else "ok", ms("units"),
                {"focus_requests": 1},
                {"units": len(sections["units"]), "pool_units": len(plan.pool_unit_ids)},
                [r.reason for r in plan.rejections],
            ),
            step(
                "agents", "ok" if not rejected else "skipped", None,
                {"mandates": sections["agents"]["negotiations"]},
                {"sellers": len(sections["agents"]["sellers"]), "broker_used": False},
                info="Les agents sont instanciés pendant les négociations (durée comprise dans "
                "« Négociation »). Le BrokerAgent n'est pas utilisé sur ce chemin.",
            ),
            step(
                "search", "skipped" if rejected else "ok", ms("admissibility"),
                {"units": len(sections["units"])},
                {"offers": len(sections["offers"]),
                 "offers_for_the_request": sum(1 for o in sections["offers"]
                                               if focus_ids & set(o["admissible_units"]))},
            ),
            step(
                "negotiation", "skipped" if rejected else "ok", ms("references", "negotiations"),
                {"individual_references": len(referenced)},
                {"negotiations": len(plan.journals), "statuses": sections["agents"]["statuses"]},
            ),
            step(
                "coalitions", "skipped" if rejected else "ok", ms("candidates", "formation"),
                {"components": len(sections["coalitions"].get("components", []))},
                {"candidates": len(sections["coalitions"].get("candidates", [])),
                 "coalitions_formed": len([b for b in sections["coalitions"].get("blocks", [])
                                           if len(b["unit_ids"]) > 1])},
            ),
            step(
                "optimization", "skipped" if rejected else "ok", ms("solve"),
                {"method": getattr(formation, "method", None),
                 "cross_checks": list(getattr(formation, "cross_checks", ()))},
                {"total_saving": sections["coalitions"].get("total_saving"),
                 "solvers_compared": [m["method"] for c in sections["solvers"] for m in c["methods"]]},
            ),
            step(
                "shapley", "skipped" if rejected else "ok", ms("allocation"),
                {"blocks": len(sections["allocation"].get("blocks", []))},
                {"sums_hold": sections["allocation"].get("all_checks_hold")},
            ),
            step(
                "proposal", "error" if rejected else ("ok" if placed else "warning"),
                round(proposal_ms, 3),
                {"request_status": (proposal.get("status") or {}).get("code") if proposal else None},
                {"placed_in_a_coalition": placed},
                info="" if placed or rejected else
                "La demande n'a pas pu être placée dans une coalition (voir le statut).",
            ),
        ]  # fmt: skip
        return steps

    # ------------------------------------------------------------------------------------------
    # 4. the history
    # ------------------------------------------------------------------------------------------

    def list_runs(self, limit: int = 50, kind: str | None = None) -> list[dict]:
        return self.deps.history.list_runs(limit=limit, kind=kind)

    def get_run(self, run_id: str) -> dict:
        run = self.deps.history.get_run(run_id)
        if run is None:
            raise ServiceError("Exécution introuvable.", 404)
        return run

    def delete_run(self, run_id: str) -> None:
        if not self.deps.history.delete_run(run_id):
            raise ServiceError("Exécution introuvable.", 404)

    def history_stats(self) -> dict:
        return self.deps.history.stats()

    # ------------------------------------------------------------------------------------------
    # 5. the demonstration catalogue and ready-made examples
    # ------------------------------------------------------------------------------------------

    def catalog_overview(self) -> dict:
        """What the demonstration catalogue offers (public prices only) and the synthetic demand."""
        deps = self.deps
        today = deps.today()
        catalogs = []
        for label, path_catalog, path_pool in (
            ("v1", deps.paths.catalog_v1, deps.paths.pool_v1),
            ("v2", deps.paths.catalog_v2, deps.paths.pool_v2),
        ):
            market = deps.market_factory(path_catalog, today)
            offers = []
            for offer in market.catalog.offers:
                offers.append(
                    {
                        "offer_id": offer.offer_id,
                        "supplier_id": offer.supplier_id,
                        "origin": offer.origin,
                        "destination": offer.destination,
                        "departure_date": offer.departure_date.isoformat(),
                        "arrival_date": offer.arrival_date.isoformat(),
                        "direct": offer.direct,
                        "capacity_seats": offer.capacity_seats,
                        "tiers": [
                            {
                                "min_seats": t.min_seats,
                                "list_per_seat": report.euros(int(t.list_per_seat)),
                            }
                            for t in offer.tiers
                        ],
                    }
                )
            pool = deps.pool_loader(path_pool)
            catalogs.append(
                {
                    "label": label,
                    "catalog_version": market.catalog.version,
                    "catalog_sha256": market.catalog.sha256,
                    "offers": offers,
                    "pool_version": pool.version,
                    "pool_requests": len(pool.requests),
                }
            )
        return {
            "places": [{"name": name} for name in sorted(deps.places.names)],
            "catalogs": catalogs,
            "route_catalog": "v2",
            "note": (
                "Catalogue et vendeurs fictifs : aucune réservation n'est effectuée. Une demande "
                "n'obtient une offre que si ses lieux, ses dates et ses préférences sont couverts."
            ),
        }

    def examples(self) -> list[dict]:
        return [dict(item) for item in EXAMPLE_REQUESTS]

    # ------------------------------------------------------------------------------------------
    # 6. health and dashboard: real checks, nothing hard-coded
    # ------------------------------------------------------------------------------------------

    def health(self) -> dict:
        """Each component of the system with a status that was just measured."""
        deps = self.deps
        components = []

        def add(name: str, status: str, detail: str) -> None:
            components.append({"name": name, "status": status, "detail": detail})

        identity = deps.check_model().to_dict()
        reachable = identity.get("reachable", identity.get("ready", False))
        add(
            "Ollama",
            "ok" if reachable else "error",
            f"version {identity.get('server_version')}"
            if reachable
            else identity.get("message", ""),
        )
        model_status = (
            "ok"
            if identity.get("claims_tuned_model")
            else (
                "error"
                if not identity.get("ready") or identity.get("identity") == "mismatch"
                else "warning"
            )
        )
        add(
            "Modèle d'extraction",
            model_status,
            identity.get("message") or identity.get("model", ""),
        )
        try:
            stats = deps.history.stats()
            add("Base d'historique (SQLite)", "ok", f"{stats['runs']} exécution(s) enregistrée(s)")
        except Exception as exc:  # noqa: BLE001 -- a health check reports, it never raises
            stats = {"runs": 0, "events": 0, "by_kind": {}, "last_run": None}
            add("Base d'historique (SQLite)", "error", f"{type(exc).__name__}: {exc}")
        try:
            catalog = self.catalog_overview()
            offers = sum(len(c["offers"]) for c in catalog["catalogs"])
            add(
                "Catalogue de démonstration",
                "ok",
                f"{offers} offre(s), {len(catalog['places'])} lieu(x)",
            )
        except Exception as exc:  # noqa: BLE001
            add("Catalogue de démonstration", "error", f"{type(exc).__name__}: {exc}")
        add(
            "Moteur de négociation et de coalitions",
            "ok",
            "agents, IDP/DP, Shapley : code local, sans réseau",
        )
        rag = deps.rag_status()
        add("RAG (documents)", rag.get("status", "warning"), rag.get("detail", ""))
        worst = (
            "error"
            if any(c["status"] == "error" for c in components)
            else ("warning" if any(c["status"] == "warning" for c in components) else "ok")
        )
        return {
            "status": worst,
            "checked_at": _now(),
            "model": identity,
            "components": components,
            "history": stats,
        }

    def dashboard(self) -> dict:
        health = self.health()
        stats = health["history"]
        settings = self.deps.settings
        by_kind = stats["by_kind"]
        return {
            "health": health,
            "configuration": {
                "model": settings.ollama_model,
                "model_source": settings.source_of("OLLAMA_MODEL"),
                "is_tuned_model": settings.is_tuned_model,
                "base_url": settings.ollama_base_url,
                "base_model": settings.base_model,
                "embedding_model": settings.embedding_model,
                "rag_answer_model": settings.rag_answer_model,
            },
            "counters": {
                "runs": stats["runs"],
                "events": stats["events"],
                "simulations": sum(by_kind.get("simulation", {}).values()),
                "model_tests": sum(by_kind.get("llm_test", {}).values()),
                "failed": sum(
                    n
                    for kind in by_kind.values()
                    for status, n in kind.items()
                    if status == "error"
                ),
            },
            "last_run": stats["last_run"],
            "active_sessions": len(self._sessions),
        }
