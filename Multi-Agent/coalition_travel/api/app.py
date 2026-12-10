"""FastAPI application of CoalitionTravel (final mission, P5).

Every endpoint is a thin translation of HTTP into one call of ``TravelService`` (or of the RAG service):
no business rule lives here. Errors are explicit: a refused request carries its HTTP status and a
remedy, a failure of the model server is a 502 that names the model and what to do, and nothing falls
back to another model.

    uvicorn coalition_travel.api.app:app --host 127.0.0.1 --port 8000

The interactive documentation is served at ``/docs``.
"""

import time
from datetime import date, datetime, timezone

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from coalition_travel.api.wiring import build_rag, build_service
from coalition_travel.application.request_understanding import RequestExtractionError
from coalition_travel.application.travel_service import ServiceError, TravelService
from coalition_travel.config import ConfigError
from coalition_travel.infrastructure.llm import model_check

API_VERSION = "1.0"
MAX_TEXT = 12_000


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT, description="demande en langage naturel")
    reference_date: date | None = Field(
        None, description="date de référence (défaut : aujourd'hui)"
    )


class SessionIn(TextIn):
    assume_yes: bool = Field(False, description="ne jamais poser de question de confirmation")


class AnswerIn(BaseModel):
    text: str = Field(max_length=MAX_TEXT, description="réponse à la question en attente")


class SimulateIn(BaseModel):
    confirm: bool = Field(description="validation explicite de la demande par la personne (ID-10)")
    compare_solvers: bool = True


def create_app(
    service: TravelService | None = None, *, rag=None, build_rag_service=True
) -> FastAPI:
    """The application; tests pass a service built with a scripted model and a temporary history."""
    app = FastAPI(
        title="CoalitionTravel API",
        version=API_VERSION,
        description=(
            "Simulation de coalitions d'achat de voyages : compréhension d'une demande par un LLM "
            "local, validation déterministe, négociation entre agents, formation de coalitions, "
            "optimisation exacte et partage des économies (Shapley). Catalogue et vendeurs fictifs."
        ),
    )
    app.state.started = time.monotonic()
    app.state.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    app.state.service = service
    app.state.rag = rag
    app.state.build_rag = build_rag_service and rag is None

    def travel() -> TravelService:
        if app.state.service is None:
            app.state.service = build_service()
        service_ = app.state.service
        if not getattr(service_.deps, "rag_wired", False):  # the health check reports the RAG too
            service_.deps.rag_status = rag_status
            service_.deps.rag_wired = True
        return service_

    def rag_status() -> dict:
        try:
            service_ = rag_service()
            if service_ is None:
                return {"status": "indisponible", "detail": "RAG non configuré"}
            return service_.status()
        except Exception as exc:  # noqa: BLE001 -- a health check reports, it never raises
            return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}

    @app.exception_handler(ServiceError)
    async def service_error(_: Request, exc: ServiceError):
        return JSONResponse(
            status_code=exc.status, content={"detail": str(exc), "remedy": exc.remedy}
        )

    @app.exception_handler(RequestExtractionError)
    async def provider_error(_: Request, exc: RequestExtractionError):
        # the model server could not answer as asked (absent model, unreachable, wrong model...)
        code = type(exc).__name__
        return JSONResponse(
            status_code=502,
            content={
                "detail": str(exc),
                "code": code,
                "remedy": "Contrôlez le modèle (/models/verify) et Ollama (ollama serve, ollama list).",
            },
        )

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception):
        # a failure of the planning itself (the run is recorded as an error by the service)
        return JSONResponse(
            status_code=500,
            content={
                "detail": f"Erreur interne pendant le traitement : {type(exc).__name__}.",
                "code": type(exc).__name__,
                "remedy": "L'exécution est enregistrée dans l'historique (statut « error »).",
            },
        )

    @app.exception_handler(ConfigError)
    async def config_error(_: Request, exc: ConfigError):
        return JSONResponse(status_code=500, content={"detail": str(exc), "code": "ConfigError"})

    # --- system ---------------------------------------------------------------------------------

    @app.get("/health", tags=["système"], summary="État réel de chaque composant")
    def health():
        report = travel().health()
        report["api"] = {
            "version": API_VERSION,
            "started_at": app.state.started_at,
            "uptime_seconds": round(time.monotonic() - app.state.started, 1),
        }
        return report

    @app.get("/dashboard", tags=["système"], summary="Indicateurs du tableau de bord")
    def dashboard():
        return travel().dashboard()

    @app.get("/models", tags=["modèle"], summary="Modèles configurés et installés")
    def models():
        service_ = travel()
        settings = service_.deps.settings
        identity = service_.deps.check_model().to_dict()
        return {
            "configured": settings.ollama_model,
            "configured_source": settings.source_of("OLLAMA_MODEL"),
            "tuned": "qwen2.5-7b-coalition-s0",
            "base": settings.base_model,
            "embedding": settings.embedding_model,
            "rag_answer": settings.rag_answer_model,
            "installed": identity["installed_models"],
            "reachable": identity["reachable"],
            "claims_tuned_model": identity["claims_tuned_model"],
            "no_silent_fallback": True,
        }

    @app.get("/models/verify", tags=["modèle"], summary="Identité du modèle servi par Ollama")
    def verify(deep: bool = Query(False, description="recalcule les SHA-256 (lent)")):
        report = travel().deps.check_model().to_dict()
        if deep:
            report["deep_checks"] = [c.to_dict() for c in model_check.deep_check()]
        return report

    @app.get(
        "/catalog", tags=["démonstration"], summary="Catalogue de démonstration (prix publics)"
    )
    def catalog():
        return travel().catalog_overview()

    @app.get("/examples", tags=["démonstration"], summary="Demandes d'exemple prêtes à l'emploi")
    def examples():
        return travel().examples()

    # --- model test -----------------------------------------------------------------------------

    @app.post("/llm/test", tags=["modèle"], summary="Un appel au modèle, expliqué (sections A à F)")
    def llm_test(body: TextIn):
        return travel().test_model(body.text, body.reference_date)

    # --- dialogue and simulation ----------------------------------------------------------------

    @app.post(
        "/sessions", tags=["demande"], summary="Comprendre une demande (première question ou prête)"
    )
    def start_session(body: SessionIn):
        return travel().start_session(body.text, body.reference_date, assume_yes=body.assume_yes)

    @app.get("/sessions/{session_id}", tags=["demande"], summary="État d'une session de dialogue")
    def get_session(session_id: str):
        return travel().get_session(session_id)

    @app.post(
        "/sessions/{session_id}/answer",
        tags=["demande"],
        summary="Répondre à la question en attente",
    )
    def answer(session_id: str, body: AnswerIn):
        return travel().answer_session(session_id, body.text)

    @app.post(
        "/sessions/{session_id}/simulate",
        tags=["simulation"],
        summary="Lancer la simulation d'une demande validée par la personne",
    )
    def simulate(session_id: str, body: SimulateIn):
        return travel().simulate(
            session_id, confirmed=body.confirm, compare_solvers=body.compare_solvers
        )

    # --- history --------------------------------------------------------------------------------

    @app.get("/runs", tags=["historique"], summary="Exécutions enregistrées (récentes d'abord)")
    def runs(limit: int = Query(50, ge=1, le=500), kind: str | None = Query(None)):
        return travel().list_runs(limit, kind)

    @app.get(
        "/runs/{run_id}", tags=["historique"], summary="Une exécution, ses étapes et ses résultats"
    )
    def run(run_id: str):
        return travel().get_run(run_id)

    @app.get("/runs/{run_id}/events", tags=["historique"], summary="Traces d'une exécution")
    def run_events(run_id: str):
        return travel().get_run(run_id)["events"]

    @app.get("/runs/{run_id}/artifacts/{name}", tags=["historique"], summary="Un résultat nommé")
    def run_artifact(run_id: str, name: str):
        artifacts = travel().get_run(run_id)["artifacts"]
        if name not in artifacts:
            raise ServiceError("Résultat introuvable pour cette exécution.", 404)
        return artifacts[name]

    @app.delete("/runs/{run_id}", tags=["historique"], summary="Supprimer une exécution")
    def delete_run(run_id: str):
        travel().delete_run(run_id)
        return {"deleted": run_id}

    @app.get("/exports/runs.json", tags=["historique"], summary="Export JSON de tout l'historique")
    def export_json():
        content = travel().deps.history.export_json()
        return Response(
            content,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="coalition_travel_runs.json"'},
        )

    @app.get("/exports/{what}.csv", tags=["historique"], summary="Export CSV (runs ou events)")
    def export_csv(what: str):
        if what not in ("runs", "events"):
            raise ServiceError("Export inconnu : runs ou events.", 404)
        content = travel().deps.history.export_csv(what)
        return Response(
            content,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="coalition_travel_{what}.csv"'},
        )

    # --- documents (RAG) ------------------------------------------------------------------------

    from coalition_travel.api.rag_routes import register_rag_routes

    def rag_service():
        if app.state.rag is None and app.state.build_rag:
            app.state.rag = build_rag(travel().deps.settings)
        return app.state.rag

    register_rag_routes(app, rag_service)
    return app


app = create_app()
