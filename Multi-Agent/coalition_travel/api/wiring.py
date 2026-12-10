"""Builds the real dependencies of the application from the settings (final mission, P5).

The only place that names the infrastructure for the service: the Ollama adapter, the simulated market,
the demand pool, the place directory, the history database and the model identity check. Tests build
the same ``Dependencies`` with a scripted model or a temporary database.
"""

import json
import time
from dataclasses import replace
from functools import partial

from coalition_travel.application.knowledge import KnowledgeService
from coalition_travel.application.rag_service import RagConfiguration, RagService
from coalition_travel.application.travel_service import DataPaths, Dependencies, TravelService
from coalition_travel.config import ROOT, Settings, load_settings
from coalition_travel.infrastructure.catalog.places import load_place_directory
from coalition_travel.infrastructure.demand.demand_pool import load_demand_pool
from coalition_travel.infrastructure.history.sqlite_store import HistoryStore
from coalition_travel.infrastructure.knowledge.ollama_embeddings import OllamaEmbedder
from coalition_travel.infrastructure.knowledge.sqlite_store import SQLiteVectorStore
from coalition_travel.infrastructure.llm.chat import OllamaChat
from coalition_travel.infrastructure.llm.model_check import check_model
from coalition_travel.infrastructure.llm.ollama import OllamaStructuredRequestExtractor
from coalition_travel.infrastructure.negotiation.market import open_simulated_market
from coalition_travel.infrastructure.optimization.exact_milp import solve_component_milp
from coalition_travel.infrastructure.presentation.explanations_fr import (
    CLARIFICATION_QUESTIONS,
    unknown_place_message,
)
from coalition_travel.infrastructure.presentation.json_renderer import render_proposal_json
from coalition_travel.infrastructure.presentation.vocabulary import forbidden_user_fields


def data_paths() -> DataPaths:
    data = ROOT / "data"
    return DataPaths(
        catalog_v1=data / "catalog" / "catalog_v1.json",
        catalog_v2=data / "catalog" / "catalog_v2.json",
        pool_v1=data / "demand" / "demand_pool_v1.jsonl",
        pool_v2=data / "demand" / "demand_pool_v2.jsonl",
        places=data / "catalog" / "places_v1.json",
    )


def extractor_for(settings: Settings) -> OllamaStructuredRequestExtractor:
    return OllamaStructuredRequestExtractor(
        settings.ollama_model,
        base_url=settings.ollama_base_url,
        timeout_seconds=settings.ollama_timeout_seconds,
        max_input_chars=settings.max_input_chars,
        seed=settings.ollama_seed,
    )


def build_dependencies(settings: Settings | None = None, **overrides) -> Dependencies:
    """The production wiring; any field can be replaced (``extractor_factory=...``, ``history=...``)."""
    settings = settings or load_settings()
    paths = overrides.pop("paths", None) or data_paths()
    dependencies = Dependencies(
        settings=settings,
        history=HistoryStore(settings.database_path),
        extractor_factory=partial(extractor_for, settings),
        market_factory=open_simulated_market,
        pool_loader=load_demand_pool,
        places=load_place_directory(paths.places),
        check_model=partial(check_model, settings.ollama_model, settings.ollama_base_url),
        paths=paths,
        forbidden_fields=forbidden_user_fields,
        clarification_questions=CLARIFICATION_QUESTIONS,
        unknown_place_message=unknown_place_message,
        render_proposal=lambda proposal: json.loads(render_proposal_json(proposal)),
        milp_solver=solve_component_milp,
    )
    return replace(dependencies, **overrides) if overrides else dependencies


def build_service(settings: Settings | None = None, **overrides) -> TravelService:
    return TravelService(build_dependencies(settings, **overrides))


def build_rag(settings: Settings | None = None, **overrides) -> RagService:
    """The document assistant: Ollama embeddings, the SQLite vector store, a plain chat model."""
    settings = settings or load_settings()
    embedder = OllamaEmbedder(settings.embedding_model, base_url=settings.ollama_base_url)
    store = SQLiteVectorStore(str(settings.rag_database_path))
    knowledge = KnowledgeService(embedder, store, chunk_size=800, overlap=100)
    chat = OllamaChat(settings.ollama_base_url, timeout_seconds=settings.ollama_timeout_seconds)

    last: dict = {"at": 0.0, "result": None}

    def probe() -> str | None:
        """Can the embedding model answer? (cached for a minute: a health check must stay cheap)"""
        if time.monotonic() - last["at"] < 60 and last["at"]:
            return last["result"]
        try:
            embedder.embed("test")
            result = None
        except Exception as exc:  # noqa: BLE001 -- the status reports the reason, it never raises
            result = f"{type(exc).__name__}"
        last.update(at=time.monotonic(), result=result)
        return result

    configuration = RagConfiguration(
        settings.embedding_model, settings.rag_answer_model, settings.rag_database_path
    )
    return RagService(
        overrides.get("knowledge", knowledge),
        overrides.get("store", store),
        configuration,
        overrides.get("chat", lambda model, messages: chat.chat(model, messages)),
        overrides.get("embedding_probe", probe),
    )
