"""Real calls to Ollama and to the tuned model (phase 2). Opt in: COALITION_REAL_OLLAMA=1.

Nothing here is simulated: each test talks to the Ollama server named by OLLAMA_BASE_URL
(default http://localhost:11434) and to the model named by OLLAMA_MODEL (default: the tuned
model). A green run proves the requested model is the one that answered.
"""

import asyncio
import json
from datetime import date
from pathlib import Path

import pytest
from coalition_travel.config import load_settings
from coalition_travel.infrastructure.llm.model_check import loaded_model
from coalition_travel.infrastructure.llm.ollama import (
    ModelNotFoundError,
    OllamaStructuredRequestExtractor,
)

pytestmark = pytest.mark.real_ollama

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = "Bonjour, nous sommes trois amis qui souhaitons voyager de Lyon à Alger le 20 janvier."
TODAY = date(2026, 12, 9)


@pytest.fixture(scope="module")
def settings():
    import os

    return load_settings(os.environ)


def extractor_for(settings, model=None):
    return OllamaStructuredRequestExtractor(
        model or settings.ollama_model,
        base_url=settings.ollama_base_url,
        timeout_seconds=settings.ollama_timeout_seconds,
    )


def test_the_configured_model_is_the_verified_tuned_model(real_ollama):
    assert real_ollama.is_tuned_model, "OLLAMA_MODEL n'est pas le modèle affiné"
    assert real_ollama.identity == "verified" and real_ollama.claims_tuned_model
    assert [c.status for c in real_ollama.checks if c.name != "tuned_selected"] == ["ok"] * 5


def test_the_requested_model_is_the_model_that_answers(real_ollama, settings):
    extractor = extractor_for(settings)
    draft = asyncio.run(extractor.extract(EXAMPLE, TODAY))
    call = extractor.last_call
    assert call.ok and call.http_status == 200
    assert call.requested_model == settings.ollama_model
    assert call.served_model is not None and call.model_verified
    assert json.loads(call.raw_content)["destination"] == "Alger"
    assert (draft.origin, draft.destination, draft.travellers) == ("Lyon", "Alger", 3)


def test_the_weights_in_memory_are_the_frozen_ones(real_ollama, settings):
    extractor = extractor_for(settings)
    asyncio.run(extractor.extract(EXAMPLE, TODAY))  # makes sure the model is loaded
    entry = loaded_model(settings.ollama_model, settings.ollama_base_url)
    assert entry is not None, "le modèle n'est pas chargé après l'appel"
    assert entry["digest"] == real_ollama.frozen_digest


def test_an_absent_model_is_a_404_the_adapter_classifies_and_never_replaces(real_ollama, settings):
    extractor = extractor_for(settings, "qwen2.5-7b-coalition-absent")
    with pytest.raises(ModelNotFoundError, match="ollama pull"):
        asyncio.run(extractor.extract(EXAMPLE, TODAY))
    call = extractor.last_call
    assert (call.status, call.http_status) == ("model_not_found", 404)
    assert "not found" in call.error and call.served_model is None
    assert len(extractor.call_log) == 1  # one call: no retry with another model


# --- the document assistant, with the real embedding model and the real answer model -----------------


@pytest.fixture
def real_rag(tmp_path, real_ollama):
    import os

    from coalition_travel.api.wiring import build_rag

    settings = load_settings(
        {**os.environ, "COALITION_RAG_DB_PATH": str(tmp_path / "knowledge.sqlite3")}
    )
    return build_rag(settings), settings


def test_the_real_embeddings_find_the_right_business_rule(real_rag):
    rag, _ = real_rag
    assert rag.status()["status"] == "ok", (
        "the embedding model must answer (ollama pull nomic-embed-text)"
    )
    loaded = rag.load_project_corpus(ROOT / "data" / "eval" / "rag" / "corpus_v1.jsonl")
    assert loaded["documents"] >= 5
    hits = rag.search("What traveler count makes a group eligible for group-offer review?", top_k=3)
    assert hits[0]["document_id"] == "business-coalition-eligibility", hits
    assert all(-1.0 <= h["score"] <= 1.0 for h in hits) and hits[0]["score"] > hits[-1]["score"]


def test_the_real_answer_cites_its_sources_and_is_given_by_the_requested_model(real_rag):
    rag, settings = real_rag
    rag.load_project_corpus(ROOT / "data" / "eval" / "rag" / "corpus_v1.jsonl")
    answer = rag.answer(
        "What traveler count makes a group eligible for group-offer review?", top_k=3
    )
    assert answer["model"]["requested"] == settings.rag_answer_model
    assert answer["model"]["served"] == settings.rag_answer_model  # never another model
    assert (
        answer["sources"]
        and answer["sources"][0]["document_id"] == "business-coalition-eligibility"
    )
    assert answer["answer"].strip()
    assert answer["grounded"] is True, answer["answer"]  # it cites at least one numbered passage
