"""HTTP routes of the document assistant (RAG), isolated from the planning routes (final mission, P7)."""

from collections.abc import Callable

from fastapi import FastAPI, Query, UploadFile
from pydantic import BaseModel, Field

from coalition_travel.application.knowledge import KnowledgeRetrievalError
from coalition_travel.application.travel_service import ServiceError

ALLOWED_SUFFIXES = (".txt", ".md")
MAX_UPLOAD_BYTES = 200_000


class DocumentIn(BaseModel):
    document_id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=200_000)
    source: str | None = Field(None, max_length=300)


class QuestionIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(4, ge=1, le=10)
    min_score: float | None = Field(None, ge=-1.0, le=1.0)


def register_rag_routes(app: FastAPI, get_rag: Callable[[], object]) -> None:
    def rag():
        service = get_rag()
        if service is None:
            raise ServiceError(
                "Le RAG n'est pas configuré sur ce serveur.", 503,
                "Démarrez l'API avec la configuration complète (OLLAMA_EMBEDDING_MODEL).",
            )  # fmt: skip
        return service

    def guard(call):
        try:
            return call()
        except KnowledgeRetrievalError as exc:
            raise ServiceError(
                f"Recherche documentaire impossible : {exc}", 502,
                "Vérifiez que le modèle d'embeddings est installé (ollama pull nomic-embed-text).",
            ) from exc  # fmt: skip
        except ValueError as exc:
            raise ServiceError(str(exc), 422) from exc

    @app.get("/rag/status", tags=["documents"], summary="État du RAG")
    def status():
        return rag().status()

    @app.get("/rag/documents", tags=["documents"], summary="Documents indexés")
    def documents():
        return rag().documents()

    @app.get(
        "/rag/documents/{document_id:path}/chunks",
        tags=["documents"],
        summary="Passages d'un document",
    )
    def chunks(document_id: str):
        try:
            return rag().chunks(document_id)
        except KeyError:
            raise ServiceError("Document introuvable.", 404) from None

    @app.post("/rag/documents", tags=["documents"], summary="Ajouter un document (texte)")
    def add_document(body: DocumentIn):
        return guard(lambda: rag().add_document(body.document_id, body.text, source=body.source))

    @app.post("/rag/upload", tags=["documents"], summary="Ajouter un fichier .txt ou .md")
    async def upload(file: UploadFile):
        name = file.filename or "document.txt"
        if not name.lower().endswith(ALLOWED_SUFFIXES):
            raise ServiceError("Seuls les fichiers .txt et .md sont acceptés.", 415)
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise ServiceError("Fichier trop volumineux (limite : 200 Ko).", 413)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise ServiceError("Le fichier doit être encodé en UTF-8.", 415) from None
        return guard(lambda: rag().add_document(name, text, source=f"upload://{name}"))

    @app.post("/rag/corpus", tags=["documents"], summary="Indexer le corpus synthétique du projet")
    def load_corpus():
        from coalition_travel.config import ROOT

        return guard(
            lambda: rag().load_project_corpus(ROOT / "data" / "eval" / "rag" / "corpus_v1.jsonl")
        )

    @app.delete(
        "/rag/documents/{document_id:path}", tags=["documents"], summary="Retirer un document"
    )
    def delete_document(document_id: str):
        if rag().delete_document(document_id) == 0:
            raise ServiceError("Document introuvable.", 404)
        return {"deleted": document_id}

    @app.get(
        "/rag/search",
        tags=["documents"],
        summary="Passages les plus proches (scores de similarité)",
    )
    def search(
        q: str = Query(min_length=1, max_length=2000),
        top_k: int = Query(4, ge=1, le=10),
        min_score: float | None = Query(None, ge=-1.0, le=1.0),
    ):
        return guard(lambda: rag().search(q, top_k, min_score))

    @app.post(
        "/rag/answer",
        tags=["documents"],
        summary="Réponse ancrée dans les documents, avec ses sources",
    )
    def answer(body: QuestionIn):
        return guard(lambda: rag().answer(body.question, body.top_k, body.min_score))
