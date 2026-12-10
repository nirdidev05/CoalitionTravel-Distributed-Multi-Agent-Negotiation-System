"""A deterministic embedder and a scripted chat for the RAG tests (nothing here calls Ollama)."""

import hashlib
import math
from dataclasses import dataclass

from coalition_travel.api.wiring import build_rag
from coalition_travel.application.knowledge import EmbeddingIdentity, KnowledgeService
from coalition_travel.config import load_settings
from coalition_travel.infrastructure.knowledge.sqlite_store import SQLiteVectorStore


class BagOfWords:
    """32-dimension hashed bag of words: texts that share words are close (cosine)."""

    identity = EmbeddingIdentity("fake", "bag-of-words-32")

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * 32
        for word in text.lower().replace("?", " ").replace(".", " ").replace(",", " ").split():
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 32] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector] if any(vector) else [1.0] + [0.0] * 31


@dataclass
class Chat:
    reply: str = "Un groupe de quatre voyageurs ou plus peut être examiné [1]."
    served: str | None = None

    def __post_init__(self):
        self.calls = []

    def __call__(self, model, messages):
        from coalition_travel.infrastructure.llm.chat import ChatResult

        self.calls.append((model, messages))
        return ChatResult(self.reply, model, self.served or model, 0.01)


def make_rag(tmp_path, chat=None):
    settings = load_settings(
        {
            "COALITION_RAG_DB_PATH": str(tmp_path / "knowledge.sqlite3"),
            "RAG_ANSWER_MODEL": "reponse:1b",
        }
    )
    store = SQLiteVectorStore(str(settings.rag_database_path))
    knowledge = KnowledgeService(BagOfWords(), store, chunk_size=200, overlap=20)
    chat = chat or Chat()
    return build_rag(
        settings, knowledge=knowledge, store=store, chat=chat, embedding_probe=lambda: None
    ), chat
