"""Plain chat completion with a local Ollama model (final mission, P7: answers grounded in documents).

Not the extraction adapter: no JSON schema, no fine-tuned prompt. It serves the RAG answer only, with the
model named in ``RAG_ANSWER_MODEL``. Like the extraction adapter it never answers with another model than
the one asked for (the answering model is checked against the one requested) and an absent model is an
explicit error with its remedy.
"""

import json
from dataclasses import dataclass
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from coalition_travel.config import same_model
from coalition_travel.infrastructure.llm.ollama import (
    LLMProviderError,
    ModelMismatchError,
    ModelNotFoundError,
    missing_model_hint,
)


@dataclass(frozen=True)
class ChatResult:
    content: str
    requested_model: str
    served_model: str | None
    seconds: float


class OllamaChat:
    def __init__(self, base_url: str, timeout_seconds: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def chat(self, model: str, messages: list[dict], *, temperature: float = 0.0) -> ChatResult:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        request = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = perf_counter()
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                detail = json.loads(exc.read(4096).decode("utf-8", "replace")).get("error", "")
            except (ValueError, OSError, AttributeError):
                detail = ""
            if exc.code == 404 and "not found" in str(detail).lower():
                raise ModelNotFoundError(
                    f"Ollama ne connaît pas le modèle {model!r} (HTTP 404). "
                    f"{missing_model_hint(model)}"
                ) from exc
            raise LLMProviderError(f"Ollama request failed for model {model!r}: {detail}") from exc
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            raise LLMProviderError(f"Ollama request failed for model {model!r}") from exc
        served = data.get("model") if isinstance(data, dict) else None
        if isinstance(served, str) and not same_model(served, model):
            raise ModelMismatchError(
                f"Ollama a répondu avec le modèle {served!r} alors que {model!r} était demandé."
            )
        try:
            content = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise LLMProviderError("Ollama response is missing message content") from exc
        return ChatResult(str(content), model, served, perf_counter() - started)
