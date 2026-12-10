"""The Ollama adapter records every call and never answers with another model (phase 2).

Fake HTTP only: nothing here reaches a real Ollama server. The real-model checks are in
``tests/test_real_ollama.py`` (skipped when Ollama or the tuned model is absent).
"""

import asyncio
import io
import json
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest
from coalition_travel.application.request_understanding import StructuredOutputError
from coalition_travel.config import TUNED_MODEL
from coalition_travel.infrastructure.llm import ollama as adapter
from coalition_travel.infrastructure.llm.ollama import (
    MAX_RECORDED_CALLS,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_SHA256,
    LLMProviderError,
    ModelMismatchError,
    ModelNotFoundError,
    OllamaStructuredRequestExtractor,
    missing_model_hint,
)
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
DRAFT = {"destination": "Alger", "travellers": 3, "budget_per_person": "500"}
REFERENCE_DATE = date(2026, 11, 19)
SECRET_TEXT = "Nous sommes trois amis, Mme Zorglub-Secrète, de Lyon vers Alger"


class FakeResponse(io.BytesIO):
    status = 200


def answer(content=None, *, model=TUNED_MODEL, **extra):
    body = {"message": {"role": "assistant", "content": json.dumps(DRAFT)}}
    if content is not None:
        body["message"]["content"] = content
    if model is not None:
        body["model"] = model
    body.update(extra)
    return FakeResponse(json.dumps(body).encode("utf-8"))


def serve(monkeypatch, behaviour):
    """Install a fake urlopen; returns the list of payloads it received."""
    sent = []

    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        result = behaviour(len(sent))
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(adapter, "urlopen", fake_urlopen)
    return sent


def extract(model=TUNED_MODEL, text=SECRET_TEXT):
    extractor = OllamaStructuredRequestExtractor(model, timeout_seconds=5)
    return extractor, asyncio.run(extractor.extract(text, REFERENCE_DATE))


def http_error(code, body):
    return HTTPError("http://x/api/chat", code, "err", {}, io.BytesIO(body.encode("utf-8")))


def test_a_successful_call_is_recorded_with_the_raw_answer_and_the_model_that_answered(
    monkeypatch,
):
    serve(
        monkeypatch,
        lambda _n: answer(
            total_duration=2_000_000_000, eval_count=120, prompt_eval_count=900, done_reason="stop"
        ),
    )
    extractor, draft = extract()
    call = extractor.last_call
    assert draft.destination == "Alger"
    assert call.ok and call.status == "ok"
    assert (call.requested_model, call.served_model) == (TUNED_MODEL, TUNED_MODEL)
    assert call.model_verified is True
    assert call.http_status == 200 and call.endpoint == "/api/chat"
    assert json.loads(call.raw_content) == DRAFT
    assert call.raw_response["model"] == TUNED_MODEL
    assert call.timings["eval_count"] == 120 and call.timings["done_reason"] == "stop"
    assert call.parameters == {"temperature": 0.0, "stream": False}
    assert call.prompt_version == adapter.EXTRACTION_PROMPT_VERSION
    assert call.schema_version == adapter.SCHEMA_TRANSPORT_VERSION
    assert call.duration_seconds >= 0 and call.started_at.endswith("+00:00")


def test_the_system_prompt_constant_is_what_is_sent_and_is_hashed(monkeypatch):
    sent = serve(monkeypatch, lambda _n: answer())
    extractor, _ = extract()
    assert sent[0]["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert extractor.last_call.system_prompt_sha256 == SYSTEM_PROMPT_SHA256


def test_the_system_prompt_is_the_one_the_tuned_model_was_trained_on():
    frozen = json.loads((ROOT / "finetuning" / "dataset_freeze.json").read_text(encoding="utf-8"))
    assert SYSTEM_PROMPT_SHA256 == frozen["system_prompt_sha256"]


def test_the_trace_holds_the_length_of_the_request_never_its_text(monkeypatch):
    serve(monkeypatch, lambda _n: answer())
    extractor, _ = extract()
    call = extractor.last_call
    assert call.request_chars == len(SECRET_TEXT)
    dumped = json.dumps(call.to_dict(), default=str) + repr(call)
    assert "Zorglub" not in dumped


def test_a_missing_model_is_an_explicit_error_with_a_remedy_and_never_a_fallback(monkeypatch):
    sent = serve(
        monkeypatch,
        lambda _n: http_error(404, json.dumps({"error": f"model '{TUNED_MODEL}' not found"})),
    )
    extractor = OllamaStructuredRequestExtractor(TUNED_MODEL, timeout_seconds=5)
    with pytest.raises(ModelNotFoundError) as caught:
        asyncio.run(extractor.extract(SECRET_TEXT, REFERENCE_DATE))
    assert isinstance(caught.value, LLMProviderError)
    assert "ollama create qwen2.5-7b-coalition-s0" in str(caught.value)
    assert "Aucun repli" in str(caught.value)
    assert isinstance(caught.value.__cause__, HTTPError)
    assert len(sent) == 1 and sent[0]["model"] == TUNED_MODEL  # no second call, no other model
    call = extractor.last_call
    assert (call.status, call.http_status, call.served_model) == ("model_not_found", 404, None)
    assert "not found" in call.error and call.model_verified is False


def test_the_remedy_for_another_missing_model_is_to_pull_it():
    assert "ollama pull some-model:1b" in missing_model_hint("some-model:1b")
    assert "ollama create" not in missing_model_hint("some-model:1b")
    assert "ollama create" in missing_model_hint(TUNED_MODEL + ":latest")


def test_another_model_answering_is_refused_not_accepted(monkeypatch):
    serve(monkeypatch, lambda _n: answer(model="qwen2.5:7b"))
    extractor = OllamaStructuredRequestExtractor(TUNED_MODEL, timeout_seconds=5)
    with pytest.raises(ModelMismatchError, match="qwen2.5:7b"):
        asyncio.run(extractor.extract(SECRET_TEXT, REFERENCE_DATE))
    call = extractor.last_call
    assert call.status == "model_mismatch" and call.model_verified is False
    assert call.served_model == "qwen2.5:7b"
    assert json.loads(call.raw_content) == DRAFT  # kept for the diagnosis, never returned


def test_latest_is_the_same_model(monkeypatch):
    serve(monkeypatch, lambda _n: answer(model=TUNED_MODEL + ":latest"))
    extractor, draft = extract()
    assert draft.destination == "Alger" and extractor.last_call.model_verified is True


def test_an_answer_that_does_not_name_its_model_is_unverified_not_verified(monkeypatch):
    serve(monkeypatch, lambda _n: answer(model=None))
    extractor, draft = extract()
    call = extractor.last_call
    assert draft.destination == "Alger" and call.ok
    assert call.served_model is None and call.model_verified is False


def test_an_unreachable_server_is_recorded_and_raises_the_historic_error(monkeypatch):
    serve(monkeypatch, lambda _n: URLError(ConnectionRefusedError(61, "Connection refused")))
    extractor = OllamaStructuredRequestExtractor(TUNED_MODEL, timeout_seconds=5)
    with pytest.raises(LLMProviderError, match="Ollama request failed for model"):
        asyncio.run(extractor.extract(SECRET_TEXT, REFERENCE_DATE))
    call = extractor.last_call
    assert call.status == "unreachable" and call.http_status is None
    assert "ConnectionRefusedError" in call.error


def test_a_timeout_is_distinguished_from_an_unreachable_server(monkeypatch):
    serve(monkeypatch, lambda _n: TimeoutError("timed out"))
    extractor = OllamaStructuredRequestExtractor(TUNED_MODEL, timeout_seconds=5)
    with pytest.raises(LLMProviderError):
        asyncio.run(extractor.extract(SECRET_TEXT, REFERENCE_DATE))
    assert extractor.last_call.status == "timeout"
    serve(monkeypatch, lambda _n: URLError(TimeoutError("timed out")))
    with pytest.raises(LLMProviderError):
        asyncio.run(extractor.extract(SECRET_TEXT, REFERENCE_DATE))
    assert extractor.last_call.status == "timeout"


def test_an_http_error_keeps_the_text_ollama_gave(monkeypatch):
    memory = "model requires more system memory (9.0 GiB) than is available (4.1 GiB)"
    serve(monkeypatch, lambda _n: http_error(500, json.dumps({"error": memory})))
    extractor = OllamaStructuredRequestExtractor(TUNED_MODEL, timeout_seconds=5)
    with pytest.raises(LLMProviderError, match="Ollama request failed for model"):
        asyncio.run(extractor.extract(SECRET_TEXT, REFERENCE_DATE))
    call = extractor.last_call
    assert (call.status, call.http_status) == ("http_error", 500)
    assert memory in call.error
    assert not isinstance(LLMProviderError("x"), ModelNotFoundError)


def test_a_404_that_is_not_about_the_model_is_a_plain_http_error(monkeypatch):
    serve(monkeypatch, lambda _n: http_error(404, "<html>nginx</html>"))
    extractor = OllamaStructuredRequestExtractor(TUNED_MODEL, timeout_seconds=5)
    with pytest.raises(LLMProviderError) as caught:
        asyncio.run(extractor.extract(SECRET_TEXT, REFERENCE_DATE))
    assert not isinstance(caught.value, ModelNotFoundError)
    assert extractor.last_call.status == "http_error"


def test_a_schema_failure_keeps_the_raw_answer_for_the_user(monkeypatch):
    bad = json.dumps({"destination": "Alger", "travellers": "beaucoup"})
    serve(monkeypatch, lambda _n: answer(bad))
    extractor = OllamaStructuredRequestExtractor(TUNED_MODEL, timeout_seconds=5)
    with pytest.raises(StructuredOutputError) as caught:
        asyncio.run(extractor.extract(SECRET_TEXT, REFERENCE_DATE))
    assert isinstance(caught.value.__cause__, ValidationError)
    call = extractor.last_call
    assert call.status == "invalid_schema" and call.raw_content == bad
    assert call.model_verified is True  # the right model answered, wrongly


def test_a_non_json_answer_keeps_the_raw_text(monkeypatch):
    serve(monkeypatch, lambda _n: answer("Voici le JSON : pas du JSON"))
    extractor = OllamaStructuredRequestExtractor(TUNED_MODEL, timeout_seconds=5)
    with pytest.raises(StructuredOutputError):
        asyncio.run(extractor.extract(SECRET_TEXT, REFERENCE_DATE))
    assert extractor.last_call.raw_content == "Voici le JSON : pas du JSON"


def test_every_call_is_recorded_and_the_memory_is_bounded(monkeypatch):
    serve(monkeypatch, lambda _n: answer())
    extractor = OllamaStructuredRequestExtractor(TUNED_MODEL, timeout_seconds=5)
    for _ in range(MAX_RECORDED_CALLS + 5):
        asyncio.run(extractor.extract(SECRET_TEXT, REFERENCE_DATE))
    assert len(extractor.call_log) == MAX_RECORDED_CALLS
    assert extractor.last_call is extractor.call_log[-1]
    assert OllamaStructuredRequestExtractor(TUNED_MODEL).last_call is None
