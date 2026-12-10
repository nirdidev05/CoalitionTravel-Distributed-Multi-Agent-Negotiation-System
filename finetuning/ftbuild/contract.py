"""Bridge to the production extraction contract: prompt, schema, key order, validation.

Nothing is copied by hand. The system prompt and the user-message template are captured
from the real Ollama adapter, and the key order comes from the transport schema, so the
training format cannot drift from the inference format (a drift would train the model on
a distribution it never meets in production).
"""

import hashlib
import json
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[2]
_SOURCE = str(ROOT / "Multi-Agent")
if _SOURCE not in sys.path:
    sys.path.insert(0, _SOURCE)

from coalition_travel.application.request_contracts import (
    TravelRequestDraft,
    is_route_request,
)
from coalition_travel.application.request_understanding import (
    validate_request_draft,
    with_indicative_cap,
)
from coalition_travel.infrastructure.llm import ollama as _ollama

PROMPT_VERSION = _ollama.EXTRACTION_PROMPT_VERSION
SCHEMA_TRANSPORT_VERSION = _ollama.SCHEMA_TRANSPORT_VERSION
_SCHEMA = _ollama.transport_schema()
REQUEST_KEYS = tuple(_SCHEMA["properties"])
PROFILE_KEYS = tuple(_SCHEMA["$defs"]["TravelerProfileDraft"]["properties"])
MAX_INPUT_CHARS = 12_000


def capture_messages(text: str, reference_date: date) -> list[dict]:
    """The exact chat messages the production adapter sends to Ollama for this request."""
    captured: dict = {}

    def fake_urlopen(request, timeout=None):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        raise URLError("captured, nothing is sent")

    original = _ollama.urlopen
    _ollama.urlopen = fake_urlopen
    try:
        extractor = _ollama.OllamaStructuredRequestExtractor("capture-only")
        try:
            extractor._extract_sync(text, reference_date)
        except _ollama.LLMProviderError:
            pass
    finally:
        _ollama.urlopen = original
    return captured["payload"]["messages"]


_PROBE = capture_messages("PROBE", date(2000, 1, 1))
SYSTEM_PROMPT = _PROBE[0]["content"]
SYSTEM_PROMPT_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def _json_number(value: Decimal):
    """Whole amounts as integers, others as floats that round-trip to the same Decimal."""
    if value == value.to_integral_value():
        return int(value)
    number = float(value)
    if Decimal(repr(number)) != value:
        raise ValueError(f"amount {value} is not exactly representable as a JSON number")
    return number


def serialise(label: dict) -> str:
    """Compact JSON of a label whose keys follow the transport order."""
    if tuple(label) != REQUEST_KEYS:
        raise ValueError("label keys differ from the transport schema")
    for profile in label["profiles"]:
        if tuple(profile) != PROFILE_KEYS:
            raise ValueError("profile keys differ from the transport schema")

    def convert(value):
        if isinstance(value, Decimal):
            return _json_number(value)
        if isinstance(value, date):
            return value.isoformat()
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    return json.dumps(convert(label), ensure_ascii=False, separators=(",", ":"))


def parse(assistant_json: str) -> TravelRequestDraft:
    """The real production validation of a model output."""
    return TravelRequestDraft.model_validate_json(assistant_json)


def status_of(draft: TravelRequestDraft, reference_date: date):
    """Deterministic validation status and the fields a clarification would ask."""
    # The application derives the cap of an indicative budget before validating (P-B5).
    result = validate_request_draft(with_indicative_cap(draft), reference_date)
    return result.status, tuple(result.missing_fields), tuple(result.errors)


__all__ = [
    "MAX_INPUT_CHARS",
    "PROFILE_KEYS",
    "PROMPT_VERSION",
    "REQUEST_KEYS",
    "SCHEMA_TRANSPORT_VERSION",
    "SYSTEM_PROMPT",
    "SYSTEM_PROMPT_SHA256",
    "TravelRequestDraft",
    "capture_messages",
    "is_route_request",
    "parse",
    "serialise",
    "status_of",
]
