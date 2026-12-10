"""Shared set-up of the end-to-end scenarios: the API, a service and a scripted Ollama.

The scenarios of ``test_e2e_scenarios.py`` run with a **simulated model** (a fake HTTP answer standing
in for Ollama); ``test_e2e_real_ollama.py`` replays the same scenarios with the real tuned model.
"""

import io
import json
from datetime import date
from types import SimpleNamespace

from coalition_travel.api.app import create_app
from coalition_travel.api.wiring import build_service
from coalition_travel.config import TUNED_MODEL, load_settings
from coalition_travel.infrastructure.llm import ollama as adapter
from coalition_travel.infrastructure.llm.ollama import OllamaStructuredRequestExtractor
from fastapi.testclient import TestClient

REF = date(2026, 12, 4)
VERIFIED = {
    "model": TUNED_MODEL, "status": "ok", "ready": True, "reachable": True, "installed": True,
    "identity": "verified", "claims_tuned_model": True, "remedy": "", "message": "vérifié",
    "installed_models": [TUNED_MODEL + ":latest"], "server_version": "0.40.16",
}  # fmt: skip
LYON_ALGER = {
    "origin": "Lyon", "destination": "Alger", "travellers": 3, "budget_per_person": "320",
    "currency": "EUR", "trip_type": "round_trip", "departure_after": "2027-02-15",
    "departure_before": "2027-02-15", "return_after": "2027-02-25", "return_before": "2027-02-25",
    "direct_flight": "any", "profiles": [],
}  # fmt: skip
TEXT = (
    "Nous sommes 3 amis, de Lyon à Alger, départ le 15 février 2027, retour le 25 février 2027, "
    "budget 320 € par personne, aller-retour."
)


class Response(io.BytesIO):
    status = 200


class FakeOllama:
    """Plays Ollama: returns the next scripted draft (a dict), or raises the scripted error."""

    def __init__(self, monkeypatch, *outputs, model=TUNED_MODEL):
        self.outputs, self.model, self.requests = list(outputs), model, []
        monkeypatch.setattr(adapter, "urlopen", self._urlopen)

    def _urlopen(self, request, timeout):
        self.requests.append(json.loads(request.data))
        output = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        if isinstance(output, BaseException):
            raise output
        body = {
            "model": self.model,
            "message": {"role": "assistant", "content": json.dumps(output)},
        }
        return Response(json.dumps(body).encode())


def make_client(tmp_path, *, check=None, **overrides) -> TestClient:
    settings = load_settings({"COALITION_DB_PATH": str(tmp_path / "history.sqlite3")})
    report = dict(VERIFIED) if check is None else check
    service = build_service(
        settings,
        check_model=lambda: SimpleNamespace(to_dict=lambda: dict(report)),
        extractor_factory=lambda: OllamaStructuredRequestExtractor(
            settings.ollama_model, timeout_seconds=5
        ),
        today=lambda: REF,
        **overrides,
    )
    return TestClient(create_app(service, build_rag_service=False), raise_server_exceptions=False)
