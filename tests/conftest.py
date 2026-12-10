"""Test-suite wide isolation and the opt-in for tests that need a real Ollama.

The application reads an optional ``.env`` at the repository root (coalition_travel.config).
A developer's own ``.env`` must never change what the tests measure, so the whole suite
(and the subprocesses it starts, which inherit the environment) points the loader at a
file that does not exist.

Tests marked ``real_ollama`` call the real Ollama server and the real tuned model. They are
skipped (reported as « non exécuté ») unless ``COALITION_REAL_OLLAMA=1``; once requested, an
absent server or model is a failure, never a silent skip, so a green run is a real run.
"""

import importlib.util
import os

import pytest

os.environ["COALITION_ENV_FILE"] = os.devnull + ".absent"

# The API and the interface need the optional ``app`` extra (pip install -e '.[dev,app]'): without
# it their test files are not collected, and the rest of the suite runs unchanged.
collect_ignore = []
if any(importlib.util.find_spec(name) is None for name in ("fastapi", "httpx")):
    collect_ignore += [
        "test_api.py",
        "test_ui.py",
        "test_e2e_scenarios.py",
        "test_e2e_real_ollama.py",
    ]
    collect_ignore += ["e2e_support.py"]
if importlib.util.find_spec("streamlit") is None:
    collect_ignore += ["test_ui.py"]

REAL_OLLAMA_FLAG = "COALITION_REAL_OLLAMA"


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_ollama: calls the real Ollama server and the tuned model "
        f"(opt in with {REAL_OLLAMA_FLAG}=1; never simulated)",
    )


def pytest_collection_modifyitems(config, items):
    if os.environ.get(REAL_OLLAMA_FLAG) == "1":
        return
    skip = pytest.mark.skip(
        reason=f"non exécuté : Ollama réel requis, lancer avec {REAL_OLLAMA_FLAG}=1"
    )
    for item in items:
        if "real_ollama" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def real_ollama():
    """The verified report of the configured model; fails (never skips) when it is unusable."""
    from coalition_travel.config import load_settings
    from coalition_travel.infrastructure.llm.model_check import check_model

    settings = load_settings(os.environ)
    report = check_model(settings.ollama_model, settings.ollama_base_url)
    if not report.ready:
        pytest.fail(f"{REAL_OLLAMA_FLAG}=1 mais le modèle n'est pas utilisable : {report.message}")
    return report
