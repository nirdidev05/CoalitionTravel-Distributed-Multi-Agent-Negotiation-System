"""Central configuration (phase 2): the tuned model is the default, nothing falls back silently."""

import io
import json
import math
from datetime import date
from pathlib import Path
from urllib.error import HTTPError

import plan_trip
import pytest
from coalition_travel.config import (
    BASE_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    ENV_FILE,
    ROOT,
    TUNED_MODEL,
    ConfigError,
    Settings,
    load_settings,
    normalise_model_name,
    read_dotenv,
    same_model,
)
from coalition_travel.infrastructure.llm import ollama as adapter


def test_the_tuned_model_is_the_default_everywhere():
    assert TUNED_MODEL == "qwen2.5-7b-coalition-s0"
    assert BASE_MODEL == "qwen2.5:7b"
    settings = load_settings({})
    assert settings.ollama_model == TUNED_MODEL and settings.is_tuned_model
    assert Settings().ollama_model == TUNED_MODEL
    assert plan_trip.DEFAULT_OLLAMA_MODEL == TUNED_MODEL
    assert settings.ollama_timeout_seconds == DEFAULT_TIMEOUT_SECONDS == 180.0
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.base_model == BASE_MODEL != settings.ollama_model
    assert settings.sources == {}


def test_ollama_model_replaces_the_default_without_a_code_change():
    settings = load_settings({"OLLAMA_MODEL": "autre-modele:3b"})
    assert settings.ollama_model == "autre-modele:3b" and not settings.is_tuned_model
    assert settings.source_of("OLLAMA_MODEL") == "environnement"
    assert settings.source_of("OLLAMA_BASE_URL") == "défaut"
    assert load_settings({"OLLAMA_MODEL": TUNED_MODEL + ":latest"}).is_tuned_model


def test_a_blank_value_is_an_absent_value():
    settings = load_settings({"OLLAMA_MODEL": "   ", "OLLAMA_TIMEOUT_SECONDS": ""})
    assert settings.ollama_model == TUNED_MODEL
    assert settings.ollama_timeout_seconds == DEFAULT_TIMEOUT_SECONDS


def test_the_environment_beats_the_dotenv_file_which_beats_the_default(tmp_path):
    dotenv = tmp_path / "env"
    dotenv.write_text("OLLAMA_MODEL=du-fichier\nOLLAMA_SEED=7\nOLLAMA_BASE_URL=http://h:1\n")
    settings = load_settings({"OLLAMA_MODEL": "de-l-env"}, dotenv_path=dotenv)
    assert settings.ollama_model == "de-l-env"
    assert settings.ollama_seed == 7 and settings.ollama_base_url == "http://h:1"
    assert (
        settings.source_of("OLLAMA_MODEL"),
        settings.source_of("OLLAMA_SEED"),
        settings.source_of("RAG_ANSWER_MODEL"),
    ) == ("environnement", ".env", "défaut")


def test_an_injected_environment_never_reads_the_dotenv_of_the_machine(tmp_path):
    assert load_settings({}).ollama_model == TUNED_MODEL


def test_the_process_environment_uses_the_file_named_by_coalition_env_file(tmp_path, monkeypatch):
    dotenv = tmp_path / "custom.env"
    dotenv.write_text("OLLAMA_MODEL=choisi-dans-le-fichier\n")
    monkeypatch.setenv(ENV_FILE, str(dotenv))
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert load_settings().ollama_model == "choisi-dans-le-fichier"
    monkeypatch.setenv("OLLAMA_MODEL", "prioritaire")
    assert load_settings().ollama_model == "prioritaire"


def test_the_test_suite_is_isolated_from_a_developer_dotenv(monkeypatch):
    # tests/conftest.py points the loader at a file that does not exist.
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert load_settings().ollama_model == TUNED_MODEL


@pytest.mark.parametrize("value", ["abc", "0", "-5", "nan", "inf", "100000"])
def test_an_invalid_timeout_is_a_configuration_error_naming_the_variable(value):
    with pytest.raises(ConfigError, match="OLLAMA_TIMEOUT_SECONDS"):
        load_settings({"OLLAMA_TIMEOUT_SECONDS": value})


@pytest.mark.parametrize(
    "name,value",
    [
        ("OLLAMA_BASE_URL", "localhost:11434"),
        ("OLLAMA_BASE_URL", "ftp://h"),
        ("COALITION_API_URL", "pas une url"),
        ("OLLAMA_SEED", "-1"),
        ("OLLAMA_SEED", "x"),
        ("COALITION_MAX_INPUT_CHARS", "0"),
        ("COALITION_LOG_LEVEL", "BAVARD"),
    ],
)
def test_other_invalid_values_are_explicit_errors(name, value):
    with pytest.raises(ConfigError, match=name):
        load_settings({name: value})


def test_values_are_normalised():
    settings = load_settings(
        {
            "OLLAMA_BASE_URL": "http://127.0.0.1:11434/",
            "OLLAMA_TIMEOUT_SECONDS": "42.5",
            "COALITION_LOG_LEVEL": "debug",
            "COALITION_DB_PATH": "var/test.sqlite3",
        }
    )
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_timeout_seconds == 42.5 and settings.log_level == "DEBUG"
    assert settings.database_path == ROOT / "var" / "test.sqlite3"
    assert math.isfinite(settings.ollama_timeout_seconds)


def test_public_dict_has_no_secret_and_no_absolute_path():
    shown = load_settings({"COALITION_DB_PATH": "/somewhere/else/db.sqlite3"}).public_dict()
    assert shown["COALITION_DB_PATH"] == "db.sqlite3"
    assert shown["is_tuned_model"] is True
    assert not [key for key in shown if any(w in key for w in ("KEY", "TOKEN", "SECRET", "PASS"))]
    json.dumps(shown)


def test_model_names_compare_with_the_implicit_latest_tag():
    assert normalise_model_name(" nom:latest ") == "nom"
    assert same_model("nom", "nom:latest") and same_model("a:7b", "a:7b")
    assert not same_model("qwen2.5", "qwen2.5:7b") and not same_model(TUNED_MODEL, BASE_MODEL)


def test_dotenv_syntax(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "# commentaire\n\nOLLAMA_MODEL = m1\nexport OLLAMA_SEED=3\n"
        "RAG_ANSWER_MODEL='avec espace'\nCOALITION_API_URL=http://h:8 # fin\nVIDE=\n",
        encoding="utf-8",
    )
    assert read_dotenv(path) == {
        "OLLAMA_MODEL": "m1",
        "OLLAMA_SEED": "3",
        "RAG_ANSWER_MODEL": "avec espace",
        "COALITION_API_URL": "http://h:8",
        "VIDE": "",
    }
    assert read_dotenv(tmp_path / "absent") == {}


def test_a_malformed_dotenv_line_is_an_error_with_its_line_number(tmp_path):
    path = tmp_path / ".env"
    path.write_text("OLLAMA_MODEL=m\nceci n'est pas une affectation\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"\.env, ligne 2"):
        read_dotenv(path)


def test_the_repository_documents_every_setting_in_env_example():
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    from coalition_travel.config import KNOWN_NAMES

    for name in (*KNOWN_NAMES, ENV_FILE):
        assert name in example, name
    parsed = read_dotenv(ROOT / ".env.example")
    assert parsed["OLLAMA_MODEL"] == TUNED_MODEL
    settings = load_settings({}, dotenv_path=ROOT / ".env.example")
    assert settings.ollama_model == TUNED_MODEL


# --- the command line uses the configuration, and never falls back ---------------------------


class _Sent:
    def __init__(self):
        self.models = []


def _run_cli(monkeypatch, environ, behaviour):
    sent = _Sent()

    def fake_urlopen(request, timeout):
        payload = json.loads(request.data)
        sent.models.append(payload["model"])
        raise behaviour

    monkeypatch.setattr(adapter, "urlopen", fake_urlopen)
    stdout, stderr = io.StringIO(), io.StringIO()
    code = plan_trip.run(
        ["--prompt", "voyage", "--json"],
        stdin=io.StringIO(""),
        stdout=stdout,
        stderr=stderr,
        environ=environ,
        today=lambda: date(2026, 11, 19),
    )
    return code, stderr.getvalue(), sent


def test_the_command_calls_the_tuned_model_by_default(monkeypatch):
    missing = HTTPError(
        "http://x", 404, "nf", {}, io.BytesIO(b'{"error":"model \\"x\\" not found"}')
    )
    code, err, sent = _run_cli(monkeypatch, {}, missing)
    assert code == plan_trip.EXIT_TECHNICAL
    assert sent.models == [TUNED_MODEL]  # one call, to the tuned model, no second attempt
    assert "ModelNotFoundError" in err and "ollama create qwen2.5-7b-coalition-s0" in err
    assert "qwen2.5:7b" not in sent.models


def test_the_command_calls_the_model_named_by_ollama_model(monkeypatch):
    missing = HTTPError(
        "http://x", 404, "nf", {}, io.BytesIO(b'{"error":"model \\"x\\" not found"}')
    )
    code, err, sent = _run_cli(monkeypatch, {"OLLAMA_MODEL": BASE_MODEL}, missing)
    assert code == plan_trip.EXIT_TECHNICAL and sent.models == [BASE_MODEL]
    assert "ollama pull qwen2.5:7b" in err


def test_a_bad_configuration_value_is_a_usage_error():
    stdout, stderr = io.StringIO(), io.StringIO()
    code = plan_trip.run(
        ["--prompt", "voyage"],
        stdin=io.StringIO(""),
        stdout=stdout,
        stderr=stderr,
        environ={"OLLAMA_BASE_URL": "pas-une-url"},
        today=lambda: date(2026, 11, 19),
    )
    assert (code, stdout.getvalue()) == (plan_trip.EXIT_USAGE, "")
    assert "OLLAMA_BASE_URL" in stderr.getvalue()


def test_there_is_no_other_default_model_in_the_sources():
    # A fallback would be written as a second model name next to the configured one.
    sources = [ROOT / "Multi-Agent" / "plan_trip.py", *(ROOT / "Multi-Agent").rglob("*.py")]
    offenders = []
    for path in sources:
        if path.name == "config.py" or "evaluate_" in path.name:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if '"qwen2.5:7b"' in code or "'qwen2.5:7b'" in code:
                offenders.append(f"{path.relative_to(ROOT)}:{number}")
    assert offenders == [], offenders
    assert isinstance(Path(plan_trip.__file__), Path)
