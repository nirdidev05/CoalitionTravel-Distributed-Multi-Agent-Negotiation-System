"""Configuration unique de CoalitionTravel (mission finale, phase 2).

Un seul endroit décide du modèle d'extraction, de l'adresse d'Ollama, des délais, des
chemins et des modèles annexes. La ligne de commande, l'API et l'interface appellent
``load_settings`` : aucune valeur réglable n'est lue ailleurs.

Le modèle par défaut est le **modèle affiné** ``qwen2.5-7b-coalition-s0``. La variable
``OLLAMA_MODEL`` le remplace sans toucher au code. Il n'y a jamais de repli silencieux
vers le modèle de base : ``COALITION_BASE_MODEL`` ne sert qu'à une comparaison demandée
explicitement (évaluation, page « Tester le modèle LLM »), jamais à répondre à la place du
modèle configuré.

Sources, de la plus forte à la plus faible : variable d'environnement, fichier ``.env``
(facultatif, à la racine du dépôt), valeur par défaut. Une valeur vide équivaut à une valeur
absente. Aucun secret n'est requis ni lu : la configuration peut être affichée telle quelle.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]

# Le modèle affiné par défaut et le modèle de base servant à la comparaison.
TUNED_MODEL = "qwen2.5-7b-coalition-s0"
BASE_MODEL = "qwen2.5:7b"

DEFAULT_OLLAMA_URL = "http://localhost:11434"
# Un modèle 7B avec le schéma complet demande environ 30 s par appel sur le portable de
# référence : le défaut de l'adaptateur (60 s) était trop court (mission finale).
DEFAULT_TIMEOUT_SECONDS = 180.0
MAX_TIMEOUT_SECONDS = 3600.0
DEFAULT_MAX_INPUT_CHARS = 12_000
DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_DATABASE_PATH = ROOT / "var" / "coalition_travel.sqlite3"
DEFAULT_RAG_DATABASE_PATH = ROOT / "var" / "knowledge.sqlite3"
# Embedding model installed with the project documentation (``ollama pull nomic-embed-text``).
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_LOG_LEVEL = "INFO"

# Variables reconnues (les quatre premières existaient avant la phase 2 et gardent leur nom).
ENV_MODEL = "OLLAMA_MODEL"
ENV_BASE_URL = "OLLAMA_BASE_URL"
ENV_TIMEOUT = "OLLAMA_TIMEOUT_SECONDS"
ENV_EMBEDDING_MODEL = "OLLAMA_EMBEDDING_MODEL"
ENV_SEED = "OLLAMA_SEED"
ENV_BASE_MODEL = "COALITION_BASE_MODEL"
ENV_RAG_ANSWER_MODEL = "RAG_ANSWER_MODEL"
ENV_MAX_INPUT_CHARS = "COALITION_MAX_INPUT_CHARS"
ENV_DATABASE = "COALITION_DB_PATH"
ENV_RAG_DATABASE = "COALITION_RAG_DB_PATH"
ENV_API_URL = "COALITION_API_URL"
ENV_LOG_LEVEL = "COALITION_LOG_LEVEL"
# Chemin du fichier de valeurs lu à la place de <racine>/.env (amorçage : jamais dans un .env).
ENV_FILE = "COALITION_ENV_FILE"

KNOWN_NAMES = (
    ENV_MODEL,
    ENV_BASE_URL,
    ENV_TIMEOUT,
    ENV_EMBEDDING_MODEL,
    ENV_SEED,
    ENV_BASE_MODEL,
    ENV_RAG_ANSWER_MODEL,
    ENV_MAX_INPUT_CHARS,
    ENV_DATABASE,
    ENV_RAG_DATABASE,
    ENV_API_URL,
    ENV_LOG_LEVEL,
)

_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ConfigError(ValueError):
    """Une valeur de configuration est inutilisable (message en français, sans secret)."""


def normalise_model_name(name: str) -> str:
    """Nom comparable d'un modèle Ollama : ``nom`` et ``nom:latest`` désignent le même modèle."""
    cleaned = name.strip()
    return cleaned.removesuffix(":latest")


def same_model(first: str, second: str) -> bool:
    """Vrai si les deux noms désignent le même modèle Ollama (``:latest`` implicite)."""
    return normalise_model_name(first) == normalise_model_name(second)


@dataclass(frozen=True)
class Settings:
    ollama_model: str = TUNED_MODEL
    ollama_base_url: str = DEFAULT_OLLAMA_URL
    ollama_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    ollama_seed: int | None = None
    base_model: str = BASE_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    rag_answer_model: str = BASE_MODEL
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS
    database_path: Path = DEFAULT_DATABASE_PATH
    rag_database_path: Path = DEFAULT_RAG_DATABASE_PATH
    api_url: str = DEFAULT_API_URL
    log_level: str = DEFAULT_LOG_LEVEL
    # D'où vient chaque valeur : « défaut », « environnement » ou « .env » (affiché par l'interface).
    sources: Mapping[str, str] = field(default_factory=dict, compare=False)

    @property
    def is_tuned_model(self) -> bool:
        """Le modèle configuré est-il le modèle affiné du projet ?"""
        return same_model(self.ollama_model, TUNED_MODEL)

    def source_of(self, name: str) -> str:
        return self.sources.get(name, "défaut")

    @staticmethod
    def _relative(path: Path) -> str:
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return path.name

    def public_dict(self) -> dict:
        """Valeurs affichables (aucun secret n'existe) ; le chemin est relatif au dépôt."""
        database = self._relative(self.database_path)
        return {
            ENV_MODEL: self.ollama_model,
            ENV_BASE_URL: self.ollama_base_url,
            ENV_TIMEOUT: self.ollama_timeout_seconds,
            ENV_SEED: self.ollama_seed,
            ENV_BASE_MODEL: self.base_model,
            ENV_EMBEDDING_MODEL: self.embedding_model,
            ENV_RAG_ANSWER_MODEL: self.rag_answer_model,
            ENV_MAX_INPUT_CHARS: self.max_input_chars,
            ENV_DATABASE: database,
            ENV_RAG_DATABASE: self._relative(self.rag_database_path),
            ENV_API_URL: self.api_url,
            ENV_LOG_LEVEL: self.log_level,
            "is_tuned_model": self.is_tuned_model,
        }


def read_dotenv(path: Path) -> dict[str, str]:
    """Lit un fichier ``NOM=valeur`` (commentaires ``#``, guillemets facultatifs).

    Un fichier absent donne un dictionnaire vide ; une ligne mal formée est une erreur
    explicite plutôt qu'une valeur ignorée en silence. Pas d'expansion de variables.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Le fichier {path.name} est illisible.") from exc
    values: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, separator, value = line.partition("=")
        name = name.strip()
        if not separator or not _NAME.fullmatch(name):
            raise ConfigError(f"{path.name}, ligne {number} : attendu NOM=valeur.")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].rstrip()
        values[name] = value
    return values


def _float(name: str, raw: str) -> float:
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name} doit être un nombre de secondes.") from None


def _integer(name: str, raw: str, *, minimum: int) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} doit être un entier.") from None
    if value < minimum:
        raise ConfigError(f"{name} doit être supérieur ou égal à {minimum}.")
    return value


def _url(name: str, raw: str) -> str:
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError(f"{name} doit être une URL HTTP(S) absolue.")
    return raw.rstrip("/")


def load_settings(
    environ: Mapping[str, str] | None = None, *, dotenv_path: Path | None = None
) -> Settings:
    """La configuration effective.

    ``environ`` absent : l'environnement du processus, puis ``.env`` à la racine du dépôt (ou le
    fichier nommé par ``COALITION_ENV_FILE``).
    ``environ`` fourni (tests, ligne de commande injectée) : ce seul dictionnaire, sauf si
    ``dotenv_path`` est donné, de sorte qu'un test ne lit jamais le ``.env`` de la machine.
    """
    if environ is None:
        environ = os.environ
        if dotenv_path is None:
            chosen = str(environ.get(ENV_FILE, "")).strip()
            dotenv_path = Path(chosen).expanduser() if chosen else ROOT / ".env"
    file_values = read_dotenv(dotenv_path) if dotenv_path is not None else {}

    values: dict[str, str] = {}
    sources: dict[str, str] = {}
    for name in KNOWN_NAMES:
        from_env = str(environ.get(name, "")).strip()
        from_file = file_values.get(name, "").strip()
        if from_env:
            values[name], sources[name] = from_env, "environnement"
        elif from_file:
            values[name], sources[name] = from_file, ".env"

    def text(name: str, default: str) -> str:
        return values.get(name, default)

    timeout = DEFAULT_TIMEOUT_SECONDS
    if ENV_TIMEOUT in values:
        timeout = _float(ENV_TIMEOUT, values[ENV_TIMEOUT])
        if not 0 < timeout <= MAX_TIMEOUT_SECONDS:
            raise ConfigError(f"{ENV_TIMEOUT} doit être compris entre 0 et 3600.")
    log_level = text(ENV_LOG_LEVEL, DEFAULT_LOG_LEVEL).upper()
    if log_level not in _LOG_LEVELS:
        raise ConfigError(f"{ENV_LOG_LEVEL} doit être l'un de : {', '.join(_LOG_LEVELS)}.")

    def data_path(name: str, default: Path) -> Path:
        chosen = values.get(name)
        if not chosen:
            return default
        path = Path(chosen).expanduser()
        return path if path.is_absolute() else ROOT / path

    database_path = data_path(ENV_DATABASE, DEFAULT_DATABASE_PATH)
    return Settings(
        ollama_model=text(ENV_MODEL, TUNED_MODEL),
        ollama_base_url=_url(ENV_BASE_URL, text(ENV_BASE_URL, DEFAULT_OLLAMA_URL)),
        ollama_timeout_seconds=timeout,
        ollama_seed=_integer(ENV_SEED, values[ENV_SEED], minimum=0) if ENV_SEED in values else None,
        base_model=text(ENV_BASE_MODEL, BASE_MODEL),
        embedding_model=text(ENV_EMBEDDING_MODEL, DEFAULT_EMBEDDING_MODEL),
        rag_answer_model=text(ENV_RAG_ANSWER_MODEL, BASE_MODEL),
        max_input_chars=(
            _integer(ENV_MAX_INPUT_CHARS, values[ENV_MAX_INPUT_CHARS], minimum=1)
            if ENV_MAX_INPUT_CHARS in values
            else DEFAULT_MAX_INPUT_CHARS
        ),
        database_path=database_path,
        rag_database_path=data_path(ENV_RAG_DATABASE, DEFAULT_RAG_DATABASE_PATH),
        api_url=_url(ENV_API_URL, text(ENV_API_URL, DEFAULT_API_URL)),
        log_level=log_level,
        sources=sources,
    )
