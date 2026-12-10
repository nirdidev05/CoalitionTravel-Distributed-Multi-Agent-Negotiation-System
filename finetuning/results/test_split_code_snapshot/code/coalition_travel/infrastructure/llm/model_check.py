"""Contrôle du modèle servi par Ollama (mission finale, phase 2).

Une seule question : le modèle que l'application annonce est-il bien celui qu'Ollama sert ?

* ``check_model`` (rapide, quelques appels HTTP) sert l'API et l'interface : Ollama est-il
  joignable, le modèle est-il installé, et, pour le modèle affiné, son digest, son gabarit de
  prompt et le fichier GGUF qu'il utilise sont-ils ceux de ``finetuning/model_freeze.json`` ?
* ``deep_check`` (lent, commande ``--deep``) recalcule les SHA-256 des GGUF (bloc d'Ollama,
  fichier du dépôt, bundle d'entraînement) et des artefacts de l'adaptateur.

Le modèle n'est présenté comme « affiné » que si son identité est vérifiée
(``ModelReport.claims_tuned_model``). Un modèle absent, un digest différent ou un serveur muet
donnent un statut explicite et un remède, jamais un repli vers un autre modèle.

    python -m coalition_travel.infrastructure.llm.model_check [--deep] [--model NOM] [--json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from coalition_travel.config import ROOT, TUNED_MODEL, ConfigError, load_settings, same_model
from coalition_travel.infrastructure.llm.ollama import SYSTEM_PROMPT_SHA256, missing_model_hint

FREEZE_PATH = ROOT / "finetuning" / "model_freeze.json"
DATASET_FREEZE_PATH = ROOT / "finetuning" / "dataset_freeze.json"
OLLAMA_BLOBS = Path.home() / ".ollama" / "models" / "blobs"
QUARANTINE_DIR = ROOT / "artifacts" / "quarantine"
QUICK_TIMEOUT_SECONDS = 5.0

OK, WARNING, ERROR, SKIPPED = "ok", "warning", "error", "skipped"
_FROM_BLOB = re.compile(r"^FROM\s+\S*sha256-([0-9a-f]{64})\s*$", re.MULTILINE)

# GET/POST JSON: (method, url, body, timeout) -> dict ; raises OSError / ValueError.
HttpJson = Callable[[str, str, dict | None, float], dict]


def http_json(method: str, url: str, body: dict | None, timeout: float) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method=method
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


@dataclass(frozen=True)
class Check:
    name: str
    label: str
    status: str  # ok | warning | error | skipped
    detail: str

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "status": self.status,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ModelReport:
    model: str
    base_url: str
    reachable: bool
    installed: bool
    is_tuned_model: bool
    # verified | mismatch | unverifiable | not_applicable
    identity: str
    server_version: str | None = None
    digest: str | None = None
    frozen_digest: str | None = None
    size_bytes: int | None = None
    installed_models: tuple[str, ...] = ()
    checks: tuple[Check, ...] = ()
    message: str = ""
    remedy: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def status(self) -> str:
        statuses = {check.status for check in self.checks}
        if ERROR in statuses:
            return ERROR
        return WARNING if WARNING in statuses else OK

    @property
    def ready(self) -> bool:
        """Ollama answers and knows the model: an extraction can be attempted."""
        return self.reachable and self.installed

    @property
    def claims_tuned_model(self) -> bool:
        """The only condition under which the interface may say « modèle affiné »."""
        return self.is_tuned_model and self.identity == "verified"

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "status": self.status,
            "ready": self.ready,
            "reachable": self.reachable,
            "installed": self.installed,
            "is_tuned_model": self.is_tuned_model,
            "identity": self.identity,
            "claims_tuned_model": self.claims_tuned_model,
            "server_version": self.server_version,
            "digest": self.digest,
            "frozen_digest": self.frozen_digest,
            "size_bytes": self.size_bytes,
            "installed_models": list(self.installed_models),
            "checks": [check.to_dict() for check in self.checks],
            "message": self.message,
            "remedy": self.remedy,
            **self.extra,
        }


def load_freeze(path: Path = FREEZE_PATH) -> dict | None:
    """The frozen description of the tuned model, or None when the file is absent/unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _unreachable(model: str, base_url: str, exc: BaseException) -> ModelReport:
    reason = getattr(exc, "reason", exc)
    return ModelReport(
        model=model,
        base_url=base_url,
        reachable=False,
        installed=False,
        is_tuned_model=same_model(model, TUNED_MODEL),
        identity="unverifiable",
        checks=(
            Check(
                "ollama_reachable",
                "Ollama joignable",
                ERROR,
                f"{base_url} ne répond pas ({type(reason).__name__}).",
            ),
        ),
        message=f"Ollama est injoignable à l'adresse {base_url}.",
        remedy=(
            "Démarrez Ollama (application Ollama ou « ollama serve »), puis vérifiez "
            "OLLAMA_BASE_URL."
        ),
    )


def check_model(
    model: str,
    base_url: str,
    *,
    timeout: float = QUICK_TIMEOUT_SECONDS,
    freeze: dict | None = None,
    http: HttpJson = http_json,
) -> ModelReport:
    """Quick identity check of ``model`` on the server at ``base_url`` (never raises)."""
    base_url = base_url.rstrip("/")
    frozen = load_freeze() if freeze is None else freeze
    is_tuned = same_model(model, TUNED_MODEL)
    try:
        version = http("GET", f"{base_url}/api/version", None, timeout).get("version")
        tags = http("GET", f"{base_url}/api/tags", None, timeout).get("models", [])
    except (OSError, ValueError, AttributeError) as exc:
        return _unreachable(model, base_url, exc)
    checks = [Check("ollama_reachable", "Ollama joignable", OK, f"Ollama {version} à {base_url}.")]
    names = tuple(sorted(str(entry.get("name", "")) for entry in tags if isinstance(entry, dict)))
    entry = next(
        (e for e in tags if isinstance(e, dict) and same_model(str(e.get("name", "")), model)),
        None,
    )
    if entry is None:
        checks.append(
            Check("model_installed", "Modèle installé", ERROR, f"« {model} » est absent d'Ollama.")
        )
        return ModelReport(
            model=model,
            base_url=base_url,
            reachable=True,
            installed=False,
            is_tuned_model=is_tuned,
            identity="unverifiable",
            server_version=version,
            installed_models=names,
            checks=tuple(checks),
            message=f"Le modèle « {model} » n'est pas installé dans Ollama.",
            remedy=missing_model_hint(model),
        )
    digest = entry.get("digest")
    size = entry.get("size")
    checks.append(
        Check(
            "model_installed", "Modèle installé", OK, f"« {model} » (digest {str(digest)[:12]}…)."
        )
    )
    identity, message, remedy = "not_applicable", "", ""
    expected = frozen.get("ollama", {}) if isinstance(frozen, dict) else {}
    if is_tuned:
        identity, message, remedy = _tuned_identity(
            model, base_url, timeout, http, digest, expected, checks
        )
    else:
        checks.append(
            Check(
                "tuned_selected",
                "Modèle affiné sélectionné",
                WARNING,
                f"Le modèle configuré est « {model} », pas « {TUNED_MODEL} ».",
            )
        )
        message = f"Le modèle utilisé est « {model} » : ce n'est pas le modèle affiné du projet."
        remedy = f"Pour utiliser le modèle affiné : OLLAMA_MODEL={TUNED_MODEL}."
    return ModelReport(
        model=model,
        base_url=base_url,
        reachable=True,
        installed=True,
        is_tuned_model=is_tuned,
        identity=identity,
        server_version=version,
        digest=digest,
        frozen_digest=expected.get("digest") if is_tuned else None,
        size_bytes=size if isinstance(size, int) else None,
        installed_models=names,
        checks=tuple(checks),
        message=message,
        remedy=remedy,
    )


def _tuned_identity(model, base_url, timeout, http, digest, expected, checks):
    """Compare the served tuned model with the frozen record; returns (identity, message, remedy)."""
    if not expected.get("digest"):
        checks.append(
            Check(
                "digest_frozen",
                "Empreinte (digest) égale au gel",
                WARNING,
                "finetuning/model_freeze.json est absent ou sans digest : identité non vérifiable.",
            )
        )
        return (
            "unverifiable",
            "L'identité du modèle affiné ne peut pas être vérifiée (fichier de gel absent).",
            "Restaurez finetuning/model_freeze.json.",
        )
    mismatch = digest != expected["digest"]
    checks.append(
        Check(
            "digest_frozen",
            "Empreinte (digest) égale au gel",
            ERROR if mismatch else OK,
            (
                f"Ollama sert {str(digest)[:12]}…, le gel dit {expected['digest'][:12]}…"
                if mismatch
                else f"{str(digest)[:12]}… = digest gelé."
            ),
        )
    )
    try:
        shown = http("POST", f"{base_url}/api/show", {"model": model}, timeout)
    except (OSError, ValueError, AttributeError):
        shown = {}
        checks.append(
            Check("template", "Gabarit de prompt égal au gel", SKIPPED, "/api/show indisponible.")
        )
    else:
        template = hashlib.sha256(str(shown.get("template", "")).encode("utf-8")).hexdigest()
        wanted = expected.get("template_sha256")
        checks.append(
            Check(
                "template",
                "Gabarit de prompt égal au gel",
                OK if template == wanted else ERROR,
                "Gabarit identique au gel."
                if template == wanted
                else "Le gabarit de prompt diffère du gel (le format d'entraînement n'est plus servi).",
            )
        )
        blob = _FROM_BLOB.search(str(shown.get("modelfile", "")))
        wanted_blob = expected.get("blob_sha256")
        if blob is None:
            checks.append(
                Check(
                    "blob", "GGUF utilisé = GGUF gelé", SKIPPED, "FROM absent du Modelfile servi."
                )
            )
        else:
            same = blob.group(1) == wanted_blob
            checks.append(
                Check(
                    "blob",
                    "GGUF utilisé = GGUF gelé",
                    OK if same else ERROR,
                    f"Le Modelfile pointe vers sha256-{blob.group(1)[:12]}…"
                    + (" (gelé)." if same else f", le gel dit {str(wanted_blob)[:12]}…"),
                )
            )
    if any(c.status == ERROR for c in checks):
        return (
            "mismatch",
            f"Le modèle servi sous le nom « {model} » n'est PAS le modèle affiné gelé.",
            (
                f"Recréez-le : ollama create {TUNED_MODEL} -f Modelfile.finetuned "
                "(voir README), puis relancez ce contrôle."
            ),
        )
    return "verified", f"Modèle affiné « {model} » vérifié (digest, gabarit et GGUF gelés).", ""


def loaded_model(model: str, base_url: str, *, timeout: float = QUICK_TIMEOUT_SECONDS, http=None):
    """The entry of ``/api/ps`` (model loaded in memory, with its digest) for ``model``."""
    fetch = http or http_json
    try:
        running = fetch("GET", f"{base_url.rstrip('/')}/api/ps", None, timeout).get("models", [])
    except (OSError, ValueError, AttributeError):
        return None
    for entry in running:
        if isinstance(entry, dict) and same_model(str(entry.get("name", "")), model):
            return entry
    return None


def deep_check(
    *,
    freeze: dict | None = None,
    repo_root: Path = ROOT,
    ollama_blobs: Path = OLLAMA_BLOBS,
    bundle: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[Check]:
    """Recompute the SHA-256 of every local artefact and compare with the freeze (slow)."""
    frozen = load_freeze() if freeze is None else freeze
    if not frozen:
        return [Check("freeze", "Fichier de gel", ERROR, "finetuning/model_freeze.json absent.")]
    say = progress or (lambda _text: None)
    files = frozen["files"]
    gguf_name = "model-Q4_K_M.gguf"
    gguf = files[gguf_name]
    checks: list[Check] = []
    hashed: dict[tuple[int, int], str] = {}  # (device, inode) -> sha256: hard links hashed once

    def digest_of(path: Path) -> str:
        info = path.stat()
        key = (info.st_dev, info.st_ino)
        if key not in hashed:
            say(f"SHA-256 de {path.name} ({info.st_size / 1e9:.1f} Go)…")
            hashed[key] = sha256_of(path)
        return hashed[key]

    def verify(name: str, label: str, path: Path, expected: dict) -> None:
        if not path.is_file():
            checks.append(Check(name, label, SKIPPED, f"{path.name} : absent de cette machine."))
        elif path.stat().st_size != expected["bytes"]:
            checks.append(
                Check(
                    name,
                    label,
                    ERROR,
                    f"{path.name} : {path.stat().st_size} octets, attendu {expected['bytes']}.",
                )
            )
        else:
            ok = digest_of(path) == expected["sha256"]
            checks.append(
                Check(
                    name,
                    label,
                    OK if ok else ERROR,
                    f"{path.name} : SHA-256 {'identique au gel' if ok else 'DIFFÉRENT du gel'}.",
                )
            )

    verify(
        "ollama_blob", "GGUF du magasin d'Ollama", ollama_blobs / f"sha256-{gguf['sha256']}", gguf
    )
    for candidate in sorted(repo_root.glob("model-Q4_K_M*.gguf")):
        verify("repo_gguf", f"GGUF du dépôt ({candidate.name})", candidate, gguf)
    if bundle is None:
        bundle = Path(str(frozen.get("bundle_dir", ""))).expanduser()
    verify("bundle_gguf", "GGUF du bundle d'entraînement", bundle / gguf_name, gguf)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        verify(f"adapter:{name}", f"Adaptateur LoRA ({name})", repo_root / name, files[name])
    verify("modelfile", "Modelfile", bundle / "Modelfile.finetuned", files["Modelfile.finetuned"])
    try:
        frozen_prompt = json.loads(DATASET_FREEZE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        frozen_prompt = {}
    aligned = frozen_prompt.get("system_prompt_sha256") == SYSTEM_PROMPT_SHA256
    checks.append(
        Check(
            "prompt",
            "Prompt d'entraînement = prompt servi",
            OK if aligned else ERROR,
            f"SHA-256 du prompt système : {SYSTEM_PROMPT_SHA256[:12]}… "
            + ("(identique au jeu de données gelé)." if aligned else "(DIFFÉRENT du jeu gelé)."),
        )
    )
    invalid = [p for p in QUARANTINE_DIR.glob("*INVALID*")] if QUARANTINE_DIR.is_dir() else []
    checks.append(
        Check(
            "quarantine",
            "GGUF invalide écarté",
            OK if invalid else SKIPPED,
            f"{len(invalid)} fichier(s) en quarantaine (artifacts/quarantine/), jamais lu(s)."
            if invalid
            else "Aucun fichier en quarantaine.",
        )
    )
    return checks


def _print_report(report: ModelReport, deep: list[Check] | None, out) -> None:
    marks = {OK: "OK     ", WARNING: "ATTENTION", ERROR: "ERREUR ", SKIPPED: "ignoré "}
    print(f"Modèle configuré : {report.model}  ({report.base_url})", file=out)
    for check in (*report.checks, *(deep or ())):
        print(f"  [{marks[check.status]}] {check.label} — {check.detail}", file=out)
    print(f"\n{report.message}" if report.message else "", file=out)
    if report.remedy:
        print(report.remedy, file=out)
    if report.claims_tuned_model:
        print("Identité du modèle affiné : VÉRIFIÉE.", file=out)


def main(argv: list[str] | None = None, *, out=None, http: HttpJson = http_json) -> int:
    parser = argparse.ArgumentParser(
        prog="verify-model", description="Contrôle le modèle servi par Ollama (identité, gel)."
    )
    parser.add_argument(
        "--model", help="modèle à contrôler (défaut : OLLAMA_MODEL ou le modèle affiné)"
    )
    parser.add_argument("--host", help="URL d'Ollama (défaut : OLLAMA_BASE_URL)")
    parser.add_argument("--deep", action="store_true", help="recalcule aussi les SHA-256 des GGUF")
    parser.add_argument("--json", action="store_true", help="sortie JSON")
    args = parser.parse_args(argv)
    out = out or sys.stdout
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Configuration invalide : {exc}", file=sys.stderr)
        return 64
    report = check_model(
        args.model or settings.ollama_model, args.host or settings.ollama_base_url, http=http
    )
    deep = None
    if args.deep:
        deep = deep_check(progress=lambda text: print(text, file=sys.stderr, flush=True))
    if args.json:
        payload = report.to_dict() | {"deep_checks": [c.to_dict() for c in deep or []]}
        print(json.dumps(payload, ensure_ascii=False, indent=2), file=out)
    else:
        _print_report(report, deep, out)
    failed = report.status == ERROR or any(c.status == ERROR for c in deep or [])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
