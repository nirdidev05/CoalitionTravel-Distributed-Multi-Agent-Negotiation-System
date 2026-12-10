"""Compare ce que l'adaptateur de production envoie à Ollama avec les messages d'entraînement.

Aucun appel au modèle : la requête est interceptée. À lancer depuis la racine du dépôt :
    .venv/bin/python finetuning/results/posthoc/serve_skew_check.py
"""

import contextlib
import hashlib
import json
import re
from datetime import date
from pathlib import Path

import coalition_travel.infrastructure.llm.ollama as ollama_adapter
from coalition_travel.application.request_understanding import RequestExtractionError

ROOT = Path(__file__).resolve().parents[3]
REQUEST = re.compile(r"<request>\n(.*?)\n</request>", re.DOTALL)
captured: dict = {}


def read_lines(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps({"message": {"content": "{}"}}).encode()


def fake_urlopen(request, timeout=None):
    captured["payload"] = json.loads(request.data.decode("utf-8"))
    return FakeResponse()


ollama_adapter.urlopen = fake_urlopen
extractor = ollama_adapter.OllamaStructuredRequestExtractor(model="x", temperature=0.0, seed=0)
validation = [
    row["messages"] for row in read_lines(ROOT / "data/finetuning/v0.2.1/validation.jsonl")
]
examples = read_lines(ROOT / "data/finetuning/v0.2.1/eval_validation.jsonl")
assert len(validation) == len(examples) == 150

by_text = {REQUEST.search(messages[1]["content"])[1]: messages for messages in validation}
system_diff = user_diff = missing = 0
system_hashes = set()
for row in examples:
    # la réponse factice n'est pas un brouillon valide : seul le message envoyé nous intéresse
    with contextlib.suppress(RequestExtractionError):
        extractor._extract_sync(row["text"], date.fromisoformat(row["reference_date"]))
    sent = captured["payload"]["messages"]
    trained = by_text.get(row["text"])
    if trained is None:
        missing += 1
        continue
    system_hashes.add(hashlib.sha256(sent[0]["content"].encode()).hexdigest())
    system_diff += sent[0]["content"] != trained[0]["content"]
    user_diff += sent[1]["content"] != trained[1]["content"]

frozen = json.loads((ROOT / "finetuning/dataset_freeze.json").read_text())["system_prompt_sha256"]
print(f"exemples comparés : {len(examples)} (texte introuvable dans validation.jsonl : {missing})")
print(f"message système différent de celui de l'entraînement : {system_diff}")
print(f"message utilisateur différent de celui de l'entraînement : {user_diff}")
print("SHA-256 du message système envoyé :", system_hashes)
print("SHA-256 figé dans dataset_freeze.json :", frozen)

# Ordre des clés : schéma de transport contre étiquettes d'entraînement
schema = ollama_adapter.transport_schema()
properties = list(schema["properties"])
label_order = list(json.loads(validation[0][2]["content"]))
print("\nschéma de transport, ordre des clés :", properties)
print("étiquette d'entraînement, ordre       :", label_order)
print(
    "même ordre :",
    properties == label_order,
    "| toutes requises :",
    set(schema.get("required", [])) == set(properties),
)
payload = captured["payload"]
print(
    "\noptions envoyées :",
    payload["options"],
    "| stream:",
    payload["stream"],
    "| clés du payload:",
    list(payload),
)
