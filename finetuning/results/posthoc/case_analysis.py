"""Analyse a posteriori des résultats de l'ajusté sur la validation 0.2.1 (hors protocole).

1. les effectifs affirmés faux ou inventés, avec la provenance du texte ;
2. leur précision, pour la base et pour l'ajusté ;
3. les deux sorties invalides de l'ajusté, rejouées pour voir la réponse brute (appelle Ollama) ;
4. les exemples que la couche d'ancrage de production fait perdre à l'ajusté ;
5. la latence.

À lancer depuis la racine du dépôt, Ollama démarré : .venv/bin/python finetuning/results/posthoc/case_analysis.py
"""

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import coalition_travel.infrastructure.llm.ollama as ollama_adapter
from coalition_travel.application.head_count import read_total, travellers_provenance
from coalition_travel.application.request_contracts import TravelRequestDraft
from coalition_travel.application.request_understanding import RequestExtractionError
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "finetuning/results"

spec = importlib.util.spec_from_file_location("compare_runs", ROOT / "finetuning/compare_runs.py")
compare_runs = importlib.util.module_from_spec(spec)
sys.modules["compare_runs"] = compare_runs  # a @dataclass looks its module up here
spec.loader.exec_module(compare_runs)


def read_lines(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def sizes(draft) -> list[int]:
    return [profile["traveller_count"] for profile in (draft or {}).get("profiles", [])]


records = {
    row["id"]: row for row in read_lines(ROOT / "data/finetuning/v0.2.1/eval_validation.jsonl")
}
base = compare_runs.load_run(RESULTS / "baseline_validation_v0.2.1_qwen2.5-7b_seed0.json", "base")
tuned = compare_runs.load_run(RESULTS / "blocks_tuned_validation_v0.2.1_seed0", "tuned")

print("=== 1. EFFECTIFS AFFIRMÉS FAUX OU INVENTÉS ===")
for name, run in (("AJUSTÉ", tuned), ("BASE", base)):
    for example_id, example in run.examples.items():
        actual, expected = example["actual"], example["expected"]["travellers"]
        if actual is None or actual["travellers"] is None or actual["travellers"] == expected:
            continue
        record = records[example_id]
        reading = read_total(record["text"])
        provenance = travellers_provenance(
            TravelRequestDraft.model_validate(actual), record["text"]
        )
        print(
            f"\n[{name}] {example_id} ({record['case_type']}) attendu travellers={expected} "
            f"profils={sizes(example['expected'])} | obtenu travellers={actual['travellers']} profils={sizes(actual)}"
        )
        print("   texte :", record["text"][:330].replace("\n", " "))
        print(
            f"   lecteur déterministe : valeur={reading.value} source={reading.source} ambigu={reading.ambiguous}"
            f" | provenance de l'effectif du modèle : {provenance}"
        )

print("\n=== 2. PRÉCISION DES EFFECTIFS AFFIRMÉS (descriptif, hors protocole) ===")
for name, run in (("base", base), ("ajusté", tuned)):
    asserted = [
        e for e in run.examples.values() if e["actual"] and e["actual"]["travellers"] is not None
    ]
    right = sum(e["actual"]["travellers"] == e["expected"]["travellers"] for e in asserted)
    print(
        f"{name}: {len(asserted)} effectifs affirmés, {right} justes ({right / len(asserted):.1%}), {len(asserted) - right} faux ou inventés"
    )

print("\n=== 3. LES DEUX SORTIES INVALIDES DE L'AJUSTÉ (requête rejouée, même charge utile) ===")
real_urlopen = ollama_adapter.urlopen
seen: dict = {}


class Recorded:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


def recording_urlopen(request, timeout=None):
    with real_urlopen(request, timeout=timeout) as response:
        seen["body"] = response.read()
    return Recorded(seen["body"])


ollama_adapter.urlopen = recording_urlopen
extractor = ollama_adapter.OllamaStructuredRequestExtractor(
    model="qwen2.5-7b-coalition-s0", temperature=0.0, seed=0, timeout_seconds=300
)
for example_id in tuned.errors:
    record = records[example_id]
    seen.clear()
    try:
        extractor._extract_sync(record["text"], date.fromisoformat(record["reference_date"]))
    except RequestExtractionError as error:
        content = json.loads(seen["body"])["message"]["content"]
        print(f"\n{example_id} ({record['case_type']}) : {type(error).__name__}")
        print("   texte :", record["text"][:300].replace("\n", " "))
        print(
            "   attendu : travellers",
            record["expected"]["travellers"],
            "profils",
            sizes(record["expected"]),
        )
        print("   réponse brute :", content[:700])
        try:
            TravelRequestDraft.model_validate_json(content)
        except ValidationError as invalid:
            print("   erreur de validation :", str(invalid).replace("\n", " | ")[:420])
    else:
        print(f"\n{example_id}: cette fois la réponse est valide (non reproduit)")

print(
    "\n=== 4. CE QUE LA COUCHE D'ANCRAGE FAIT PERDRE À L'AJUSTÉ (exact en brut, inexact après ancrage) ==="
)
lost = []
for example_id, example in tuned.examples.items():
    if example["actual"] is None:
        continue
    record = records[example_id]
    ground = compare_runs.grounder(record)
    args = (example["expected"], example["actual"], example["actual_status"])
    raw = compare_runs.score_one(*args)
    grounded = compare_runs.score_one(*args, ground)
    if raw.exact and not grounded.exact:
        lost.append(example_id)
        before = TravelRequestDraft.model_validate(example["actual"]).model_dump(mode="json")
        after = ground(TravelRequestDraft.model_validate(example["actual"]))[0].model_dump(
            mode="json"
        )
        changed = {key: (before[key], after[key]) for key in before if before[key] != after[key]}
        print(
            f"\n{example_id} ({record['case_type']}) ancrage a changé : {json.dumps(changed, ensure_ascii=False)[:260]}"
        )
        print("   texte :", record["text"][:260].replace("\n", " "))
print("\nexemples exacts en brut devenus inexacts :", len(lost))

print("\n=== 5. LATENCE ===")
report = json.loads((RESULTS / "comparison_validation_v0.2.1.json").read_text(encoding="utf-8"))
print(
    {k: {m: round(v / 1000, 1) for m, v in d.items()} for k, d in report["latency_ms"].items()},
    "(secondes)",
)
