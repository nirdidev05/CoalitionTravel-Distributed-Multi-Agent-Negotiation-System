"""Le tour de confirmation des effectifs, appliqué à toutes les sorties des deux modèles (a posteriori).

Pour chaque effectif affirmé par un modèle : sa provenance dans le texte (explicit, derived ou model_only),
s'il est juste, et si la personne recevrait une question de confirmation (`total_to_confirm` de plan_trip).
Utilise le code du moment, non encore relu (`clarification.py`, `head_count.py`, `plan_trip.py`).
À lancer depuis la racine du dépôt : .venv/bin/python finetuning/results/posthoc/safety_net.py
"""

import importlib.util
import io
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import plan_trip
from coalition_travel.application.clarification import ground_draft
from coalition_travel.application.head_count import travellers_provenance
from coalition_travel.application.request_contracts import TravelRequestDraft

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "finetuning/results"
REFERENCE = date(2026, 12, 4)
SHOWN = ("val-0031", "val-0041", "val-0045", "val-0076")

spec = importlib.util.spec_from_file_location("compare_runs", ROOT / "finetuning/compare_runs.py")
compare_runs = importlib.util.module_from_spec(spec)
sys.modules["compare_runs"] = compare_runs  # a @dataclass looks its module up here
spec.loader.exec_module(compare_runs)


def read_lines(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def command():
    cmd = plan_trip._Command(
        io.StringIO(""), io.StringIO(), io.StringIO(), {}, None, None, REFERENCE
    )
    cmd.reference_date, cmd.source, cmd.assume_yes = REFERENCE, "llm", False
    return cmd


def analyse(run, label, examples, show=()):
    table, asked_wrong, uncaught = Counter(), [], []
    for example_id, example in run.examples.items():
        if example["actual"] is None or example["actual"]["travellers"] is None:
            continue
        record = examples[example_id]
        draft = TravelRequestDraft.model_validate(example["actual"])
        state = ground_draft(draft, record["text"], date.fromisoformat(record["reference_date"]))
        provenance = travellers_provenance(state, record["text"])
        question = command().total_to_confirm(state, record["text"], None)
        right = example["actual"]["travellers"] == example["expected"]["travellers"]
        table[(provenance, "juste" if right else "faux")] += 1
        if not right:
            (asked_wrong if question else uncaught).append(example_id)
        if example_id in show:
            print(f"  {example_id}: question posée à la personne → {question!r}")
    print(f"\n{label} : effectifs affirmés par le modèle, par provenance du texte")
    for provenance in ("explicit", "derived", "model_only"):
        print(
            f"   {provenance:11} justes {table[(provenance, 'juste')]:3} | faux {table[(provenance, 'faux')]:2}"
        )
    print(
        f"   erreurs qui déclenchent une question de confirmation : {len(asked_wrong)} {asked_wrong}"
    )
    print(f"   erreurs qui passeraient SANS question               : {len(uncaught)} {uncaught}")
    needless = table[("model_only", "juste")]
    correct = table[("explicit", "juste")] + table[("derived", "juste")] + needless
    print(
        f"   questions de confirmation inutiles (effectif juste mais seulement du modèle) : {needless} sur {correct} effectifs justes"
    )


records = {
    row["id"]: row for row in read_lines(ROOT / "data/finetuning/v0.2.1/eval_validation.jsonl")
}
base = compare_runs.load_run(RESULTS / "baseline_validation_v0.2.1_qwen2.5-7b_seed0.json", "base")
tuned = compare_runs.load_run(RESULTS / "blocks_tuned_validation_v0.2.1_seed0", "tuned")
print("== les 4 effectifs fautifs de l'ajusté")
analyse(tuned, "AJUSTÉ", records, show=SHOWN)
analyse(base, "BASE", records)
