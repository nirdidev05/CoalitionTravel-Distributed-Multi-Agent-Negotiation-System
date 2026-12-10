"""Quels paramètres d'échantillonnage s'appliquent quand la requête de l'évaluateur n'en donne que deux ?"""

import json
import urllib.request

PROMPTS = {
    "bonjour": "Écris le mot « bonjour » exactement 80 fois, séparés par des virgules, sans rien d'autre.",
    "cycle": "Continue cette suite sans l'expliquer, sur 15 lignes : un, deux, trois, un, deux, trois, un, deux, trois, un, deux, trois,",
}
BASE_OPT = {"temperature": 0.0, "seed": 0}  # ce que l'évaluateur envoie
SETS = {
    "A défaut (évaluateur)": {**BASE_OPT},
    "B Ollama 1.1/40/0.9": {**BASE_OPT, "repeat_penalty": 1.1, "top_k": 40, "top_p": 0.9},
    "C GGUF   1.05/20/0.8": {**BASE_OPT, "repeat_penalty": 1.05, "top_k": 20, "top_p": 0.8},
    "D neutre 1.0": {**BASE_OPT, "repeat_penalty": 1.0},
}


def chat(model, prompt, options):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {**options, "num_predict": 160},
    }
    r = urllib.request.Request(
        "http://localhost:11434/api/chat",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(r, timeout=600))["message"]["content"]


for model in ("qwen2.5:7b", "qwen2.5-7b-coalition-s0"):
    for pname, prompt in PROMPTS.items():
        outs = {sname: chat(model, prompt, opts) for sname, opts in SETS.items()}
        names = list(outs)
        print(f"\n=== {model} | prompt « {pname} » ===")
        for n in names:
            print(
                f"  {n:24} {len(outs[n]):4} car. | égale à A : {outs[n] == outs['A défaut (évaluateur)']!s:5} | {outs[n][:70]!r}…"
            )
        print(
            "  groupes de sorties identiques :",
            sorted({tuple(n[0] for n in names if outs[n] == outs[m]) for m in names}),
        )
