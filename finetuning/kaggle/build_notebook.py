"""Generate ``qlora_kaggle.ipynb`` from the scripts, so the notebook can never drift from them.

    python finetuning/kaggle/build_notebook.py          # writes finetuning/kaggle/qlora_kaggle.ipynb
    python finetuning/kaggle/build_notebook.py --check  # fails if the notebook is out of date

The notebook embeds ``train_qlora.py`` and ``export_gguf.py`` with ``%%writefile`` cells (one file
to import on Kaggle, no second upload to keep in sync) and drives them with a small ``sh`` helper
that streams the output into the cell. The cell sources below are already ``ruff format``-stable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "qlora_kaggle.ipynb"
FREEZE = HERE.parent / "dataset_freeze.json"

INTRO = """\
# CoalitionTravel — post-entraînement QLoRA de Qwen2.5-7B-Instruct

Ce notebook entraîne un **adaptateur LoRA** (≈ 40 M de paramètres, ≈ 160 Mo) par-dessus
`Qwen/Qwen2.5-7B-Instruct` chargé en 4 bits, sur `train.jsonl` (1 250 exemples), le valide sur
`validation.jsonl` (150), puis le **fusionne** et le convertit en un fichier GGUF Q4_K_M (≈ 4,7 Go)
importable dans Ollama. Le jeu de test n'est **pas** sur Kaggle : il se lit une seule fois, sur le
Mac, avec le modèle déployé.

**Avant de lancer — panneau *Session options* (à droite)**
1. *Accelerator* : **GPU T4** (avec T4 ×2, un seul GPU est utilisé). Il faut un compte vérifié par téléphone.
2. *Internet* : **On** (modèle ≈ 15 Go, llama.cpp pour la conversion).
3. *Add Input* : ton dataset `real-dataset`. Chemin attendu (réglable par `DATA_DIR`) :
   `/kaggle/input/datasets/benboutawalid/real-dataset`.

**Ce notebook est réglé sur `MODE = "full"`.** Pour le lancer : *Save Version → Save & Run All
(Commit)*. Il tourne en arrière-plan, navigateur fermé : entraînement complet puis export en GGUF.
Durée mesurée le 2026-12-06 sur un T4 : **2 h 48** (entraînement 2 h 30, export 18 min).

**N'utilise pas *Run All* dans l'éditeur.** Seul *Save & Run All* conserve les fichiers (onglet
*Output* de la version). Dans une session interactive, `/kaggle/working` disparaît à l'arrêt de la
session : c'est très probablement ce qui a fait perdre l'adaptateur et le GGUF du run du
2026-12-06. Le notebook refuse donc de lancer `full` en interactif ; `ALLOW_INTERACTIVE = True` lève le refus (télécharge
alors le zip, puis le GGUF, dès qu'ils apparaissent).

**Les trois valeurs de `MODE`**
1. `"full"` : entraînement complet (3 époques, arrêt anticipé possible) + export. **Valeur actuelle.**
2. `"smoke"` : 5 pas d'entraînement et une répétition de l'export sur un modèle minuscule (≈ 11 min).
   Ne produit aucun modèle utilisable.
3. `"export"` : refait seulement l'export à partir d'un adaptateur déjà entraîné (ajouté en *Input*) ;
   peut tourner **sans GPU**, donc sans consommer de quota GPU.
"""

PARAMS = '''\
# MODE : "full" (entraînement complet + export), "smoke" (5 pas + répétition de l'export),
#        "export" (refait seulement l'export d'un adaptateur existant).
MODE = "full"
SEED = 0  # une graine par exécution : 0, 1, 2
# Ablation sans les décisions de politique : train_no_policy.jsonl / validation_no_policy.jsonl
TRAIN_FILE = "train.jsonl"
VAL_FILE = "validation.jsonl"
# Options supplémentaires du script, par exemple après un « out of memory » :
#   EXTRA = "--per-device-batch 1 --grad-accum 16"
EXTRA = ""
# Un vrai run se lance avec Save Version -> Save & Run All : seul ce mode conserve les fichiers.
# Dans une session interactive, /kaggle/working disparaît à l'arrêt de la session (très
# probablement ce qui a fait perdre l'adaptateur et le GGUF du run du 2026-12-06). True : lancer
# quand même en interactif, en téléchargeant soi-même les fichiers dès qu'ils apparaissent.
ALLOW_INTERACTIVE = False
# CHEMINS. Tout ce que le notebook LIT est dans DATA_DIR (dataset, lecture seule). Tout ce qu'il
# ÉCRIT et conserve est sous WORK (le seul dossier inscriptible, limité à 20 Go). Les gros
# fichiers intermédiaires vont dans /kaggle/temp (voir la cellule suivante), non conservés.
DATA_DIR = "/kaggle/input/datasets/benboutawalid/real-dataset"
WORK = "/kaggle/working"
assert MODE in ("smoke", "full", "export"), "MODE doit valoir 'smoke', 'full' ou 'export'"

import subprocess
import sys


def sh(command: str, check: bool = True) -> int:
    """Run a shell command and stream its output into the cell."""
    process = subprocess.Popen(
        command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    for line in process.stdout:
        print(line, end="")
    code = process.wait()
    if check and code != 0:
        raise RuntimeError(f"commande en échec (code {code}) : {command}")
    return code
'''

RUNTYPE = """\
import os

# "Interactive" dans l'éditeur, "Batch" avec Save & Run All : valeurs relevées par d'autres
# utilisateurs de Kaggle, non documentées. Une valeur inconnue n'interdit donc rien.
run_type = os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
print("Mode d'exécution Kaggle :", run_type or "inconnu")
if run_type == "Interactive":
    lost = "les fichiers de /kaggle/working (adaptateur, GGUF) "
    lost += "disparaissent à l'arrêt de la session"
    if MODE == "full" and not ALLOW_INTERACTIVE:
        raise SystemExit(
            f"Session interactive : {lost}. Lance plutôt Save Version -> Save & Run All "
            "(Commit), qui les conserve dans l'onglet Output de la version. Pour lancer quand "
            "même ici, mets ALLOW_INTERACTIVE = True et télécharge le zip puis le GGUF "
            "dès qu'ils apparaissent."
        )
    print(f"ATTENTION : session interactive, {lost}. Télécharge-les dès qu'ils apparaissent.")
"""

PATHS = """\
import hashlib
import json
import os
import pathlib
import shutil

TEMP = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp"
data = pathlib.Path(DATA_DIR)

print("ENTREE (lecture seule) :", DATA_DIR)
if MODE != "export":
    needed = ("train.jsonl", "validation.jsonl", "manifest.json", TRAIN_FILE, VAL_FILE)
    missing = sorted({name for name in needed if not (data / name).is_file()})
    if missing:
        found = sorted({str(p.parent) for p in pathlib.Path("/kaggle/input").rglob("train.jsonl")})
        raise SystemExit(
            f"Absents de {DATA_DIR} : {missing}. Dossiers qui contiennent train.jsonl : "
            f"{found or 'aucun'}. Corrige DATA_DIR (ou le contenu du dataset)."
        )
    bad = []
    sums = data / "SHA256SUMS"
    for line in sums.read_text().splitlines() if sums.is_file() else []:
        digest, _, name = line.partition("  ")
        present = bool(name) and (data / name).is_file()
        if present and hashlib.sha256((data / name).read_bytes()).hexdigest() != digest:
            bad.append(name)
    assert not bad, f"Fichiers du dataset altérés ou incomplets : {bad}"
    manifest = json.loads((data / "manifest.json").read_text())
    signoff = manifest["policy_signoff"]
    contract = manifest["production_contract"]
    print("  jeu", manifest["version"], "| prompt", contract["prompt_version"])
    print("  politiques en attente :", signoff["pending_ids"] or "aucune")
    # Le jeu figé le __FROZEN_ON__ (finetuning/dataset_freeze.json) : seul lui est mesuré et entraîné.
    frozen_version = "__FROZEN_VERSION__"
    frozen_sha256 = __FROZEN_SHA256__
    drift = [
        name
        for name, digest in frozen_sha256.items()
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != digest
    ]
    if manifest["version"] != frozen_version or drift:
        outdated = f"Dataset périmé : version {manifest['version']} (attendue {frozen_version}), "
        outdated += f"fichiers différents du jeu figé : {drift or 'aucun'}. "
        outdated += "Téléverse une nouvelle version de real-dataset avec le paquet "
        outdated += f"{frozen_version}."
        assert MODE != "full", outdated
        print("  ATTENTION :", outdated)
    else:
        print(f"  jeu figé {frozen_version} : empreintes de train et validation conformes")
    expected = "travel-request-extraction-v3"
    if contract["prompt_version"] != expected:
        stale = f"Dataset périmé : prompt {contract['prompt_version']}, attendu {expected}. "
        stale += "Re-téléverse le paquet régénéré (prepare_kaggle_dataset.py)."
        assert MODE != "full", stale
        print("  ATTENTION :", stale)
    if MODE == "full":
        assert signoff["training_ready"], "Jeu non validé : un vrai run est refusé."
    for name in sorted(os.listdir(data)):
        print(f"  {name:30s} {(data / name).stat().st_size:>10,} octets")

print("SORTIE (inscriptible, conservée) :", WORK)
is_input = str(pathlib.Path(WORK).resolve()).startswith("/kaggle/input")
assert not is_input, "WORK est sous /kaggle/input, qui est en lecture seule"
probe = pathlib.Path(WORK) / ".sonde_ecriture"
probe.write_text("ok")
probe.unlink()
print("  run/ (adaptateur, journaux), gguf/ (modèle), coalition_ft_seed*.zip, les deux scripts")
print("TEMPORAIRE (non conservé) :", TEMP, "-> modèle de base (cache), fusion, llama.cpp")
for path in (WORK, TEMP):
    print(f"  libre dans {path:15s}", round(shutil.disk_usage(path).free / 2**30, 1), "Go")
"""

ENVIRONMENT = """\
import urllib.request

if MODE == "export":
    print("MODE export : pas de GPU nécessaire.")
else:
    query = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    gpu = subprocess.run(query, capture_output=True, text=True, check=False)
    assert gpu.stdout.strip(), "Pas de GPU : Session options > Accelerator > GPU T4"
    print("GPU :", gpu.stdout.strip())
try:
    urllib.request.urlopen("https://huggingface.co", timeout=10)
    print("Internet : OK")
except OSError as exc:  # URLError and timeouts are OSError
    print("Internet : INACCESSIBLE (", type(exc).__name__, ") -> Session options > Internet > On")

# torch et transformers viennent de l'image Kaggle ; on met à jour seulement ce qui doit l'être.
sh("pip install -q -U bitsandbytes peft accelerate")
probe = "import torch, transformers, peft"
probe += "; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
sh(f'{sys.executable} -c "{probe}"')
"""

CHECK = """\
# Tokenise tout le jeu avec le vrai tokenizer, sans GPU : longueurs, masque de perte, gabarit de chat.
if MODE != "export":
    options = f"--data {DATA_DIR} --train-file {TRAIN_FILE} --val-file {VAL_FILE}"
    options += f" --output {WORK}/run"
    sh(f"{sys.executable} {WORK}/train_qlora.py --model auto --check-data {options}")
"""

TRAIN = """\
if MODE != "export":
    options = f"--data {DATA_DIR} --train-file {TRAIN_FILE} --val-file {VAL_FILE}"
    options += f" --seed {SEED} --output {WORK}/run"
    flag = "--smoke" if MODE == "smoke" else ""
    sh(f"{sys.executable} {WORK}/train_qlora.py --model auto {options} {flag} {EXTRA}")
    if MODE == "smoke":
        print("\\nSMOKE OK : regarde peak_gpu, s/step, la projection, et l'absence de NaN.")
"""

EXPORT = """\
# Un échec de l'export ne doit jamais faire perdre l'adaptateur : check=False. L'export se refait
# ensuite avec MODE = "export".
import pathlib

out = f"{WORK}/gguf"
free = "--free-cache"  # libère les 15 Go du modèle de base une fois la fusion écrite
script = f"{sys.executable} {WORK}/export_gguf.py"
# Même cache que l'entraînement (le modèle de 15 Go n'est pas retéléchargé) et même dossier temporaire.
script += f" --work {TEMP}/export --cache {TEMP}/hf"
if MODE == "smoke":
    # Répétition sur un modèle minuscule : mêmes outils (fusion, convertisseur, quantification).
    sh(f"{script} --rehearsal --out {TEMP}/rehearsal", check=False)
    print("\\n'rehearsal OK' plus haut = la chaîne d'export fonctionne : passe MODE = 'full'.")
elif MODE == "full":
    sh(f"{script} --adapter {WORK}/run/adapter --out {out} {free}", check=False)
else:
    found = sorted(pathlib.Path("/kaggle/input").rglob("adapter_config.json"))
    message = "Aucun adaptateur en Input : Add Input > dossier adapter/ d'une version précédente"
    assert found, message
    adapter_dir = found[0].parent
    print("adaptateur :", adapter_dir)
    sh(f"{script} --adapter {adapter_dir} --out {out} {free}", check=False)
"""

PACKAGE = """\
import hashlib
import json
import os
import pathlib
import shutil


def digest(path: pathlib.Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


work = pathlib.Path(WORK)
if MODE == "full":
    run = work / "run"
    finished = (run / "RUN_OK").exists()
    assert finished, "L'entraînement ne s'est pas terminé : lis le journal plus haut."
    summary = json.loads((run / "run_summary.json").read_text())
    keys = ("wall_minutes", "steps", "epochs_done", "stopped_by_time_limit")
    keys += ("eval_loss_first", "eval_loss_best", "peak_gpu_gb", "best_checkpoint")
    for key in keys:
        print(f"{key:24s}", summary[key])
    gen = summary["generation_check"]
    if gen:
        total = gen["examples"]
        print(f"contrôle de génération : JSON valide {gen['valid_json']}/{total},", end=" ")
        print(f"réponse exacte {gen['exact_match']}/{total}")
        weak = {name: rate for name, rate in gen["field_accuracy"].items() if rate < 1}
        print("champs imparfaits :", weak or "aucun")
        for failure in gen["first_failures"]:
            print(f"  échec {failure['index']:>3} : {failure['problem']}")
            print("     ", failure["output"])
    shutil.make_archive(f"{WORK}/coalition_ft_seed{SEED}", "zip", WORK, "run")
if MODE in ("full", "export"):
    # gguf/ est absent si l'export a échoué : ce n'est pas une raison de faire échouer le notebook.
    sh(f"ls -la {WORK} {WORK}/gguf", check=False)
    model = work / "gguf" / "model-Q4_K_M.gguf"
    report = work / "gguf" / "export_report.json"
    produced = [model, report]
    if MODE == "full":
        produced = [work / f"coalition_ft_seed{SEED}.zip", *produced]
        produced.append(work / "run" / "adapter" / "adapter_model.safetensors")
    print("\\nFICHIERS PRODUITS : taille exacte et SHA-256, à comparer avec tes téléchargements")
    for path in produced:
        name = path.relative_to(work)
        if path.is_file():
            print(f"  {path.stat().st_size:>14,} octets  {digest(path)}  {name}")
        else:
            print(f"  {'ABSENT':>14}  {name}")
    if model.is_file() and report.is_file():
        inspection = json.loads(report.read_text()).get("inspection")
        print(f"\\nExport terminé. Contrôle de l'en-tête GGUF : {inspection}")
    elif model.is_file():
        print("\\nModèle présent mais rapport absent : lis le journal de l'export plus haut.")
    else:
        print("\\nEXPORT ABSENT : l'adaptateur est intact (run/adapter).")
        print("Refais l'export avec MODE = 'export'.")
    wanted = "gguf/"
    if MODE == "full":
        wanted = "le zip d'abord (l'adaptateur)" + (", puis gguf/" if model.is_file() else "")
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Interactive":
        print(f"\\nINTERACTIF : télécharge MAINTENANT {wanted} (panneau Output).")
        print("Ils disparaissent à l'arrêt de la session.")
    else:
        print(f"\\nA TELECHARGER (onglet Output de la version) : {wanted}.")
"""

OUTRO = """\
## Après l'exécution

Dans l'onglet **Output** de la **version enregistrée** (pas dans l'éditeur) : télécharge
`coalition_ft_seed0.zip` d'abord (l'adaptateur, 150 Mo : c'est ce qui ne se refait pas), puis
`gguf/model-Q4_K_M.gguf` (≈ 4,7 Go) et `gguf/export_report.json`, tous sous `/kaggle/working`.
La dernière cellule affiche la taille exacte et le SHA-256 de chaque fichier : compare-les à tes
téléchargements (`ls -l`, `shasum -a 256`). Sur le Mac, suis `README_KAGGLE.md` §6 et §7 :
`make_modelfile.py`, `ollama create`, puis mesure sur la validation avec le modèle **déployé**,
avant tout le reste.
"""


def code(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "code",
        "id": cell_id,
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": lines(source),
    }


def markdown(cell_id: str, source: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": lines(source)}


def lines(text: str) -> list[str]:
    parts = text.splitlines(keepends=True)
    if parts and parts[-1].endswith("\n"):
        parts[-1] = parts[-1][:-1]
    return parts


def paths_cell() -> str:
    """The paths cell, with the frozen dataset's identity read from the freeze record."""
    if not FREEZE.is_file():
        raise SystemExit(f"{FREEZE} is missing: run finetuning/build_dataset.py --freeze first")
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    names = ("train.jsonl", "validation.jsonl")
    # written the way ruff formats it inside the cell's ``if`` block: the notebook stays stable
    literal = "{\n" + "".join(f'        "{n}": "{frozen["files"][n]}",\n' for n in names) + "    }"
    return (
        PATHS.replace("__FROZEN_VERSION__", frozen["version"])
        .replace("__FROZEN_ON__", frozen["frozen_on"])
        .replace("__FROZEN_SHA256__", literal)
    )


def build() -> dict:
    train_script = (HERE / "train_qlora.py").read_text(encoding="utf-8")
    export_script = (HERE / "export_gguf.py").read_text(encoding="utf-8")
    cells = [
        markdown("intro", INTRO),
        code("params", PARAMS),
        markdown(
            "paths-title",
            "## 0. Mode d'exécution et chemins\nSession interactive ou Save & Run All ; puis "
            "entrée : le dataset (lecture seule), sortie : `/kaggle/working`. Vérifie les "
            "fichiers, leurs empreintes et l'écriture avant tout calcul.",
        ),
        code("runtype", RUNTYPE),
        code("paths", paths_cell()),
        markdown("env-title", "## 1. Environnement\nGPU, Internet, versions des bibliothèques."),
        code("env", ENVIRONMENT),
        markdown(
            "scripts-title",
            "## 2. Les deux scripts\nÉcrits dans `/kaggle/working` (ils font partie du résultat conservé).",
        ),
        code("script-train", "%%writefile /kaggle/working/train_qlora.py\n" + train_script),
        code("script-export", "%%writefile /kaggle/working/export_gguf.py\n" + export_script),
        markdown("check-title", "## 3. Contrôle des données (sans GPU)"),
        code("check", CHECK),
        markdown(
            "train-title",
            "## 4. Entraînement\n`smoke` = 5 pas ; `full` = l'entraînement complet (≈ 3 époques).",
        ),
        code("train", TRAIN),
        markdown(
            "export-title",
            "## 5. Export vers Ollama\nFusion de l'adaptateur, conversion GGUF, quantification Q4_K_M.",
        ),
        code("export", EXPORT),
        markdown("package-title", "## 6. Résumé et archive"),
        code("package", PACKAGE),
        markdown("outro", OUTRO),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--check", action="store_true", help="fail if the notebook differs from a fresh build"
    )
    args = p.parse_args(argv)
    text = json.dumps(build(), indent=1, ensure_ascii=False) + "\n"
    if args.check:
        if not NOTEBOOK.is_file() or NOTEBOOK.read_text(encoding="utf-8") != text:
            print(
                "qlora_kaggle.ipynb is out of date: run finetuning/kaggle/build_notebook.py",
                file=sys.stderr,
            )
            return 1
        print("notebook up to date")
        return 0
    NOTEBOOK.write_text(text, encoding="utf-8")
    print(f"written {NOTEBOOK} ({len(text) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
