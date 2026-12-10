#!/bin/sh
# Évaluation du jeu de test figé (300 exemples) : modèle ajusté puis modèle de base.
# Protocole : finetuning/results/EVALUATION_PROTOCOL_TEST.md. Le Mac doit être BRANCHÉ : le pilote
# s'arrête sous 25 % de batterie hors secteur (reprise : relancer la même commande, les blocs terminés
# sont conservés). Une seule exécution par modèle ; ne pas modifier la copie figée du code.
set -eu
cd "$(dirname "$0")/../.."
PROTOCOL=finetuning/results/EVALUATION_PROTOCOL_TEST.md
EVALUATOR=finetuning/results/test_split_code_snapshot/evaluator.sh
DATASET=data/finetuning/v0.2.1/eval_test.jsonl

caffeinate -ims .venv/bin/python finetuning/eval_blocks.py run --dataset "$DATASET" \
  --model qwen2.5-7b-coalition-s0 --workdir finetuning/results/blocks_tuned_test_v0.2.1_seed0 \
  --protocol "$PROTOCOL" --evaluator "$EVALUATOR" --freeze-check

# Modèle de base (digest attendu 845dbda0ea48…, contrôlé par le pilote dans le manifeste)
caffeinate -ims .venv/bin/python finetuning/eval_blocks.py run --dataset "$DATASET" \
  --model qwen2.5:7b --workdir finetuning/results/blocks_base_test_v0.2.1_seed0 \
  --protocol "$PROTOCOL" --evaluator "$EVALUATOR"
