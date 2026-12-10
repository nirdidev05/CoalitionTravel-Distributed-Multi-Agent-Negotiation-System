#!/bin/sh
# Evaluateur FIGÉ pour le jeu de test (EVALUATION_PROTOCOL_TEST.md).
# Il exécute la copie du code prise au lancement (dossier code/ à côté de ce script), jamais l'arbre
# de travail : une modification faite pendant les heures d'exécution ne peut pas atteindre les blocs suivants.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec env PYTHONPATH="$HERE/code" PYTHONDONTWRITEBYTECODE=1 \
  "$HERE/../../../.venv/bin/python" -m evaluate_requests "$@"
