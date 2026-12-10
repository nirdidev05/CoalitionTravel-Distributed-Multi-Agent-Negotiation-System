#!/usr/bin/env bash
# CoalitionTravel : lance le backend (FastAPI) et l'interface (Streamlit).
#
#   ./run_app.sh            vérifie Ollama et le modèle, puis démarre backend + interface
#   ./run_app.sh --check    vérifie seulement (code de sortie 1 si le modèle n'est pas prêt)
#   ./run_app.sh --api-only démarre seulement le backend
#
# Variables : API_PORT (8000), UI_PORT (8501), PYTHON (.venv/bin/python). La configuration (modèle,
# URL d'Ollama...) vient de .env ou de l'environnement : voir .env.example.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-.venv/bin/python}"
API_PORT="${API_PORT:-8000}"
UI_PORT="${UI_PORT:-8501}"
export PYTHONPATH="Multi-Agent${PYTHONPATH:+:$PYTHONPATH}"
export COALITION_API_URL="${COALITION_API_URL:-http://127.0.0.1:${API_PORT}}"

if [ ! -x "$PYTHON" ]; then
  echo "Python introuvable : $PYTHON. Créez l'environnement :" >&2
  echo "  python3 -m venv .venv && .venv/bin/python -m pip install -e '.[dev,app]'" >&2
  exit 2
fi

echo "== Contrôle d'Ollama et du modèle d'extraction =="
if "$PYTHON" -m coalition_travel.infrastructure.llm.model_check; then
  echo "Le modèle est prêt."
else
  echo "ATTENTION : le modèle n'est pas prêt (voir ci-dessus). L'application démarre quand même et" >&2
  echo "affichera l'erreur ; aucun repli silencieux vers un autre modèle n'est fait." >&2
  [ "${1:-}" = "--check" ] && exit 1
fi
[ "${1:-}" = "--check" ] && exit 0

pids=()
cleanup() { for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

echo "== Backend : http://127.0.0.1:${API_PORT}  (documentation : /docs) =="
"$PYTHON" -m uvicorn coalition_travel.api.app:app --host 127.0.0.1 --port "$API_PORT" --log-level warning &
pids+=("$!")
for _ in $(seq 1 40); do
  curl -sf "http://127.0.0.1:${API_PORT}/health" >/dev/null 2>&1 && break
  sleep 0.5
done
curl -sf "http://127.0.0.1:${API_PORT}/health" >/dev/null || { echo "Le backend ne répond pas." >&2; exit 1; }

if [ "${1:-}" = "--api-only" ]; then
  echo "Backend prêt. Ctrl-C pour arrêter."
  wait
else
  echo "== Interface : http://127.0.0.1:${UI_PORT} =="
  "$PYTHON" -m streamlit run Multi-Agent/coalition_travel/ui/app.py \
    --server.port "$UI_PORT" --server.address 127.0.0.1 --browser.gatherUsageStats false
fi
