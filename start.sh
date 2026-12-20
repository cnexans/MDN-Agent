#!/usr/bin/env bash
# Levanta juntos el backend (API) y el frontend. Ctrl+C apaga los dos.
#   ./start.sh            API en :8000, frontend en http://localhost:8501
# Necesita en .env: OPENAI_API_KEY, API_KEYS ("clave:cliente,...") y FRONTEND_API_KEY (una de esas claves).
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-.venv/bin/python}"
API_PORT="${API_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-8501}"
export API_URL="${API_URL:-http://localhost:$API_PORT}"

"$PYTHON" -m uvicorn backend.api.main:app --port "$API_PORT" &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT

"$PYTHON" -m streamlit run frontend/app.py --server.port "$FRONTEND_PORT" --server.headless true --browser.gatherUsageStats false
