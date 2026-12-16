#!/usr/bin/env bash
# Run the API (:8000) and the web app (:5173) together. Ctrl+C stops both.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

(cd "$ROOT/backend" && uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000) &
API=$!
(cd "$ROOT/frontend" && npm run dev -- --port 5173 --strictPort) &
WEB=$!
trap 'kill $API $WEB 2>/dev/null' INT TERM EXIT
wait
