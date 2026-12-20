#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HOST="${BLINDNAV_HOST:-0.0.0.0}"
PORT="${BLINDNAV_PORT:-8080}"

if [[ -x "$SCRIPT_DIR/../../.venv/bin/python" ]]; then
  PYTHON="$SCRIPT_DIR/../../.venv/bin/python"
elif [[ -x "$SCRIPT_DIR/../../../.venv/bin/python" ]]; then
  PYTHON="$SCRIPT_DIR/../../../.venv/bin/python"
else
  PYTHON="$(command -v python3)"
fi

echo "=================================================="
echo " BlindNav Edge Dashboard (FastAPI + AI Pipeline)"
echo " URL: http://${HOST}:${PORT}"
echo " Python: ${PYTHON}"
echo "=================================================="

exec "$PYTHON" -m uvicorn backend.app:app --host "$HOST" --port "$PORT" --log-level info
