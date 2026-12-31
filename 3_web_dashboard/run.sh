#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Tự động nạp file .env nếu tồn tại (chứa cấu hình Kaggle API & Cloudflare Tunnel)
if [[ -f "$SCRIPT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/.env"
  set +a
fi

HOST="${BLINDNAV_HOST:-0.0.0.0}"
PORT="${BLINDNAV_PORT:-8080}"

# Cấu hình Fine-tuning từ xa qua Kaggle API & Cloudflare Tunnel (mặc định: local)
export BLINDNAV_TRAINING_BACKEND="${BLINDNAV_TRAINING_BACKEND:-local}"
export BLINDNAV_PUBLIC_URL="${BLINDNAV_PUBLIC_URL:-}"
export BLINDNAV_KAGGLE_USERNAME="${BLINDNAV_KAGGLE_USERNAME:-}"
export BLINDNAV_KAGGLE_BASE_DATASET="${BLINDNAV_KAGGLE_BASE_DATASET:-${BLINDNAV_KAGGLE_USERNAME:+${BLINDNAV_KAGGLE_USERNAME}/blindnav-base-weights}}"
export BLINDNAV_KAGGLE_JOB_DATASET="${BLINDNAV_KAGGLE_JOB_DATASET:-${BLINDNAV_KAGGLE_USERNAME:+${BLINDNAV_KAGGLE_USERNAME}/blindnav-job-input}}"
export BLINDNAV_KAGGLE_CPU_KERNEL="${BLINDNAV_KAGGLE_CPU_KERNEL:-${BLINDNAV_KAGGLE_USERNAME:+${BLINDNAV_KAGGLE_USERNAME}/blindnav-autolabel-cpu}}"
export BLINDNAV_KAGGLE_GPU_KERNEL="${BLINDNAV_KAGGLE_GPU_KERNEL:-${BLINDNAV_KAGGLE_USERNAME:+${BLINDNAV_KAGGLE_USERNAME}/blindnav-finetune-gpu}}"
export BLINDNAV_EXPORT_FORMAT="${BLINDNAV_EXPORT_FORMAT:-onnx}"

if [[ -x "$SCRIPT_DIR/../../.venv/bin/python" ]]; then
  PYTHON="$SCRIPT_DIR/../../.venv/bin/python"
elif [[ -x "$SCRIPT_DIR/../../../.venv/bin/python" ]]; then
  PYTHON="$SCRIPT_DIR/../../../.venv/bin/python"
else
  PYTHON="$(command -v python3)"
fi

if command -v amixer >/dev/null 2>&1; then
  amixer -q sset Master 100% unmute >/dev/null 2>&1 || true
fi
if command -v wpctl >/dev/null 2>&1; then
  wpctl set-mute @DEFAULT_AUDIO_SINK@ 0 >/dev/null 2>&1 || true
  wpctl set-volume @DEFAULT_AUDIO_SINK@ 1.0 >/dev/null 2>&1 || true
elif command -v pactl >/dev/null 2>&1; then
  pactl set-sink-mute @DEFAULT_SINK@ 0 >/dev/null 2>&1 || true
  pactl set-sink-volume @DEFAULT_SINK@ 100% >/dev/null 2>&1 || true
fi

echo "=================================================="
echo " BlindNav Edge Dashboard (FastAPI + AI Pipeline)"
echo " URL: http://${HOST}:${PORT}"
echo " Python: ${PYTHON}"
echo " Training Backend: ${BLINDNAV_TRAINING_BACKEND} (export=${BLINDNAV_EXPORT_FORMAT})"
if [[ "$BLINDNAV_TRAINING_BACKEND" == "kaggle" ]]; then
  echo " Public Tunnel URL: ${BLINDNAV_PUBLIC_URL:-<chưa cấu hình>}"
  echo " Kaggle User: ${BLINDNAV_KAGGLE_USERNAME:-<chưa cấu hình>}"
fi
echo "=================================================="

exec "$PYTHON" -m uvicorn backend.app:app --host "$HOST" --port "$PORT" --log-level info --timeout-graceful-shutdown 1
