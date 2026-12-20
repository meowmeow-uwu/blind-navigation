#!/usr/bin/env bash
# Configure Ollama GPU server to accept LAN / Tailscale requests from Raspberry Pi 4
# and keep qwen2.5vl:3b warm in VRAM for 30 minutes (no cold start).
set -euo pipefail

OVERRIDE_DIR="/etc/systemd/system/ollama.service.d"
OVERRIDE_FILE="${OVERRIDE_DIR}/override.conf"

sudo mkdir -p "${OVERRIDE_DIR}"
sudo tee "${OVERRIDE_FILE}" >/dev/null <<'EOF'
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
Environment="OLLAMA_KEEP_ALIVE=30m"
EOF

sudo systemctl daemon-reload
sudo systemctl restart ollama
sleep 1
systemctl is-active ollama
ss -tln | grep 11434 || true
echo "Ollama configured: OLLAMA_HOST=0.0.0.0:11434, OLLAMA_KEEP_ALIVE=30m"
