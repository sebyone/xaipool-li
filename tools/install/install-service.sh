#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# Install a systemd service that serves one of the REMOTE models (vLLM) that
# xaipool-li reaches over HTTP — qwen3 / qwen3-vl / embedding / reranking. It wraps
# the matching `prepara.sh --serve` in a unit so the server starts on boot and
# restarts on failure.
#
# This installs a SERVICE on the serving host; it is NOT for the in-process cascade
# (that loads in the host app's own process). Requires root for systemd.
#
# Config (env or flags):
#   MODEL     one of: qwen3 | qwen3-vl | embedding | reranking   (required)
#   PROFILE   hardware profile dir: nvidia-ampere | nvidia-blackwell  (default: nvidia-ampere)
#   VENV      venv with vllm installed                           (required)
#   SERVE_PORT / SERVE_HOST / GPU_UTIL / <MODEL>_MODEL  passed through to prepara.sh
#   UNIT_NAME systemd unit name     (default: xpool-<MODEL>)
#   USER_NAME run-as user           (default: current $SUDO_USER or root)
#   DRY_RUN=1 print the unit and the commands without installing
#
# Usage (as root):
#   MODEL=qwen3 VENV=/opt/vllm/.venv ./install-service.sh
#   MODEL=qwen3-vl PROFILE=nvidia-blackwell VENV=/opt/vllm/.venv ./install-service.sh
set -euo pipefail

QUI="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL:?set MODEL=qwen3|qwen3-vl|embedding|reranking}"
PROFILE="${PROFILE:-nvidia-ampere}"
VENV="${VENV:?set VENV=/path/to/a/venv/with/vllm}"
UNIT_NAME="${UNIT_NAME:-xpool-$MODEL}"
USER_NAME="${USER_NAME:-${SUDO_USER:-root}}"
DRY_RUN="${DRY_RUN:-0}"

case "$MODEL" in qwen3|qwen3-vl|embedding|reranking) ;; *) echo "invalid MODEL=$MODEL" >&2; exit 2;; esac

# The serving script: Blackwell reuses the Ampere scripts (no duplicate), so always
# resolve the prepara.sh under nvidia-ampere/<model>/ regardless of PROFILE.
PREPARA="$QUI/nvidia-ampere/$MODEL/prepara.sh"
[ -x "$PREPARA" ] || { echo "serving script not found/executable: $PREPARA" >&2; exit 2; }
[ -x "$VENV/bin/python" ] || { echo "venv has no python: $VENV" >&2; exit 2; }

# Environment forwarded into the unit (only the ones that are set).
ENV_LINES=""
for v in HF_HOME SERVE_PORT SERVE_HOST GPU_UTIL MAX_LEN \
         QWEN3_MODEL QWEN3VL_MODEL EMBED_MODEL RERANK_MODEL; do
  val="${!v:-}"
  [ -n "$val" ] && ENV_LINES="${ENV_LINES}Environment=$v=$val"$'\n'
done

UNIT_PATH="/etc/systemd/system/${UNIT_NAME}.service"
read -r -d '' UNIT <<EOF || true
[Unit]
Description=xpool-li remote model: ${MODEL} (vLLM, profile ${PROFILE})
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${USER_NAME}
${ENV_LINES}Environment=VENV=${VENV}
ExecStart=/usr/bin/env bash ${PREPARA} --serve
Restart=on-failure
RestartSec=5
TimeoutStartSec=0

[Install]
WantedBy=multi-user.target
EOF

if [ "$DRY_RUN" = 1 ]; then
  echo "# DRY RUN — would write $UNIT_PATH:"; echo "$UNIT"
  echo "# then: systemctl daemon-reload && systemctl enable --now $UNIT_NAME"
  exit 0
fi

[ "$(id -u)" = 0 ] || { echo "run as root to install the systemd unit (or use DRY_RUN=1)" >&2; exit 1; }
echo ">> writing $UNIT_PATH"
printf '%s\n' "$UNIT" > "$UNIT_PATH"
systemctl daemon-reload
systemctl enable --now "$UNIT_NAME"
echo ">> ${UNIT_NAME} started. Logs:  journalctl -u ${UNIT_NAME} -f"
