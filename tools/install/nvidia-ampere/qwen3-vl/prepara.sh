#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# Prepare the REMOTE vision model served to xaipool-li over HTTP: Qwen3-VL on vLLM
# (OpenAI-compatible). This is the `vlm-remoto` alternative to the local SmolVLM:
# xaipool-li reaches it with its vision client (PAAI_LLM_VL_URL / VLM_REMOTO_URL).
#
# Config (env):
#   QWEN3VL_MODEL  HF repo to serve        (default: Qwen/Qwen3-VL-8B-Instruct)
#   SERVE_PORT     vLLM port               (default: 8002)
#   SERVE_HOST     bind address            (default: 0.0.0.0)
#   GPU_UTIL       gpu-memory-utilization  (default: 0.90)
#   MAX_LEN        max-model-len           (default: 8192)
#   VENV           venv with vllm installed
#
# Usage:  ./prepara.sh [--serve]
# Idempotent download.
set -euo pipefail

QUI="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$QUI/../../.venv}"
PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

MODEL="${QWEN3VL_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
SERVE_PORT="${SERVE_PORT:-8002}"
SERVE_HOST="${SERVE_HOST:-0.0.0.0}"
GPU_UTIL="${GPU_UTIL:-0.90}"
MAX_LEN="${MAX_LEN:-8192}"

[ -x "$PY" ] || { echo "venv not found in $VENV (create it and install vllm + huggingface-hub)" >&2; exit 2; }

echo ">> pre-downloading $MODEL into HF_HOME=$HF_HOME"
MODEL="$MODEL" "$PY" - <<'PY'
import os
from huggingface_hub import snapshot_download
m = os.environ["MODEL"]
snapshot_download(m)
print("  qwen3-vl weights ok:", m)
PY

if [ "${1:-}" = "--serve" ]; then
  echo ">> starting vLLM (vision, OpenAI-compatible) for $MODEL on $SERVE_HOST:$SERVE_PORT"
  exec "$PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --host "$SERVE_HOST" --port "$SERVE_PORT" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAX_LEN" \
    --served-model-name qwen3-vl
else
  cat <<EOF
Weights in cache: $HF_HOME
To serve it and use it as the remote VLM:
  ./prepara.sh --serve
  export PAAI_LLM_VL_URL=http://<this-host>:$SERVE_PORT/v1    # for LLMHandler image calls
  export PAAI_LLM_VL_MODEL=qwen3-vl
  # or, for the vlm-remoto catalog entry:
  export VLM_REMOTO_URL=http://<this-host>:$SERVE_PORT/v1
  export VLM_REMOTO_MODEL=qwen3-vl
EOF
fi
