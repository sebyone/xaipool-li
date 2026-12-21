#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# Prepare the REMOTE chat model served to xaipool-li over HTTP: Qwen3 on vLLM
# (OpenAI-compatible). This is NOT an in-process model — xaipool-li reaches it with
# its `esterno`/`aipool` backend (PAAI_LLM_CHAT_URL). The script pre-downloads the
# weights into the HuggingFace cache and, with `--serve`, starts the vLLM server.
#
# Config (env):
#   QWEN3_MODEL   HF repo to serve         (default: Qwen/Qwen3-8B)
#   SERVE_PORT    vLLM port                (default: 8001)
#   SERVE_HOST    bind address             (default: 0.0.0.0, reachable on the LAN)
#   GPU_UTIL      gpu-memory-utilization   (default: 0.90)
#   MAX_LEN       max-model-len            (default: 8192)
#   VENV          venv with vllm installed (default: ./.venv next to this host)
#
# Usage:
#   ./prepara.sh            # download the weights into HF_HOME only
#   ./prepara.sh --serve    # download (if needed) and start the vLLM server
#
# Idempotent download: HuggingFace does not re-fetch weights already in cache.
set -euo pipefail

QUI="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$QUI/../../.venv}"
PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

MODEL="${QWEN3_MODEL:-Qwen/Qwen3-8B}"
SERVE_PORT="${SERVE_PORT:-8001}"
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
print("  qwen3 weights ok:", m)
PY

if [ "${1:-}" = "--serve" ]; then
  echo ">> starting vLLM (OpenAI-compatible) for $MODEL on $SERVE_HOST:$SERVE_PORT"
  exec "$PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --host "$SERVE_HOST" --port "$SERVE_PORT" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAX_LEN" \
    --served-model-name qwen3
else
  cat <<EOF
Weights in cache: $HF_HOME
To serve it (OpenAI-compatible) point xaipool-li's esterno backend at it:
  ./prepara.sh --serve
  # then, for the host app / xaipool_li LLM client:
  export PAAI_LLM_CHAT_URL=http://<this-host>:$SERVE_PORT/v1
  export PAAI_LLM_CHAT_MODEL=qwen3
EOF
fi
