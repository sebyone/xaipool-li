#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# Prepare the REMOTE embedding model served over HTTP on vLLM (OpenAI-compatible
# /v1/embeddings). Used by the host application for retrieval/RAG; xaipool-li does
# not embed in-process. Reached over HTTP like the other remote models.
#
# Config (env):
#   EMBED_MODEL   HF repo to serve        (default: Qwen/Qwen3-Embedding-0.6B)
#   SERVE_PORT    vLLM port               (default: 8003)
#   SERVE_HOST    bind address            (default: 0.0.0.0)
#   GPU_UTIL      gpu-memory-utilization  (default: 0.30)   # embeddings are light
#   VENV          venv with vllm installed
#
# Usage:  ./prepara.sh [--serve]
# Idempotent download.
set -euo pipefail

QUI="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$QUI/../../.venv}"
PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

MODEL="${EMBED_MODEL:-Qwen/Qwen3-Embedding-0.6B}"
SERVE_PORT="${SERVE_PORT:-8003}"
SERVE_HOST="${SERVE_HOST:-0.0.0.0}"
GPU_UTIL="${GPU_UTIL:-0.30}"

[ -x "$PY" ] || { echo "venv not found in $VENV (create it and install vllm + huggingface-hub)" >&2; exit 2; }

echo ">> pre-downloading $MODEL into HF_HOME=$HF_HOME"
MODEL="$MODEL" "$PY" - <<'PY'
import os
from huggingface_hub import snapshot_download
m = os.environ["MODEL"]
snapshot_download(m)
print("  embedding weights ok:", m)
PY

if [ "${1:-}" = "--serve" ]; then
  echo ">> starting vLLM (embeddings) for $MODEL on $SERVE_HOST:$SERVE_PORT"
  exec "$PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --task embed \
    --host "$SERVE_HOST" --port "$SERVE_PORT" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --served-model-name embedding
else
  cat <<EOF
Weights in cache: $HF_HOME
To serve it (POST /v1/embeddings):
  ./prepara.sh --serve
  # host app:  EMBED_URL=http://<this-host>:$SERVE_PORT/v1  EMBED_MODEL=embedding
EOF
fi
