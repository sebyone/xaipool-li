#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# Prepare the REMOTE reranking model served over HTTP on vLLM (the /v1/rerank or
# /score endpoint). Used by the host application to re-order retrieval candidates;
# xaipool-li does not rerank in-process. Reached over HTTP like the other remotes.
#
# Config (env):
#   RERANK_MODEL  HF repo to serve        (default: Qwen/Qwen3-Reranker-0.6B)
#   SERVE_PORT    vLLM port               (default: 8004)
#   SERVE_HOST    bind address            (default: 0.0.0.0)
#   GPU_UTIL      gpu-memory-utilization  (default: 0.30)
#   VENV          venv with vllm installed
#
# Usage:  ./prepara.sh [--serve]
# Idempotent download.
set -euo pipefail

QUI="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$QUI/../../.venv}"
PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

MODEL="${RERANK_MODEL:-Qwen/Qwen3-Reranker-0.6B}"
SERVE_PORT="${SERVE_PORT:-8004}"
SERVE_HOST="${SERVE_HOST:-0.0.0.0}"
GPU_UTIL="${GPU_UTIL:-0.30}"

[ -x "$PY" ] || { echo "venv not found in $VENV (create it and install vllm + huggingface-hub)" >&2; exit 2; }

echo ">> pre-downloading $MODEL into HF_HOME=$HF_HOME"
MODEL="$MODEL" "$PY" - <<'PY'
import os
from huggingface_hub import snapshot_download
m = os.environ["MODEL"]
snapshot_download(m)
print("  reranker weights ok:", m)
PY

if [ "${1:-}" = "--serve" ]; then
  echo ">> starting vLLM (reranking/score) for $MODEL on $SERVE_HOST:$SERVE_PORT"
  exec "$PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --task score \
    --host "$SERVE_HOST" --port "$SERVE_PORT" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --served-model-name reranking
else
  cat <<EOF
Weights in cache: $HF_HOME
To serve it (POST /v1/rerank or /score):
  ./prepara.sh --serve
  # host app:  RERANK_URL=http://<this-host>:$SERVE_PORT/v1  RERANK_MODEL=reranking
EOF
fi
