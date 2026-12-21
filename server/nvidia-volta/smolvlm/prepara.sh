#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# Pre-downloads the local `vlm` stage (SmolVLM) into the HuggingFace cache, so the
# first startup does not pull it on the fly. GPU vs CPU is decided by the runtime.
# Default: SmolVLM-500M (the one aiasm configures). For the component's 256M:
#   VLM_MODEL=HuggingFaceTB/SmolVLM-256M-Instruct ./prepara.sh
# Idempotent: if the weights are already in cache, HuggingFace does not re-download.
#
# Usage (from the host app's venv):
#   VENV=../../../../../aiasm/.venv ./prepara.sh
set -euo pipefail

QUI="$(cd "$(dirname "$0")" && pwd)"
AIASM="${AIASM:-$(cd "$QUI/../../../../../aiasm" && pwd)}"
VENV="${VENV:-$AIASM/.venv}"
PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
MODELLO="${VLM_MODEL:-HuggingFaceTB/SmolVLM-500M-Instruct}"

[ -x "$PY" ] || { echo "venv not found in $VENV (create it and install requirements.txt)" >&2; exit 2; }

echo ">> pre-downloading $MODELLO into HF_HOME=$HF_HOME"
MODELLO="$MODELLO" "$PY" - <<'PY'
import os
from transformers import AutoProcessor, AutoModelForVision2Seq
m = os.environ["MODELLO"]
AutoProcessor.from_pretrained(m)
AutoModelForVision2Seq.from_pretrained(m)
print("  vlm ok:", m)
PY

echo "Done. Weights in cache: $HF_HOME"
