#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# Pre-downloads the `tox` stage (XLM-R toxicity) into the HuggingFace cache, so the
# first startup does not pull it on the fly. Runs on CPU, does not touch the GPU.
# Idempotent: if the weights are already in cache, HuggingFace does not re-download.
#
# Usage (from the host app's venv):
#   VENV=../../../../../aiasm/.venv ./prepara.sh
#   TOX_MODEL=<repo-hf> VENV=... ./prepara.sh   # a different model
set -euo pipefail

QUI="$(cd "$(dirname "$0")" && pwd)"
AIASM="${AIASM:-$(cd "$QUI/../../../../../aiasm" && pwd)}"
VENV="${VENV:-$AIASM/.venv}"
PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
MODELLO="${TOX_MODEL:-textdetox/xlmr-large-toxicity-classifier}"

[ -x "$PY" ] || { echo "venv not found in $VENV (create it and install requirements.txt)" >&2; exit 2; }

echo ">> pre-downloading $MODELLO into HF_HOME=$HF_HOME"
MODELLO="$MODELLO" "$PY" - <<'PY'
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
m = os.environ["MODELLO"]
AutoTokenizer.from_pretrained(m)
AutoModelForSequenceClassification.from_pretrained(m)
print("  tox ok:", m)
PY

echo "Done. Weights in cache: $HF_HOME"
