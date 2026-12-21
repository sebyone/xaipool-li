#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# Prepares the `nb` stage (Naive Bayes) for the V100: downloads the dataset and trains
# the model, saving aiasm/data/nb_model.joblib. Runs on CPU, does not touch the GPU.
# Idempotent: if the artifact already exists it does not retrain (FORCE=1 to redo it).
#
# Usage (from the host app's venv, with its dependencies installed):
#   VENV=../../../../../aiasm/.venv ./prepara.sh
set -euo pipefail

QUI="$(cd "$(dirname "$0")" && pwd)"
# Root of the aiasm service (the models' host): climbs up from server/nvidia-volta/<sub>.
AIASM="${AIASM:-$(cd "$QUI/../../../../../aiasm" && pwd)}"
VENV="${VENV:-$AIASM/.venv}"
PY="$VENV/bin/python"
FORCE="${FORCE:-0}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

[ -x "$PY" ] || { echo "venv not found in $VENV (create it and install requirements.txt)" >&2; exit 2; }

ARTEFATTO="$AIASM/data/nb_model.joblib"
if [ -f "$ARTEFATTO" ] && [ "$FORCE" != "1" ]; then
  echo ">> nb already trained: $ARTEFATTO (FORCE=1 to redo it)"
  exit 0
fi

echo ">> 1/2  dataset (download_dataset.py writes the CSVs into $AIASM/data/)"
( cd "$AIASM" && "$PY" tools/download_dataset.py )

echo ">> 2/2  training Naive Bayes -> data/nb_model.joblib"
( cd "$AIASM" && "$PY" - <<'PY'
import os, glob
from xaipool_li import NaiveBayes
os.makedirs("data", exist_ok=True)
# download_dataset.py writes a train CSV into data/: take the first *train*.csv.
cand = sorted(glob.glob(os.path.join("data", "*train*.csv"))) or sorted(glob.glob(os.path.join("data", "*.csv")))
if not cand:
    raise SystemExit("No training CSV in data/: check download_dataset.py")
m = NaiveBayes()
m.train(cand[0])
m.save_model(os.path.join("data", "nb_model.joblib"))
print("  trained from:", cand[0])
PY
)

echo "Done. Artifact: $ARTEFATTO"
