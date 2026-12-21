#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# Prepares the `yolo` stage for the V100: downloads YOLO11n into aiasm/data/yolo11n.pt
# and initializes NudeNet (downloads its weights). GPU vs CPU is decided by the
# runtime: here only the weights are prepared, the same in both cases.
# Idempotent: if data/yolo11n.pt already exists it does not re-download (FORCE=1 to redo it).
#
# Usage (from the host app's venv):
#   VENV=../../../../../aiasm/.venv ./prepara.sh
set -euo pipefail

QUI="$(cd "$(dirname "$0")" && pwd)"
AIASM="${AIASM:-$(cd "$QUI/../../../../../aiasm" && pwd)}"
VENV="${VENV:-$AIASM/.venv}"
PY="$VENV/bin/python"
FORCE="${FORCE:-0}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

[ -x "$PY" ] || { echo "venv not found in $VENV (create it and install requirements.txt)" >&2; exit 2; }

echo ">> YOLO11n -> $AIASM/data/yolo11n.pt + NudeNet"
AIASM="$AIASM" FORCE="$FORCE" "$PY" - <<'PY'
import os, shutil
aiasm = os.environ["AIASM"]
force = os.environ.get("FORCE") == "1"
data = os.path.join(aiasm, "data")
os.makedirs(data, exist_ok=True)
dest = os.path.join(data, "yolo11n.pt")

if os.path.exists(dest) and not force:
    print("  yolo already present:", dest, "(FORCE=1 to redo it)")
else:
    from ultralytics import YOLO
    # ultralytics downloads ./yolo11n.pt by name into the cwd: download and move to data/.
    cwd_pt = os.path.join(os.getcwd(), "yolo11n.pt")
    YOLO("yolo11n.pt")
    if os.path.exists(cwd_pt):
        shutil.move(cwd_pt, dest)
    print("  yolo ok:", dest)

try:
    from nudenet import NudeDetector
    NudeDetector()
    print("  nudenet ok")
except Exception as e:
    print("  nudenet: skipped (", e, ") — nudity detection will stay off")
PY

echo "Done."
