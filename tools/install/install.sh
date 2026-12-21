#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# Install xaipool-li (the package) into a virtual environment, with the extras you
# choose. Thin, idempotent wrapper around `python -m venv` + `pip install`.
#
# It does NOT install the CUDA toolkit or the NVIDIA driver (system prerequisites —
# see the per-hardware READMEs) and it does NOT start any service (use
# install-service.sh for that).
#
# Config (env or flags):
#   VENV     target venv dir           (default: ./.venv)
#   EXTRAS   pip extras, comma-sep      (default: none -> core only; e.g. tox,yolo,vlm or all)
#   PYTHON   base interpreter           (default: python3)
#   TORCH_INDEX   extra-index-url for torch (e.g. https://download.pytorch.org/whl/cpu
#                 or .../cu128 for Blackwell); when set, torch is installed first.
#
# Usage:
#   ./install.sh                        # core only, into ./.venv
#   EXTRAS=tox,yolo,vlm ./install.sh    # the in-process stages
#   EXTRAS=all TORCH_INDEX=https://download.pytorch.org/whl/cu128 ./install.sh
set -euo pipefail

QUI="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$QUI/../.." && pwd)"          # repo root (tools/install -> ../..)
VENV="${VENV:-$ROOT/.venv}"
PYTHON="${PYTHON:-python3}"
EXTRAS="${EXTRAS:-}"

echo ">> running prerequisite check"
bash "$QUI/check-prereqs.sh" || { echo "fix the prerequisites above, then re-run" >&2; exit 1; }

if [ ! -x "$VENV/bin/python" ]; then
  echo ">> creating venv at $VENV"
  "$PYTHON" -m venv "$VENV"
fi
PY="$VENV/bin/python"
"$PY" -m pip install --upgrade pip >/dev/null

# Optional: install a specific torch build FIRST (CPU-only or Blackwell cu128), so the
# stage extras do not pull the default CUDA build on top.
if [ -n "${TORCH_INDEX:-}" ]; then
  echo ">> installing torch from $TORCH_INDEX (before the extras)"
  "$PY" -m pip install torch torchvision --index-url "$TORCH_INDEX"
fi

if [ -n "$EXTRAS" ]; then
  echo ">> installing xaipool-li[$EXTRAS] from $ROOT"
  "$PY" -m pip install "$ROOT[$EXTRAS]"
else
  echo ">> installing xaipool-li (core only) from $ROOT"
  "$PY" -m pip install "$ROOT"
fi

echo ">> verifying the import (must not pull torch for the core)"
"$PY" - <<'PY'
import xaipool_li
print("  xaipool_li OK; device:", xaipool_li.dispositivo())
print("  catalog stages:", [m["stadio"] for m in xaipool_li.modelli_disponibili()])
PY

echo "Done. Activate with:  source $VENV/bin/activate"
