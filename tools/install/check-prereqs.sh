#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# Verify the environment prerequisites before installing xaipool-li or serving the
# remote models. Read-only: it checks and reports, it does not install anything.
#
# Checks: Python version, pip/venv, a real CUDA probe (via xaipool_li if installed,
# else nvidia-smi), disk space for HF_HOME, and the optional serving deps (vllm).
#
# Usage:  ./check-prereqs.sh            # check for the in-process cascade
#         ./check-prereqs.sh --serve    # also check the vLLM serving prerequisites
#
# Exit code: 0 if all required checks pass, 1 otherwise. Warnings do not fail.
set -uo pipefail

SERVE=0
[ "${1:-}" = "--serve" ] && SERVE=1

PY="${PYTHON:-python3}"
OK=0; FAIL=0; WARN=0
ok()   { echo "  [ok]   $*"; OK=$((OK+1)); }
warn() { echo "  [warn] $*"; WARN=$((WARN+1)); }
fail() { echo "  [FAIL] $*"; FAIL=$((FAIL+1)); }

echo "== Python =="
if command -v "$PY" >/dev/null 2>&1; then
  ver="$("$PY" -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null)"
  if "$PY" -c 'import sys;raise SystemExit(0 if sys.version_info[:2]>=(3,10) else 1)' 2>/dev/null; then
    ok "python $ver (>= 3.10)"
  else
    fail "python $ver is too old; xaipool-li needs >= 3.10"
  fi
else
  fail "python3 not found (set PYTHON=/path/to/python)"
fi

echo "== pip / venv =="
"$PY" -m pip --version >/dev/null 2>&1 && ok "pip present" || warn "pip not found for $PY"
"$PY" -m venv --help  >/dev/null 2>&1 && ok "venv module present" || warn "venv module not found (apt install python3-venv)"

echo "== CUDA (real probe) =="
# Prefer xaipool_li's real probe if the package is importable; else nvidia-smi.
if "$PY" - <<'PY' 2>/dev/null
import importlib.util, sys
sys.exit(0 if importlib.util.find_spec("xaipool_li") else 1)
PY
then
  dev="$("$PY" -c 'import xaipool_li;print(xaipool_li.dispositivo())' 2>/dev/null)"
  [ "$dev" = "cuda" ] && ok "xaipool_li.dispositivo() -> cuda (GPU usable)" \
                      || warn "xaipool_li.dispositivo() -> ${dev:-?} (CPU fallback; fine if intended)"
elif command -v nvidia-smi >/dev/null 2>&1; then
  if nvidia-smi >/dev/null 2>&1; then
    ok "nvidia-smi sees a GPU ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1))"
    warn "install xaipool_li to confirm the torch build has this card's kernels (real probe)"
  else
    warn "nvidia-smi present but no GPU visible — CPU-only path"
  fi
else
  warn "no nvidia-smi and xaipool_li not installed — assuming CPU-only"
fi

echo "== HF cache disk (HF_HOME) =="
HF="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF" 2>/dev/null || true
if [ -d "$HF" ]; then
  avail="$(df -Pm "$HF" 2>/dev/null | awk 'NR==2{print $4}')"
  if [ -n "$avail" ] && [ "$avail" -ge 10000 ]; then
    ok "HF_HOME=$HF has ${avail} MiB free"
  else
    warn "HF_HOME=$HF has only ${avail:-?} MiB free (weights can be several GB; point HF_HOME at a large disk)"
  fi
fi

if [ "$SERVE" = 1 ]; then
  echo "== Serving (vLLM) =="
  "$PY" -c 'import vllm' 2>/dev/null && ok "vllm importable" \
      || warn "vllm not installed in this interpreter (needed only on the serving host)"
  "$PY" -c 'import huggingface_hub' 2>/dev/null && ok "huggingface_hub importable" \
      || warn "huggingface_hub not installed (needed to download the weights)"
fi

echo
echo "Summary: $OK ok, $WARN warnings, $FAIL failures."
[ "$FAIL" -eq 0 ] || { echo "Prerequisites NOT satisfied."; exit 1; }
echo "Prerequisites satisfied."
