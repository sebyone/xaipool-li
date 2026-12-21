#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
# check: shows the local models that xpool-li can serve, by calling
# xaipool_li.modelli_disponibili(). The method lives in the editable package: this
# wrapper picks a Python that has it — the venvs of the services that install
# xpool-li (aiasm, aiask) — and passes the arguments through.
#
# Usage:  tools/check/check.sh [--json] [--solo-caricabili] [--config FILE]
set -euo pipefail

QUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$QUI/../.." && pwd)"         # xpool-li/tools/check -> repo root
# If this repo is checked out beside the Pertineo services, their venvs (which
# install xpool-li) are one level up from the repo root; otherwise this is unused
# and the system Python fallback below is picked.
AFFIANCO="$(cd "$ROOT/.." && pwd)"

# -- Python with xaipool_li: a venv that has the package (a service that installs
#    xpool-li, e.g. aiasm/aiask when this repo sits beside them), then system.
#    The real import is tried: an interpreter that doesn't have it is discarded.
ha_xaipool() { "$1" -c "import xaipool_li" >/dev/null 2>&1; }

PY=""
for cand in \
  "$AFFIANCO/aiasm/.venv/bin/python" "$AFFIANCO/aiasm/.venv/Scripts/python.exe" \
  "$AFFIANCO/aiask/.venv/bin/python" "$AFFIANCO/aiask/.venv/Scripts/python.exe" \
  "python3.12" "python3" "python"; do
  if { [ -x "$cand" ] || command -v "$cand" >/dev/null 2>&1; } && ha_xaipool "$cand"; then
    PY="$cand"; break
  fi
done

if [ -z "$PY" ]; then
  echo "check: no Python with 'xaipool_li' found." >&2
  echo "  Install the package in a service venv (e.g. aiasm/.venv:" >&2
  echo "  cd aiasm && ./.venv/bin/pip install -e ..) or activate that venv." >&2
  exit 1
fi

exec "$PY" "$QUI/check.py" "$@"
