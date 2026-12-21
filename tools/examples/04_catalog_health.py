#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
"""Example 04 — the model catalog as data (for /health and config UIs).

`modelli_disponibili()` lists the models xaipool-li can serve — local (in-process)
and, when their endpoint is configured, remote (http) — WITHOUT loading torch. This
is what a health endpoint or a diagnostics UI would return. Also shows the real
device probe. Runs on the core alone (no extras).

Run:  python tools/examples/04_catalog_health.py
"""

from __future__ import annotations

import json
import sys

from xaipool_li import dispositivo, modelli_disponibili, modello_per


def main() -> int:
    print("device (real probe):", dispositivo())
    print("torch loaded by this call?", "torch" in sys.modules)   # expect False

    print("\n-- local in-process stages (no config) --")
    for m in modelli_disponibili():
        print(f"  {m['stadio']:5} transport={m['trasporto']:10} device={m['device']:14} "
              f"loadable={m['caricabile']}")

    print("\n-- with remote endpoints configured --")
    cfg = {
        "VLM_REMOTO_URL": "http://gpu-host:8002/v1",
        "PAAI_LLM_CHAT_URL": "http://gpu-host:8001/v1",
        "LGX_LLM_MODEL": "qwen3",
    }
    for m in modelli_disponibili(config=cfg):
        print(f"  {m['stadio']:11} transport={m['trasporto']:10} "
              f"model={(m['modello'] or '(set by server)'):28} loadable={m['caricabile']}")

    print("\n-- one model's full row (as JSON) --")
    info = modello_per("llm")
    print(json.dumps({k: getattr(info, k) for k in (
        "stadio", "descrizione", "trasporto", "device",
        "chiave_config", "chiave_endpoint")}, indent=2, ensure_ascii=False))

    print("\n-- what would really start here (solo_caricabili) --")
    print("  ", [m["stadio"] for m in modelli_disponibili(config=cfg, solo_caricabili=True)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
