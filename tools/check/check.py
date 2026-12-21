#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
"""Display the local models that xpool-li can serve.

It is the CLI face of **`xaipool_li.modelli_disponibili()`**: it calls that method
(the single data source: the component's catalog) and prints its result as a readable
table or, with `--json`, as JSON.

It must be run where `xaipool_li` is importable — the venv of a service that installs
it editable. The `check.sh` / `check.ps1` wrappers pick that Python on their own.

    python tools/check/check.py                     # the table, all stages
    python tools/check/check.py --solo-caricabili   # only those installable here
    python tools/check/check.py --config app.json   # with the model configured by the app
    python tools/check/check.py --json              # for a script / a /health
"""

from __future__ import annotations

import argparse
import json
import sys


def _carica_config(percorso: str) -> dict:
    """Reads a host-app config.json and keeps its string keys (VLM_MODEL, TOX_MODEL,
    …): this way `modello` reflects what the app configures. Missing or unreadable
    file: a warning on stderr, and it proceeds with the defaults."""
    if not percorso:
        return {}
    try:
        with open(percorso, encoding="utf-8") as f:
            dati = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"warning: cannot read {percorso} ({e}); using the defaults", file=sys.stderr)
        return {}
    if not isinstance(dati, dict):
        return {}
    return {k: v for k, v in dati.items() if isinstance(v, str)}


def _tabella(righe: list[dict]) -> str:
    """A table with aligned columns, with the details (source, dependencies, notes) below."""
    if not righe:
        return "(no models)"
    colonne = [
        ("stadio", "stage"),
        ("trasporto", "transport"),
        ("modello", "model"),
        ("device", "device"),
        ("caricabile", "loadable"),
        ("nel_pool", "in pool"),
    ]

    def cella(r: dict, chiave: str) -> str:
        v = r.get(chiave, "")
        if isinstance(v, bool):
            return "yes" if v else "no"
        if chiave == "modello" and not str(v).strip():
            # remote (http) entries: the model name is decided by the server/app
            return "(set by server)"
        return str(v)

    larghezze = {
        chiave: max(len(intest), *(len(cella(r, chiave)) for r in righe))
        for chiave, intest in colonne
    }
    intestazione = "  ".join(intest.ljust(larghezze[chiave])
                             for chiave, intest in colonne)
    separatore = "  ".join("-" * larghezze[chiave] for chiave, _ in colonne)
    fuori = [intestazione, separatore]
    for r in righe:
        fuori.append("  ".join(cella(r, chiave).ljust(larghezze[chiave])
                               for chiave, _ in colonne))
    fuori.append("")
    for r in righe:
        dip = ", ".join(r.get("dipendenze", [])) or "—"
        linea = f"· {r['stadio']}: {r.get('descrizione', '')}  [deps: {dip}]"
        if r.get("note"):
            linea += f"  — {r['note']}"
        fuori.append(linea)
        fuori.append(f"    source: {r.get('fonte', '—')}")
    return "\n".join(fuori)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Show the models xpool-li can serve — local in-process "
                    "(nb/tox/yolo/vlm) and, when their endpoint is configured, "
                    "remote over HTTP (vlm-remoto/llm) — via "
                    "xaipool_li.modelli_disponibili().")
    parser.add_argument(
        "--json", action="store_true",
        help="print the raw list as JSON instead of the table")
    parser.add_argument(
        "--solo-caricabili", action="store_true",
        help="only the entries that would really start here: an in-process stage "
             "whose dependencies are importable (tries the import, does not load "
             "the weights), or an http entry whose endpoint is configured")
    parser.add_argument(
        "--config", metavar="FILE",
        help="a config.json: 'model' reflects VLM_MODEL/TOX_MODEL/… if set, and the "
             "remote http entries (vlm-remoto/llm) appear when their endpoint "
             "(VLM_REMOTO_URL/PAAI_LLM_CHAT_URL) is present")
    args = parser.parse_args(argv)

    try:
        from xaipool_li import modelli_disponibili
    except ImportError as e:
        print(f"error: cannot import xaipool_li ({e}).\n"
              "Run from the venv of an app that has the package installed (editable). "
              "The check.sh/.ps1 wrappers pick a Python that has it on their own.",
              file=sys.stderr)
        return 2

    config = _carica_config(args.config)
    righe = modelli_disponibili(config=config,
                                solo_caricabili=args.solo_caricabili)

    if args.json:
        print(json.dumps(righe, ensure_ascii=False, indent=2))
    else:
        print(_tabella(righe))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
