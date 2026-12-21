# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

"""The catalog of the models that xaipool-li knows how to serve — **light**
introspection (no torch).

"Which models are there" is a question that must not cost the loading of the
weights: health-check, diagnostics, configuration UI. Here the catalog is static
data (`MODELLI`), aligned with the authoritative table in `docs/xaipool-li-refs.md`
("The models served"): importing this module does **not** pull in sklearn/torch/
transformers/ultralytics, consistent with the package's lazy exposure.

**Two transports, one catalog.** A model xaipool-li serves is either:

- **in-process** (`trasporto="in-process"`): weights loaded in this process, run on
  the machine's GPU/CPU and lent through the `ModelPool` — the cascade stages
  `nb`/`tox`/`yolo`/`vlm`;
- **remote over HTTP** (`trasporto="http"`): the model runs on another host (vLLM /
  an AI-pool gateway / ollama) and xaipool-li reaches it with an HTTP/httpx client in
  an OpenAI-shaped exchange — the external chat LLM (`LLMHandler`) and the optional
  **remote** VLM. These are *logical* entries: they carry no Python weight dependency,
  so the catalog lists them only when the app's `configuration` actually points at an
  endpoint (otherwise a diagnostics UI would advertise a model that is not wired up).

So the same `modelli_disponibili()` call reports both the models served **locally on
this hardware** and those served by **remote hosts**, each tagged with its transport.

Two readings of "available", both served:

- **declared** (default): the models the component *knows* how to serve, with their
  metadata. `modelli_disponibili()` with no arguments gives the in-process stages;
  pass `config=...` to include the HTTP entries that the configuration wires up;
- **effective** (`solo_caricabili=True`): only those that would really start here —
  for an in-process stage, its Python dependencies are importable (the check only
  tries the `import`, it does not load weights nor touch the GPU); for an HTTP entry,
  its endpoint is configured. Useful for a health-check.

Note: this is the catalog *of the component*. Which stages are actually **loaded in
the pool** at runtime is told by the `ModelPool` (`stadi_caricati()`): they are
different things: a stage can be in the catalog and not in the pool (the service
skipped it), while the reverse does not happen — the pool is populated by the
loaders here.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelloInfo:
    """A row of the catalog: what a model is and what it needs, without loading
    it. `modello` is the component's default; the app can configure a different
    one (e.g. `VLM_MODEL`), and `modelli_disponibili(config=...)` reflects it."""

    stadio: str                       # the stage/logical name: nb|tox|yolo|vlm|vlm-remoto|llm
    descrizione: str                  # what it does, in brief
    modello: str                      # the component's default model/weights (or model name)
    fonte: str                        # where the weights come from (URL or method)
    device: str                       # where it runs: "cpu" | "gpu-se-usabile" | "remoto"
    dipendenze: tuple[str, ...]       # the Python packages the loader imports (empty for http)
    trasporto: str = "in-process"     # "in-process" (ModelPool) | "http" (remote host)
    nel_pool: bool = True             # whether `CARICATORI`/pool adds it (not the vlm: separate)
    chiave_config: str = ""           # the config key that changes its model name
    chiave_endpoint: str = ""         # for trasporto="http": the config key that holds the URL
    note: str = ""


# The catalog, aligned with docs/xaipool-li-refs.md § "The models served". The
# default model names repeat the constants of the heavy modules (toxicity.DEFAULT_MODEL,
# the VLM default): we keep them here as strings so as NOT to import those modules
# (and their torch) just to list. If a default changes there, update it here.
MODELLI: tuple[ModelloInfo, ...] = (
    ModelloInfo(
        stadio="nb",
        descrizione="TF-IDF + Multinomial Naive Bayes text classifier",
        modello="trained in place (no weights downloaded)",
        fonte="dataset provided by the app (no download)",
        device="cpu",
        dipendenze=("sklearn",),
        chiave_config="NB_PATH",
    ),
    ModelloInfo(
        stadio="tox",
        descrizione="multilingual toxicity (XLM-RoBERTa large)",
        modello="textdetox/xlmr-large-toxicity-classifier",
        fonte="https://huggingface.co/textdetox/xlmr-large-toxicity-classifier",
        device="cpu",
        dipendenze=("torch", "transformers"),
        chiave_config="TOX_MODEL",
    ),
    ModelloInfo(
        stadio="yolo",
        descrizione="person/vehicle detection (YOLO11n) + nudity (NudeNet)",
        modello="yolo11n.pt + NudeDetector",
        fonte="github.com/ultralytics/assets · github.com/notAI-tech/NudeNet",
        device="gpu-se-usabile",
        dipendenze=("ultralytics", "nudenet", "cv2"),
        chiave_config="YOLO_PATH",
    ),
    ModelloInfo(
        stadio="vlm",
        descrizione="local vision (SmolVLM-Instruct)",
        modello="HuggingFaceTB/SmolVLM-256M-Instruct",
        fonte="https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct",
        device="gpu-se-usabile",
        dipendenze=("torch", "transformers"),
        trasporto="in-process",
        nel_pool=False,            # loading (local vs remote) is arbitrated by the app
        chiave_config="VLM_MODEL",
        note="the app can configure a different one (e.g. SmolVLM-500M) via VLM_MODEL",
    ),
    # --- remote (HTTP) logical entries ------------------------------------------
    # Served by another host, reached over HTTP/httpx in an OpenAI-shaped exchange.
    # They carry no Python weight dependency; they are listed only when the app's
    # configuration points at an endpoint (see modelli_disponibili). device="remoto".
    ModelloInfo(
        stadio="vlm-remoto",
        descrizione="remote vision over HTTP (e.g. Qwen3-VL on vLLM)",
        modello="",                # the remote server decides; the app may pin it via VLM_REMOTO_MODEL
        fonte="remote vLLM/OpenAI-compatible endpoint",
        device="remoto",
        dipendenze=(),             # no in-process weights: an HTTP client is enough
        trasporto="http",
        nel_pool=False,            # arbitrated by the app, not added by CARICATORI
        chiave_config="VLM_REMOTO_MODEL",
        chiave_endpoint="VLM_REMOTO_URL",
        note="alternative to the local vlm: same VLM prompts, served by a remote host",
    ),
    ModelloInfo(
        stadio="llm",
        descrizione="external chat LLM (constrained decoding), OpenAI-shaped",
        modello="",                # chosen by the app / the remote server (LGX_LLM_* )
        fonte="remote vLLM/OpenAI endpoint, AI-pool gateway, or local ollama",
        device="remoto",
        dipendenze=(),             # LLMHandler is stdlib-only; clients come from the injected provider
        trasporto="http",
        nel_pool=False,            # LLMHandler is a separate client, not a pool stage
        chiave_config="LGX_LLM_MODEL",
        chiave_endpoint="PAAI_LLM_CHAT_URL",
        note="backends esterno/aipool/ollama; see LLMHandler and xaipool-li-refs.md",
    ),
)

# Index by stage, handy for `modello_per`.
_PER_STADIO = {m.stadio: m for m in MODELLI}


def _importabile(pacchetto: str) -> bool:
    """Is the Python package importable here (dependency present)? Does not import
    it: only looks up the spec, so it does not pay for torch nor load anything."""
    try:
        return importlib.util.find_spec(pacchetto) is not None
    except (ImportError, ValueError):
        return False


def _endpoint_configurato(info: ModelloInfo, config: dict) -> bool:
    """For an http entry: is its endpoint URL set in the configuration?"""
    if not info.chiave_endpoint:
        return False
    return bool(str(config.get(info.chiave_endpoint) or "").strip())


def _caricabile(info: ModelloInfo, config: dict) -> bool:
    """Would this model really start here?

    - in-process: all its Python dependencies are importable on this machine;
    - http: its endpoint URL is configured (the remote host is reachable in principle;
      a deep probe is the app's job, not the catalog's)."""
    if info.trasporto == "http":
        return _endpoint_configurato(info, config)
    return all(_importabile(p) for p in info.dipendenze)


def modelli_disponibili(*, config: dict | None = None,
                        solo_caricabili: bool = False) -> list[dict]:
    """The list of the models that xaipool-li knows how to serve — local
    (in-process) and remote (HTTP) — as simple dicts (serializable for a /health or
    a JSON response).

    - `config`: if given, for each entry the `modello` field reflects the corresponding
      config key (`VLM_MODEL`, `TOX_MODEL`, …) when it is set, so the list shows the
      model *actually configured* by the app, not just the component's default. It is
      also what wires up the **remote (http) entries**: those are included only when
      their endpoint key (`VLM_REMOTO_URL`, `PAAI_LLM_CHAT_URL`) is present, so a
      no-argument call returns just the in-process cascade stages.
    - `solo_caricabili`: if True, keeps only the entries that would really start here —
      an in-process stage whose Python dependencies are importable (health "what would
      really start"; it only tries the import, no weights, no GPU), or an http entry
      whose endpoint is configured.

    Each element: `stadio`, `descrizione`, `modello`, `fonte`, `device`,
    `dipendenze` (list), `trasporto` ("in-process"|"http"), `nel_pool`,
    `chiave_config`, `chiave_endpoint`, `caricabile` (bool), `note`. Does not raise.
    """
    config = config or {}
    fuori: list[dict] = []
    for info in MODELLI:
        # An http entry with no endpoint configured is not "known to be served" here:
        # skip it unless the configuration wires it up.
        if info.trasporto == "http" and not _endpoint_configurato(info, config):
            continue
        caricabile = _caricabile(info, config)
        if solo_caricabili and not caricabile:
            continue
        modello = info.modello
        if info.chiave_config:
            scelto = str(config.get(info.chiave_config) or "").strip()
            if scelto:
                modello = scelto
        fuori.append({
            "stadio": info.stadio,
            "descrizione": info.descrizione,
            "modello": modello,
            "fonte": info.fonte,
            "device": info.device,
            "dipendenze": list(info.dipendenze),
            "trasporto": info.trasporto,
            "nel_pool": info.nel_pool,
            "chiave_config": info.chiave_config,
            "chiave_endpoint": info.chiave_endpoint,
            "caricabile": caricabile,
            "note": info.note,
        })
    return fuori


def modello_per(stadio: str) -> ModelloInfo | None:
    """The catalog row of a model by name — the in-process stages
    (`nb`/`tox`/`yolo`/`vlm`) or the http entries (`vlm-remoto`/`llm`) — or None."""
    return _PER_STADIO.get(stadio)
