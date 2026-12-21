# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

"""The catalog of the local models that xaipool-li knows how to serve — **light**
introspection (no torch).

"Which models are there" is a question that must not cost the loading of the
weights: health-check, diagnostics, configuration UI. Here the catalog is static
data (`MODELLI`), aligned with the authoritative table in `docs/xaipool-li-refs.md`
("The models served"): importing this module does **not** pull in sklearn/torch/
transformers/ultralytics, consistent with the package's lazy exposure.

Two readings of "available", both served:

- **declared** (default): the models the component *knows* how to load, with their
  metadata. `modelli_disponibili()` with no arguments;
- **effective**: only those whose Python dependencies are importable *here and now*
  (`solo_caricabili=True`): useful for a health-check that wants to know what would
  really start on this machine. The check only tries the `import` of the packages, it
  does not load weights nor touch the GPU.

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
    """A row of the catalog: what a stage is and what it needs, without loading
    it. `modello` is the component's default; the app can configure a different
    one (e.g. `VLM_MODEL`), and `modelli_disponibili(config=...)` reflects it."""

    stadio: str                       # the stage name in the pool: nb|tox|yolo|vlm
    descrizione: str                  # what it does, in brief
    modello: str                      # the component's default model/weights
    fonte: str                        # where the weights come from (URL or method)
    device: str                       # where it runs: "cpu" | "gpu-se-usabile"
    dipendenze: tuple[str, ...]       # the Python packages the loader imports
    nel_pool: bool = True             # whether `CARICATORI`/pool adds it (not the vlm: separate)
    chiave_config: str = ""           # the config key that changes its model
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
        nel_pool=False,            # loading (local vs remote) is arbitrated by the app
        chiave_config="VLM_MODEL",
        note="the app can configure a different one (e.g. SmolVLM-500M) via VLM_MODEL",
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


def _caricabile(info: ModelloInfo) -> bool:
    """Are all the stage's dependencies importable on this machine?"""
    return all(_importabile(p) for p in info.dipendenze)


def modelli_disponibili(*, config: dict | None = None,
                        solo_caricabili: bool = False) -> list[dict]:
    """The list of the local models that xaipool-li knows how to serve, as simple
    dicts (serializable for a /health or a JSON response).

    - `config`: if given, for each stage the `modello` field reflects the
      corresponding config key (`VLM_MODEL`, `TOX_MODEL`, …) when it is set; this way
      the list shows the model *actually configured* by the app, not just the
      component's default.
    - `solo_caricabili`: if True, keeps only the stages whose Python dependencies are
      importable here and now (health "what would really start"). Does not load weights
      nor touch the GPU — it only tries the import of the packages.

    Each element: `stadio`, `descrizione`, `modello`, `fonte`, `device`,
    `dipendenze` (list), `nel_pool`, `chiave_config`, `caricabile` (bool), `note`.
    Does not raise.
    """
    config = config or {}
    fuori: list[dict] = []
    for info in MODELLI:
        caricabile = _caricabile(info)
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
            "nel_pool": info.nel_pool,
            "chiave_config": info.chiave_config,
            "caricabile": caricabile,
            "note": info.note,
        })
    return fuori


def modello_per(stadio: str) -> ModelloInfo | None:
    """The catalog row of a stage (`nb`/`tox`/`yolo`/`vlm`), or None."""
    return _PER_STADIO.get(stadio)
