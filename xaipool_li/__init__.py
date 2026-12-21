# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

"""xaipool-li — the local in-process models, behind a package interface.

The code that loads weights and runs inference **on the process's GPU/CPU** (the
ai-asm moderation cascade: Naive Bayes, XLM-R, YOLO+NudeNet, SmolVLM) and the
`ModelPool` that lends them to the threads. It is the local counterpart of the
remote AI pool (`aicommons.aipool`): here the models never leave the process's
network.

A single interface, so consumers do `from xaipool_li import X` instead of
importing the individual modules (no flat imports):

- **concurrency**: `ModelPool`, `Lease`, `PoolStats`, `PoolExhausted`
- **device**: `dispositivo`, `cuda_funziona`
- **detector classes** (light constants): `TARGET_CLASSES`, `NUDITY_CLASSES`
- **VLM prompts** (shared local/remote, no heavy dependency):
  `COHERENCE_PROMPT`, `COHERENCE_PROMPTS`, `RECENSIONE_PROMPT`, `SAFETY_PROMPT`,
  `TESTO_LEGGIBILE_PROMPT`
- **loaders**: `carica_nb`, `carica_tox`, `carica_yolo`, `carica_vlm_locale`,
  `CARICATORI`
- **catalog** (light introspection, no torch): `modelli_disponibili`,
  `modello_per`, `ModelloInfo`, `MODELLI`
- **in-process OpenAI interface** (light: stdlib only — an OpenAI-shaped
  `chat.completions.create(...)` served from the pool, no HTTP): `InProcessAI`,
  `ChatCompletion`, `ADATTATORI`, `OpenAIAPIError`, `ModelNotFound`, `CapacityError`
- **LLM client** (light: **stdlib only**, no torch and **no aicommons** — it is the
  constrained-decoding chat client of ai-ask, with cache and the three backends
  esterno/aipool/ollama): `LLMHandler`, `imposta_osservatore`, `imposta_provider_llm`,
  `reset_call_trace`, `get_call_trace`, `backend_attivo`
- **models** (heavy: they pull in torch/transformers/sklearn/ultralytics only when
  you name them): `NaiveBayes`, `normalize`, `ToxicityClassifier`, `YoloCV`,
  `VLM`, `DEVICE`

Both the models and the LLM client are exposed **lazily** (PEP 562
`__getattr__`): importing `xaipool_li` or taking `ModelPool`/`NUDITY_CLASSES`
from it does **not** load torch; the heavy model extras are imported only when the
symbol is actually used. The LLM client is now **standalone**: its `esterno` and
`aipool` backends get their model clients from a factory the host injects with
`imposta_provider_llm` (in the monorepo, a factory over `aicommons`), so the
package no longer depends on `aicommons` at all. `ollama` needs no provider.
"""

from __future__ import annotations

# --- Light symbols: direct import (no heavy dependency). ---------------------
from xaipool_li.pool import ModelPool, Lease, PoolStats, PoolExhausted
from xaipool_li.dispositivo import dispositivo, cuda_funziona
from xaipool_li.classi import TARGET_CLASSES, NUDITY_CLASSES
from xaipool_li.vlm_prompt import (
    COHERENCE_PROMPT, COHERENCE_PROMPTS, RECENSIONE_PROMPT,
    SAFETY_PROMPT, TESTO_LEGGIBILE_PROMPT,
)
from xaipool_li.caricatori import (
    carica_nb, carica_tox, carica_yolo, carica_vlm_locale, CARICATORI,
)
# Model catalog: light introspection (no torch — it only looks up the dependency
# specs), for health-check, diagnostics and configuration UI.
from xaipool_li.modelli import (
    modelli_disponibili, modello_per, ModelloInfo, MODELLI,
)
# In-process OpenAI-shaped interface over the pool (no HTTP). Standard library
# only: adapters touch torch/PIL only via the already-loaded model at call time.
from xaipool_li.openai_api import (
    InProcessAI, ChatCompletion, ADATTATORI,
    OpenAIAPIError, ModelNotFound, CapacityError,
)
# Replication & load-balancing across several instances: DESIGN ONLY (contracts,
# not implemented). Stdlib + typing; importing it pulls nothing heavy.
from xaipool_li.scaling import (
    Replica, ReplicaRegistry, Balancer, BalancingStrategy, FailoverPolicy,
    ReplicaState, ModelCapacity, Health, Request,
    ScalingError, NoReplicaAvailable, ReplicaUnreachable,
)
# --- Optional symbols: exposed lazily (loaded on first use only). ------------
# The heavy models load torch/sklearn/... on use. The LLM client is stdlib-only
# (no aicommons): its clients come from the injected provider. Keeping the models
# lazy lets the core import without any heavy extra installed.
# Map: public name -> (package module, attribute in the module).
_PIGRI = {
    "NaiveBayes": ("naive_bayes", "NaiveBayes"),
    "normalize": ("naive_bayes", "normalize"),
    "ToxicityClassifier": ("toxicity", "ToxicityClassifier"),
    "YoloCV": ("yolo_cv", "YoloCV"),
    "VLM": ("vlm", "VLM"),
    "DEVICE": ("vlm", "DEVICE"),
    # LLM client (stdlib-only; its model clients come from the injected provider,
    # `ollama` is pulled only by LLMHandler's ollama branch).
    "LLMHandler": ("llm", "LLMHandler"),
    "imposta_osservatore": ("llm", "imposta_osservatore"),
    "imposta_provider_llm": ("llm", "imposta_provider_llm"),
    "reset_call_trace": ("llm", "reset_call_trace"),
    "get_call_trace": ("llm", "get_call_trace"),
    "backend_attivo": ("llm", "backend_attivo"),
}


def __getattr__(nome: str):
    """PEP 562: resolves the optional symbols on first access, importing their
    module only then. An unknown name stays a normal AttributeError."""
    try:
        modulo, attributo = _PIGRI[nome]
    except KeyError:
        raise AttributeError(f"module 'xaipool_li' has no attribute {nome!r}") from None
    import importlib
    valore = getattr(importlib.import_module(f"xaipool_li.{modulo}"), attributo)
    globals()[nome] = valore          # memoize: the second access is direct
    return valore


def __dir__():
    return sorted(set(globals()) | set(_PIGRI))


__all__ = [
    "ModelPool", "Lease", "PoolStats", "PoolExhausted",
    "dispositivo", "cuda_funziona",
    "TARGET_CLASSES", "NUDITY_CLASSES",
    "COHERENCE_PROMPT", "COHERENCE_PROMPTS", "RECENSIONE_PROMPT",
    "SAFETY_PROMPT", "TESTO_LEGGIBILE_PROMPT",
    "carica_nb", "carica_tox", "carica_yolo", "carica_vlm_locale", "CARICATORI",
    "modelli_disponibili", "modello_per", "ModelloInfo", "MODELLI",
    "InProcessAI", "ChatCompletion", "ADATTATORI",
    "OpenAIAPIError", "ModelNotFound", "CapacityError",
    "Replica", "ReplicaRegistry", "Balancer", "BalancingStrategy", "FailoverPolicy",
    "ReplicaState", "ModelCapacity", "Health", "Request",
    "ScalingError", "NoReplicaAvailable", "ReplicaUnreachable",
    "LLMHandler", "imposta_osservatore", "imposta_provider_llm",
    "reset_call_trace", "get_call_trace", "backend_attivo",
    "NaiveBayes", "normalize", "ToxicityClassifier", "YoloCV", "VLM", "DEVICE",
]
