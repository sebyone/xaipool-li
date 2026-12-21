<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# xpool-li — local in-process models

The code that loads weights and runs inference **on the process's GPU/CPU**, and
the `ModelPool` that lends them to the request threads. It is meant for an
application that wants its models **in-process** rather than behind a remote
service: here the models **do not** leave the process.

It provides the in-process stages of a **text+image moderation cascade**, to
compose freely — `nb`, `tox`, `yolo`, `vlm (local)` — plus the pool that runs
them concurrently. It also hosts a **lightweight constrained-decoding LLM
client** (`LLMHandler`). A text-judgment LLM stage or a **remote** VLM speak HTTP
to an external server and stay in the application, not here (see
[§What is not here](#what-is-not-here)).

> Import package: `xaipool_li`. License: **MPL-2.0**. Developed by Sebyone S.r.l.
> (developers@sebyone.it). This is a standalone extraction of the `xaipool-li`
> component used by the Pertineo agents.

## What it exposes

A single package interface (no flat imports):

```python
from xaipool_li import (
    ModelPool, Lease, PoolStats, PoolExhausted,   # concurrency
    dispositivo, cuda_funziona,                    # device (cuda/cpu, with a real probe)
    TARGET_CLASSES, NUDITY_CLASSES,                # detector classes (lightweight constants)
    COHERENCE_PROMPT, COHERENCE_PROMPTS,           # VLM prompts
    RECENSIONE_PROMPT, SAFETY_PROMPT, TESTO_LEGGIBILE_PROMPT,
    carica_nb, carica_tox, carica_yolo,            # loaders (put N instances in the pool)
    carica_vlm_locale, CARICATORI,
    modelli_disponibili, modello_per,              # model catalog (lightweight: no torch)
    ModelloInfo, MODELLI,
    LLMHandler, imposta_osservatore,               # lightweight LLM client (no torch): constrained chat
    reset_call_trace, get_call_trace,
    NaiveBayes, normalize,                          # models (heavy: pull torch/sklearn on use)
    ToxicityClassifier, YoloCV, VLM, DEVICE,
)
```

The package has **two faces**. The **models** (`NaiveBayes`,
`ToxicityClassifier`, `YoloCV`, `VLM`, `normalize`, `DEVICE`) are exposed
**lazily** (PEP 562): importing `xaipool_li` or taking
`ModelPool`/`NUDITY_CLASSES`/`LLMHandler` does **not** load torch; the heavy
dependencies are pulled only when the model is actually used. So a test without
the models can import the package, and an app that skips a stage does not pay for
its dependency. The **LLM client** `LLMHandler` is instead **lightweight** (stdlib
+ `aicommons`): it does constrained decoding without inheriting torch.

| name | file | role |
|---|---|---|
| `ModelPool`, `Lease`, `PoolStats`, `PoolExhausted` | `pool.py` | N instances per stage lent to threads; the queue is the concurrency limiter |
| `dispositivo`, `cuda_funziona` | `dispositivo.py` | `cuda` if a **real probe** succeeds (not just `is_available()`), otherwise `cpu` |
| `NaiveBayes`, `normalize` | `naive_bayes.py` | text classifier (sklearn/TF-IDF); `normalize` also serves any rules |
| `ToxicityClassifier` | `toxicity.py` | multilingual toxicity (XLM-R, transformers) |
| `YoloCV` | `yolo_cv.py` | detection (YOLO) + nudity (NudeNet) + blur (OpenCV) |
| `TARGET_CLASSES`, `NUDITY_CLASSES` | `classi.py` | detector labels, pure constants (no heavy dependency) |
| `VLM`, `DEVICE` | `vlm.py` | local vision (SmolVLM, `AutoModelForVision2Seq`) |
| `*_PROMPT`, `COHERENCE_PROMPTS` | `vlm_prompt.py` | the VLM texts, reusable for an equivalent remote VLM too (no heavy dependency) |
| `carica_*`, `CARICATORI` | `caricatori.py` | build the model and put N instances in the pool (`copy()` shares the weights) |
| `modelli_disponibili`, `modello_per`, `MODELLI`, `ModelloInfo` | `modelli.py` | **catalog** of the local models the component can serve, as data (for a `/health` or a UI). Lightweight: does **not** load torch. `config=` shows the model configured by the app; `solo_caricabili=True` filters to those whose dependencies are importable here. The stages *loaded in the pool* at runtime come from `ModelPool.stadi_caricati()` |
| `LLMHandler`, `imposta_osservatore`, `reset_call_trace`, `get_call_trace` | `llm.py` | **lightweight LLM client** (no torch): constrained-decoding chat with SQLite cache, backends `esterno`/`aipool`/`ollama` aligned to the OpenAI shape. Metrics are injected with `imposta_osservatore` |

## Install — configurable, per stage

The **core** is standard-library only: the pool, device selection, the detector
class constants, the VLM prompts and the model catalog. Each **model stage** and
the **LLM client** are **optional extras** — install only what you use:

```bash
pip install .                 # core only (stdlib: ModelPool, device, constants, catalog)
pip install ".[nb]"           # + Naive Bayes text stage (scikit-learn)
pip install ".[tox]"          # + toxicity (XLM-R / transformers, pulls torch)
pip install ".[yolo]"         # + YOLO + NudeNet + OpenCV (pulls torch)
pip install ".[vlm]"          # + SmolVLM (transformers, pulls torch)
pip install ".[llm]"          # + LLMHandler (pulls aicommons from the monorepo)
pip install ".[all]"          # every stage + the LLM client
```

The `torch`/`tox`/`yolo`/`vlm` extras pull a **CUDA** torch build by default
(`cu126`, kernels for sm_70/Volta and up). For a **CPU-only** install or a
**Blackwell** GPU (sm_100/sm_120, needs CUDA 12.8+ and torch cu128), install
torch yourself **first**, then the extra — see [`server/`](server/).

From there, imports are package-level: `from xaipool_li import ModelPool, carica_nb, …`.

Typical use:

```python
from xaipool_li import ModelPool, carica_nb, carica_tox, carica_yolo, carica_vlm_locale

pool = ModelPool()
carica_nb(config, n_workers, pool)       # puts N instances in the pool
carica_tox(config, n_workers, pool)
carica_yolo(config, n_workers, pool)
# the VLM is arbitrated by the app: local (here) or remote (HTTP, outside the component)
pool.add_model("vlm", carica_vlm_locale(config))

with pool.lease("tox", timeout=5.0) as lease:   # lends a worker, always returns it
    punteggio = lease.model.score(testo)
```

`copy()` in the loaders **shares the weights**: N workers per stage cost
concurrency, not model memory.

## Configuration

The loaders receive a `configuration: dict` passed by the application (the weight
paths and the parameters of each stage); the component does not read the
environment. The [`tools/`](tools/) folder carries a configuration example for a
local run on a GPU workstation. `HF_HOME` (the HuggingFace weight cache) should
point at a large disk, in the environment of the process that loads the models.

**The LLM client** reads `PAAI_LLM_CHAT_*` / `PAAI_LLM_VL_*` (external backend)
or `LGX_AIPOOL_URL` (aipool) / `LGX_OLLAMA_*` (ollama) and picks the backend with
`backend_attivo()`; see `llm.py` and [`docs/xaipool-li-refs.md`](docs/xaipool-li-refs.md).

### Preparing the weights, per hardware

[`server/`](server/) documents, with a **folder per hardware class**, which model
version runs on which card, the **source** of each weight, and an idempotent
preparation script — so the first start does not download on the hot path. Only
`server/nvidia-volta/` carries the actual scripts (one sub per model); the other
profiles reuse them and document only the torch build constraints that change:

| folder | hardware | note |
|---|---|---|
| [`server/nvidia-volta/`](server/nvidia-volta/) | Tesla V100 (sm_70) | the reference; `prepara.sh` per model |
| [`server/nvidia-rtx/`](server/nvidia-rtx/) | GeForce/RTX workstation (sm_75+) | development; reuses volta's scripts |
| [`server/nvidia-ampere/`](server/nvidia-ampere/) | A100/A30/A40, RTX 30xx (sm_80/sm_86) | bf16, large VRAM |
| [`server/nvidia-blackwell/`](server/nvidia-blackwell/) | B100/B200, RTX 50xx (sm_100/sm_120) | **needs CUDA 12.8+ and torch cu128** |
| [`server/cpu-only/`](server/cpu-only/) | no GPU (CPU x86_64) | `torch…+cpu` build; `nb`/`tox` fast, `yolo`/`vlm` slow |

## Prerequisites (hardware)

The component is meant to run **in-process on the machine's GPU**. It is the only
piece that wants a GPU; it also works on CPU, slower.

| resource | minimum | recommended | note |
|---|---|---|---|
| **GPU** | 1 NVIDIA with **≥ 6–8 GB** VRAM | ≥ 16 GB for more workers per stage or a full-context VLM | the whole cascade (XLM-R ~1.1 GB, YOLO11n ~0.1 GB, NudeNet ~0.1 GB, SmolVLM-500M ~1.5 GB in fp16) fits in **~3 GB at 1 worker/stage** |
| **Compute capability** | the one covered by the chosen torch build | newer = better | a torch build has kernels for some compute capabilities and not others (`cu126` covers sm_70/Volta and up; `cu128`/`cu130` do not). Verify with `dispositivo()`, which does a **real probe** |
| **No GPU** | works on **CPU** | — | `dispositivo()` falls back to `cpu`; the VLM goes from ~1–4 s to much more per image. For real throughput you need the GPU |
| **Disk** | **~5–8 GB** for the HuggingFace models + torch (~2.5 GB) | SSD for loading | weights download on first use into `HF_HOME` |

## What is not here

To keep the map clean, these are **not** local models and live in the
application (they are HTTP clients to external servers):

- a text-**judgment** LLM stage (e.g. a chat model talking HTTP to a server);
- a **remote VLM**: this component gives only the **local** branch (`carica_vlm_locale`);
- any HTTP client to remote chat/vision/embeddings/reranking models.

(The bundled `LLMHandler` is a client, not a model: it talks to an external/aipool/ollama
endpoint and needs no GPU.)

## References

- [`docs/xaipool-li-overview.md`](docs/xaipool-li-overview.md) — overview.
- [`docs/xaipool-li-refs.md`](docs/xaipool-li-refs.md) — reference guide (API, loaders, device, the served models).
- [`server/`](server/) — preparing the weights, per hardware and per model.
- [`CHANGELOG.md`](CHANGELOG.md) — version history.

## License

**Mozilla Public License 2.0** — see [`LICENSE`](LICENSE).
