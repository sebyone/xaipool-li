<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# xpool-li — serve many AI models behind one in-process interface

**xpool-li serves several AI models through one package interface, with an
in-process pattern.** Its core runs models **inside your process**, on the
machine's GPU/CPU: the code that loads the weights, and the `ModelPool` that lends
model instances to the request threads — the models **never leave the process**.
Around that it reaches models **served by other hosts over HTTP**, so the
application talks to every model — local or remote — through **one consistent,
OpenAI-shaped interface**, with no HTTP of its own in the local path.

Out of the box it provides a composable **text+image moderation cascade** — `nb`
(Naive Bayes), `tox` (toxicity, XLM-R), `yolo` (detection + NudeNet + OpenCV),
`vlm` (local SmolVLM) — a **constrained-decoding LLM client** (`LLMHandler`) to
remote chat backends, and **`InProcessAI`**, a real
`chat.completions.create(model=…, messages=…)` surface served from the pool. You
compose these into **logical analysis/transformation pipelines**, and scale each
model by **configuration** (its worker count) without changing the pipeline code.

> Import package: `xaipool_li`. Distribution: `xpool-li` (PyPI). License:
> **MPL-2.0**. Developed by Sebyone S.r.l. (developers@sebyone.it). This is a
> standalone extraction of the `xaipool-li` component used by the Pertineo agents.

## Features

| Feature | What it gives you |
|---|---|
| **One in-process interface** | A real OpenAI shape (`chat.completions.create`) served *inside the process* — no socket, no serialization — over every model (`InProcessAI`). |
| **Local + remote, same contract** | In-process models on the GPU/CPU **and** models on remote hosts (vLLM/OpenAI, AI-pool, ollama) reached over HTTP, behind one synchronous call. |
| **Pool-based concurrency** | `ModelPool` lends N instances per model to threads; the queue is the concurrency limiter. N instances = N simultaneous calls on that model. |
| **Scale by configuration** | A model's concurrency is its `n_workers` — a config value, not code. `copy()` shares the weights, so more workers cost concurrency, not memory. |
| **Bounded backpressure** | When a model is saturated, a call waits briefly or raises `CapacityError`/`PoolExhausted` after its timeout — load is shed cleanly, never buffered unbounded or left hanging. |
| **Moderation cascade** | Ready stages: `nb` (Naive Bayes), `tox` (XLM-R toxicity), `yolo` (YOLO + NudeNet + OpenCV blur), `vlm` (local SmolVLM), composable in any order. |
| **Lightweight LLM client** | `LLMHandler`: constrained-decoding chat (JSON-schema), backends `esterno`/`aipool`/`ollama`, **stdlib only** (no torch, no `aicommons`); external clients injected by the host. |
| **Model catalog as data** | `modelli_disponibili()` lists local and remote-configured models (transport, device, loadable) for `/health` and config UIs — **without loading torch**. |
| **Per-action accounting** | Every call reports `usage` (token counts, real where a tokenizer backs them) and `waited_ms`; the pool tracks wait vs inference time per stage (`pool.stats()`). |
| **Real device probe** | `dispositivo()` returns `cuda` only if a real tensor op succeeds (not just `is_available()`), with a clean CPU fallback. |
| **Lazy, pay-per-use deps** | Importing the package pulls **no** torch; each stage's heavy dependency loads only when that model is used. Install only the extras you need. |
| **Pure-Python packaging** | One universal wheel on PyPI (`xpool-li`), stdlib-only core, `py.typed`. |

## Why it helps — optimize implementations, scale without touching your logic

xpool-li lets you **separate *what* your pipeline does from *how much* it runs in
parallel**. You write the analysis/transformation logic once — a sequence of model
calls, local or remote, through one interface — and then tune throughput by
**configuration**: raise a model's `n_workers` to admit more simultaneous calls,
or point a stage at a remote host, **without editing the pipeline code**. Because
`copy()` shares the weights, scaling a stage costs concurrency, not a second copy
of the model in memory, so you right-size each model independently (a cheap `tox`
at 8 workers, an expensive `vlm` at 1) against the hardware you actually have.

The in-process pattern removes transport cost on the local path (no HTTP, no
buffers to size and drain), while the pool's queue gives you **bounded
backpressure** instead of an unbounded backlog: under load a model either serves,
waits briefly, or says "at capacity" — predictable behaviour you can translate
into a retry or a "busy" response. The same synchronous contract covers remote
models, so moving a stage from local to a remote host (or back) is a configuration
change, not a rewrite. And since every call is measured (time, tokens, the model's
own result), you can see exactly which stage is the bottleneck and scale that one.

For deployments that outgrow a single process, xpool-li defines — but does not yet
implement — a **replication and load-balancing model** across several instances,
with stable interfaces so the application code does not change when you go from one
instance to many. See [§Scaling out](#scaling-out--replication--balancing-design-only).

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
    modelli_disponibili, modello_per,              # model catalog (lightweight: no torch), local + remote (http)
    ModelloInfo, MODELLI,
    InProcessAI, ChatCompletion, CapacityError,    # in-process OpenAI interface (no HTTP)
    LLMHandler, imposta_osservatore,               # lightweight LLM client (no torch): constrained chat
    imposta_provider_llm, reset_call_trace, get_call_trace,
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
its dependency. The **LLM client** `LLMHandler` is instead **lightweight and
standalone** (stdlib only, no `aicommons`): it does constrained decoding without
inheriting torch. Its `esterno`/`aipool` backends get their model clients from a
factory the host injects with `imposta_provider_llm`; `ollama` needs no injection.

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
| `modelli_disponibili`, `modello_per`, `MODELLI`, `ModelloInfo` | `modelli.py` | **catalog** of the models the component can serve — **local and remote (http)** — as data (for a `/health` or a UI). Lightweight: does **not** load torch. `config=` shows the model configured by the app and includes the remote http entries when their endpoint is set; `solo_caricabili=True` filters to what would really start here. The stages *loaded in the pool* at runtime come from `ModelPool.stadi_caricati()` |
| `InProcessAI`, `ChatCompletion`, `CapacityError` | `openai_api.py` | **in-process OpenAI interface** (stdlib only, **no HTTP**): `client.chat.completions.create(model=…, messages=…)` leases a worker from the pool, runs a per-stage adapter, and returns an OpenAI-shaped object. Saturation → `CapacityError` (in-process 429). `usage` carries token counts (real where a tokenizer backs them) and each call reports `waited_ms` |
| `LLMHandler`, `imposta_osservatore`, `imposta_provider_llm`, `reset_call_trace`, `get_call_trace` | `llm.py` | **lightweight, standalone LLM client** (stdlib only, no torch, no aicommons): constrained-decoding chat with SQLite cache, backends `esterno`/`aipool`/`ollama` aligned to the OpenAI shape. Metrics are injected with `imposta_osservatore`; the `esterno`/`aipool` model clients come from the factory injected with `imposta_provider_llm` |

## Install — configurable, per stage

The **core** is standard-library only: the pool, device selection, the detector
class constants, the VLM prompts and the model catalog. Each **model stage** and
the **LLM client** are **optional extras** — install only what you use. From
PyPI, use the distribution name `xpool-li` (import package: `xaipool_li`):

```bash
pip install xpool-li              # core only (stdlib: ModelPool, device, constants, catalog)
pip install "xpool-li[nb]"        # + Naive Bayes text stage (scikit-learn)
pip install "xpool-li[tox]"       # + toxicity (XLM-R / transformers, pulls torch)
pip install "xpool-li[yolo]"      # + YOLO + NudeNet + OpenCV (pulls torch)
pip install "xpool-li[vlm]"       # + SmolVLM (transformers, pulls torch)
pip install "xpool-li[llm]"       # LLMHandler is stdlib-only (empty extra — see below)
pip install "xpool-li[all]"       # every stage + the LLM client
```

From a checkout, replace `xpool-li` with `.` (e.g. `pip install ".[tox]"`).

The `torch`/`tox`/`yolo`/`vlm` extras pull a **CUDA** torch build by default
(`cu126`, kernels for sm_70/Volta and up). For a **CPU-only** install or a
**Blackwell** GPU (sm_100/sm_120, needs CUDA 12.8+ and torch cu128), install
torch yourself **first**, then the extra — see [`tools/install/`](tools/install/).

### The LLM client — standalone, provider injected

`LLMHandler` is **stdlib only**: it no longer depends on `aicommons`. Its two
"external" backends need a chat client — `esterno` an external vLLM/OpenAI model,
`aipool` the async AI pool — and that is the one thing that used to tie the client
to a host library. Now the host **injects a factory** that builds those clients:

```python
import xaipool_li

def provider(kind, **kw):
    # kind: "esterno" | "esterno_vl" | "aipool"
    # return a client with .chat(...)/.modello (external) or .chat(model, msgs, **p)/.status() (aipool)
    ...

xaipool_li.imposta_provider_llm(provider)      # before building an LLMHandler
```

Without a provider, the `esterno`/`aipool` backends raise a clear error, while
**`ollama`** works with no injection (it pulls only the `ollama` package on use).
So the `llm` extra is **empty**; add `ollama` yourself if you use that backend.

In the `pertineo_agentic` monorepo the factory wraps `aicommons`
(`aicommons.modelli`/`aicommons.aipool`) — that is where that code lives, so it is
**not duplicated** here, and the package stays importable without `aicommons`.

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

[`tools/install/`](tools/install/) documents, with a **folder per hardware class**, which model
version runs on which card, the **source** of each weight, and an idempotent
preparation script — so the first start does not download on the hot path. Only
`tools/install/nvidia-volta/` carries the actual scripts (one sub per model); the other
profiles reuse them and document only the torch build constraints that change:

| folder | hardware | note |
|---|---|---|
| [`tools/install/nvidia-volta/`](tools/install/nvidia-volta/) | Tesla V100 (sm_70) | the reference; `prepara.sh` per model |
| [`tools/install/nvidia-rtx/`](tools/install/nvidia-rtx/) | GeForce/RTX workstation (sm_75+) | development; reuses volta's scripts |
| [`tools/install/nvidia-ampere/`](tools/install/nvidia-ampere/) | A100/A30/A40, RTX 30xx (sm_80/sm_86) | bf16, large VRAM |
| [`tools/install/nvidia-blackwell/`](tools/install/nvidia-blackwell/) | B100/B200, RTX 50xx (sm_100/sm_120) | **needs CUDA 12.8+ and torch cu128** |
| [`tools/install/cpu-only/`](tools/install/cpu-only/) | no GPU (CPU x86_64) | `torch…+cpu` build; `nb`/`tox` fast, `yolo`/`vlm` slow |

## Prerequisites (hardware)

The component is meant to run **in-process on the machine's GPU**. It is the only
piece that wants a GPU; it also works on CPU, slower.

| resource | minimum | recommended | note |
|---|---|---|---|
| **GPU** | 1 NVIDIA with **≥ 6–8 GB** VRAM | ≥ 16 GB for more workers per stage or a full-context VLM | the whole cascade (XLM-R ~1.1 GB, YOLO11n ~0.1 GB, NudeNet ~0.1 GB, SmolVLM-500M ~1.5 GB in fp16) fits in **~3 GB at 1 worker/stage** |
| **Compute capability** | the one covered by the chosen torch build | newer = better | a torch build has kernels for some compute capabilities and not others (`cu126` covers sm_70/Volta and up; `cu128`/`cu130` do not). Verify with `dispositivo()`, which does a **real probe** |
| **No GPU** | works on **CPU** | — | `dispositivo()` falls back to `cpu`; the VLM goes from ~1–4 s to much more per image. For real throughput you need the GPU |
| **Disk** | **~5–8 GB** for the HuggingFace models + torch (~2.5 GB) | SSD for loading | weights download on first use into `HF_HOME` |

## Scaling out — replication & balancing (design only)

One `InProcessAI` scales **within** a process: N instances per model, lent by the
pool. When one process is not enough — more GPUs, more throughput, high
availability — you run **several xaipool-li instances** (processes or nodes) and put
a **balancer** in front. xpool-li **defines the model and the interfaces** for this
in [`xaipool_li/scaling.py`](xaipool_li/scaling.py); it does **not** implement them
yet. The contracts are fixed on purpose, so **application code does not change**
when it goes from one instance to many — it keeps calling
`chat.completions.create(model=…, …)`.

The model:

- **`Replica`** — one reachable xaipool-li endpoint (a local process, a remote
  node). It can `create(request)` (serve a call, OpenAI-shaped), list its `models()`,
  and report `health()`. Transport is the replica's concern (in-process, HTTP, …).
- **`ReplicaRegistry`** — the set of known replicas, kept current as instances join
  and leave (config, service discovery, a control plane).
- **`Balancer`** — the front door, with the **same surface** as `InProcessAI`. For
  each call it selects a healthy replica that holds the model and has spare
  capacity, then applies a **`FailoverPolicy`** on error/saturation.
- **`BalancingStrategy`** — chooses *which* replica among the candidates:
  round-robin, least-in-flight, least-latency, weighted, sticky-by-key.
- **`Health` / `ModelCapacity`** — live, per-model spare capacity
  (`instances − in_flight`, from the pool's own stats), so routing targets real
  capacity instead of guessing.

```python
# design-only contracts (methods raise NotImplementedError today)
from xaipool_li import Balancer, Replica, ReplicaRegistry, BalancingStrategy, Request

# Tomorrow an implementation lets the same call fan out across instances:
#   balancer.create(Request(model="tox", messages=[...]))
# with no change to the pipeline that builds the request.
```

Deployment shapes this enables (all later, none implemented here): an in-process
thread balancer over several local pools; a sidecar balancer in front of worker
processes on one box; a service balancing across nodes/GPUs. The **failover** and
**capacity** semantics mirror the single-instance ones (`CapacityError` →
`NoReplicaAvailable`), so behaviour stays predictable at any scale.

## What is not here

To keep the map clean, these run **outside** the local in-process path:

- the **servers** behind the remote models — standing up a vLLM/OpenAI host, an
  AI-pool gateway or an ollama daemon is the host/infra's job; xpool-li only
  **reaches** them (the catalog lists them, `LLMHandler` calls them);
- the **external HTTP clients** for the `esterno`/`aipool` LLM backends — the host
  injects them via `imposta_provider_llm`, which keeps the package stdlib-only;
- an actual **replication/balancing implementation** — the interfaces are defined
  (see [§Scaling out](#scaling-out--replication--balancing-design-only)), the logic
  is not.

(The bundled `LLMHandler` is a client, not a model: it talks to an
external/aipool/ollama endpoint and needs no GPU.)

## References

- [`docs/xaipool-li-overview.md`](docs/xaipool-li-overview.md) — overview (the two transports, the unified interface).
- [`docs/xaipool-li-setup.md`](docs/xaipool-li-setup.md) — setup: container transports, GPU/CPU hardware, configuring each model.
- [`docs/xaipool-li-refs.md`](docs/xaipool-li-refs.md) — reference guide (API, loaders, device) with complete usage examples per implementation.
- [`tools/install/`](tools/install/) — preparing the weights, per hardware and per model.
- [`CHANGELOG.md`](CHANGELOG.md) — version history.

## License

**Mozilla Public License 2.0** — see [`LICENSE`](LICENSE).
