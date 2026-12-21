<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# xaipool-li — reference guide

Usage reference for the `xaipool_li` package, with **complete examples per
implementation**. For what the component is see
[`xaipool-li-overview.md`](xaipool-li-overview.md); for deployment and
configuration (transports, GPU/CPU, endpoints) see
[`xaipool-li-setup.md`](xaipool-li-setup.md).

## Premise — physical and logical implementations

xpool-li serves every model through one package interface, but a given model is
realised in different ways. Keeping the two axes apart is the key to reading the
examples below.

- **Physical** — *where* the model runs and how it is reached:
  - **in-process on GPU** — weights in this process, inference on the machine's
    CUDA device (`yolo`, `vlm` when a GPU is usable);
  - **in-process on CPU** — same, on the CPU (`nb`, `tox` always; `yolo`/`vlm` as
    automatic fallback, slower);
  - **remote over HTTP** — the model runs on another host (or a local container)
    and xpool-li reaches it with an HTTP/httpx client, OpenAI-shaped (the external
    `llm`, the optional `vlm-remoto`).
- **Logical** — *what kind of thing* the model is in the API:
  - a **cascade stage** lent by the `ModelPool` (`nb`/`tox`/`yolo`/`vlm`): you lease
    a worker and call its method;
  - a model reached through the **in-process OpenAI client** `InProcessAI`:
    `chat.completions.create(model=…, …)`, which leases from the same pool but hands
    you an OpenAI-shaped response — one surface over every model;
  - the **LLM client** `LLMHandler`: a constrained-decoding chat client over a
    remote backend, which `InProcessAI` can route `model="llm"` to;
  - a **catalog entry**: metadata only (`modelli_disponibili`), for health/diagnostics.

The same stage can be physical-GPU or physical-CPU without any code change (the
device is probed). The `vlm` is the one stage with both a logical *in-process*
form (`carica_vlm_locale`) and a logical *remote* form (`vlm-remoto`), arbitrated
by the app. Across *several* instances, the `scaling` contracts (design only)
front all of this behind the same OpenAI surface — see
[Scaling out](#scaling-out-contracts-design-only).

## Import

```python
from xaipool_li import (
    ModelPool, Lease, PoolStats, PoolExhausted,      # concurrency
    dispositivo, cuda_funziona,                       # device (real CUDA probe)
    TARGET_CLASSES, NUDITY_CLASSES,                   # detector classes
    COHERENCE_PROMPT, COHERENCE_PROMPTS,              # VLM prompts
    RECENSIONE_PROMPT, SAFETY_PROMPT, TESTO_LEGGIBILE_PROMPT,
    carica_nb, carica_tox, carica_yolo, carica_vlm_locale, CARICATORI,   # loaders
    modelli_disponibili, modello_per, ModelloInfo, MODELLI,              # catalog (light)
    InProcessAI, ChatCompletion, CapacityError,                          # in-process OpenAI API (light)
    LLMHandler, imposta_osservatore, imposta_provider_llm,               # LLM client (light)
    reset_call_trace, get_call_trace, backend_attivo,
    Replica, ReplicaRegistry, Balancer, BalancingStrategy, FailoverPolicy,  # scaling contracts (design only)
    ReplicaState, ModelCapacity, Health, Request, NoReplicaAvailable,
    NaiveBayes, normalize, ToxicityClassifier, YoloCV, VLM, DEVICE,      # models (lazy)
)
```

The heavy **models** are exposed **lazily** (PEP 562): naming a model symbol pulls
torch/transformers/… only on first use. `LLMHandler` is **stdlib only** (no torch,
no `aicommons`) — importing it pulls nothing heavy; its external HTTP clients come
from the provider the host injects (see [LLM client](#llm-client-llmhandler)).
Importing the package, or taking any light symbol above, loads neither.

## ModelPool

```python
pool = ModelPool()
pool.add_model(name, model)          # add one instance to stage `name`
pool.has(name) -> bool               # does the stage have at least one instance?
pool.size(name) -> int               # how many instances
pool.stadi_caricati() -> list[str]   # stages with >=1 worker loaded right now
with pool.lease(name, timeout=None) as lease:   # lend a worker; always returned
    result = lease.model.<method>(...)
pool.stats() -> dict                 # per-stage snapshot (queues, waits)
pool.reset_stats()
```

- `lease(name, timeout)`: context manager. If no worker frees up within `timeout`,
  it raises **`PoolExhausted(name, waited)`** (the caller translates it into
  whatever response it prefers, e.g. a "too busy"). On exit the instance always
  goes back into the queue, even on exception. An unknown `name` raises `KeyError`.
- `Lease`: carries `lease.model` (the lent instance) and `lease.waited_ms` (the
  queue wait, separate from inference time).
- `PoolStats` / `pool.stats()`: per-stage counters (snapshot via `.snapshot()`:
  size, leases, timeouts, in_flight, avg/max wait, avg busy, utilization).

> The pool's queue **is** the concurrency limiter: N instances per stage = at most
> N requests in inference on that stage at once. `copy()` shares the weights, so N
> workers cost concurrency, not model memory.

## Device

```python
dispositivo() -> "cuda" | "cpu"      # "cuda" only if a real tensor op succeeds
cuda_funziona() -> bool              # the real probe (not just is_available())
```

`cuda_funziona()` imports torch and runs a real op; on a core-only install (no
torch) it returns `False`, so `dispositivo()` cleanly yields `"cpu"`. See
[`xaipool-li-setup.md`](xaipool-li-setup.md#3-hardware-profiles--gpu-classes-and-cpu)
for why the torch build matters.

## Loaders

They build the model and put **N instances** into the pool (`copy()` shares the
weights):

```python
carica_nb(configuration: dict, n_workers: int, pool: ModelPool) -> None
carica_tox(configuration: dict, n_workers: int, pool: ModelPool) -> None
carica_yolo(configuration: dict, n_workers: int, pool: ModelPool) -> None
carica_vlm_locale(configuration: dict)      # returns the model; the service arbitrates the stage
CARICATORI                                   # map stage-name -> loader (nb/tox/yolo)
```

`carica_nb/tox/yolo` write directly into the pool. `carica_vlm_locale`
**returns** the model, because the service arbitrates local-vs-remote:
`pool.add_model("vlm", carica_vlm_locale(config))`. Config keys per stage:
`nb` → `NB_PATH`/`NB_DATASET_PATH`; `tox` → `TOX_MODEL`; `yolo` → `YOLO_PATH`,
`YOLO_EXTRA_PATHS`; `vlm` → `VLM_MODEL`, `VLM_IMAGE_SPLITTING`, `VLM_LONGEST_EDGE`,
`VLM_SAFETY_CHECK`.

---

## Examples per implementation

### A. In-process cascade on GPU (or CPU) — the moderation stages

The same code serves GPU and CPU: the device is probed, no branch in the app.

```python
from xaipool_li import ModelPool, carica_nb, carica_tox, carica_yolo, carica_vlm_locale

config = {                                   # built by the host (its config.json/env)
    "NB_PATH": "/data/nb_model.joblib",
    "TOX_MODEL": "textdetox/xlmr-large-toxicity-classifier",
    "YOLO_PATH": "/data/yolo11n.pt",
    "VLM_MODEL": "HuggingFaceTB/SmolVLM-500M-Instruct",
    "VLM_IMAGE_SPLITTING": True, "VLM_LONGEST_EDGE": 1536, "VLM_SAFETY_CHECK": True,
}

pool = ModelPool()
carica_nb(config, n_workers=2, pool=pool)    # CPU by nature
carica_tox(config, n_workers=2, pool=pool)   # CPU by nature
carica_yolo(config, n_workers=1, pool=pool)  # GPU if usable, else CPU
pool.add_model("vlm", carica_vlm_locale(config))   # local VLM, GPU if usable

# Lease a worker and run inference. The lease is always returned, even on error.
with pool.lease("tox", timeout=5.0) as lease:
    score = lease.model.score(text)          # waited: lease.waited_ms
```

CPU-only is the *same* calls: with a `+cpu` torch build (or none for the core),
`dispositivo()` returns `"cpu"`, the VLM switches to `float32`, and `yolo`/`vlm`
run slower. Nothing in the app changes — see
[setup §3](xaipool-li-setup.md#3-hardware-profiles--gpu-classes-and-cpu).

Handling saturation:

```python
from xaipool_li import PoolExhausted

try:
    with pool.lease("vlm", timeout=2.0) as lease:
        verdict = lease.model.moderate(image, COHERENCE_PROMPT)   # VLM.moderate(image, prompt)
except PoolExhausted as e:
    # no free worker in time -> the app returns "busy", retries, or sheds load
    return too_busy(stage=e.name, waited=e.waited)
```

### B. Remote VLM over HTTP (`vlm-remoto`) — same stage, other transport

When the app serves vision remotely, it does **not** call `carica_vlm_locale`; it
builds its own HTTP client to the endpoint and uses the shared VLM prompts (same
protocol as the local model). xpool-li contributes the prompts and the catalog
entry; the HTTP call is the host's (or goes through `LLMHandler` with a
vision-capable backend).

```python
from xaipool_li import COHERENCE_PROMPT, SAFETY_PROMPT   # the tuned protocol, reused as-is
# config points at the remote vision endpoint:
#   VLM_REMOTO_URL=https://vl.internal:8002/v1 , VLM_REMOTO_MODEL=qwen3-vl
# the remote entry then shows up in the catalog (transport "http", device "remoto").
```

See [setup §1d](xaipool-li-setup.md#1d-remote-vlm-vlm-remoto-as-an-alternative-to-the-local-vlm).

### C. The LLM client over HTTP — `LLMHandler`

A constrained-decoding chat client, stdlib only, three backends. For
`esterno`/`aipool` you register a provider once; `ollama` needs none.

```python
import xaipool_li
from xaipool_li import LLMHandler, backend_attivo

# 1) (esterno/aipool only) register the factory that builds the HTTP clients.
def provider(kind, **kw):
    # kind: "esterno" | "esterno_vl" | "aipool"  — return the client, or None if not configured
    ...
xaipool_li.imposta_provider_llm(provider)

# 2) which backend is active? (pure: reads config, builds nothing)
print(backend_attivo())                       # "esterno" | "aipool" | "ollama"

# 3) construct and use the client — constrained decoding to a Pydantic schema.
from pydantic import BaseModel

class Verdict(BaseModel):
    allowed: bool
    reason: str

handler = LLMHandler(llm_model="qwen3-32b", system_prompt="You are a strict moderator.")
result = handler.invoke_llm_constrained(
    prompt="Classify this review: …",
    class_response=Verdict,        # a Pydantic class (its JSON schema constrains the output), or a raw grammar string
    context="",                    # extra system context, or ""
)                                  # -> dict matching Verdict (or str for a raw-grammar / skipped call)

# images: invoke_llm_constrained_image(prompt, class_response, context, image_path)
# needs a vision-capable endpoint (PAAI_LLM_VL_* on the esterno backend).
```

Backends and selection are in
[setup §2](xaipool-li-setup.md#2-configuring-the-llm-client-llmhandler). Metrics
are injected, not owned here:

```python
from xaipool_li import imposta_osservatore, reset_call_trace, get_call_trace

imposta_osservatore(lambda token_in, token_out, durata_ns: stats.record(token_in, token_out, durata_ns))
reset_call_trace(); ...; trace = get_call_trace()    # per-context finetuning/debug trace
```

---

### D. In-process OpenAI interface — `InProcessAI` (no HTTP)

A **real OpenAI-shaped** client, served **inside the process** from the same
`ModelPool`: you call a method, not a socket. It mimics the OpenAI SDK surface
(`client.chat.completions.create(model=…, messages=…)` → `choices[0].message`,
`usage`) and routes each call to the right model through a per-stage **adapter**.
Concurrency is the pool's: a model admits as many simultaneous calls as it has
instances (`pool.size(model)`), and saturation raises `CapacityError` (the
in-process analogue of a 429) after `timeout`, never hangs. Standard library only.

```python
from xaipool_li import InProcessAI, ModelPool, carica_tox, CapacityError

pool = ModelPool()
carica_tox(config, n_workers=4, pool=pool)      # 4 instances -> 4 concurrent tox calls
client = InProcessAI(pool)                        # optionally: InProcessAI(pool, llm=handler)

r = client.chat.completions.create(
    model="tox",
    messages=[{"role": "user", "content": "some text to score"}],
)
r.choices[0].message.content      # JSON string, OpenAI-valid: '{"model":"tox","score":0.87,...}'
r.choices[0].message.parsed       # the same, already parsed: {"model":"tox","score":0.87,...}
r.usage.total_tokens              # usage block populated
r.model                           # "tox"
```

Call it from many threads at once — each `create` leases a worker and returns it;
when every instance is busy and none frees up in time:

```python
try:
    r = client.chat.completions.create(model="vlm", messages=msgs, timeout=2.0)
except CapacityError as e:
    return too_busy(model=e.name, waited=e.waited)   # in-process 429
```

**Adapters** (`ADATTATORI`) bridge each model's native call to the chat semantics:

| model | input taken from the request | `message.parsed` result |
|---|---|---|
| `tox` | last user text | `{"model":"tox","score":float,"toxic":bool}` |
| `nb` | last user text | `{"model":"nb","score":float,"worst_segment":str,"toxic":bool}` |
| `yolo` | an image content-part | `{"model":"yolo","detections":[{label,confidence,box}],"count":int}` |
| `vlm` | an image part + the user text as prompt | `{"model":"vlm","verdict":"ok"\|"unsafe"\|"mismatch"}` |
| `llm` | prompt (user) + context (system) | the constrained-decoding result (routed to `LLMHandler`) |

Images use the OpenAI content-parts shape — `image_url` with a `data:` base64 URL,
or the escape hatch `{"type":"image","image":<PIL.Image>}`. Register your own with
`client.registra_adattatore(model, fn)`, route a remote model with
`client.registra_modello(model, handler)`, and wire the LLM with
`client.registra_llm(handler)`. `client.modelli()` lists what it can serve;
`client.istanze(model)` how many simultaneous calls that model admits.

**Per-action accounting.** Each response carries `usage` and `waited_ms` (queue
wait), and the pool aggregates wait/busy time per stage via `pool.stats()`. Token
counts are honest: `usage.estimated` is `False` only where a real tokenizer backs
the count — `tox` (XLM-R tokenizer) — and `True` otherwise (`nb` is TF-IDF, `yolo`
has no token notion, the `vlm` prompt count is an estimate). The LLM's **exact**
token counts (`token_in`/`token_out`) are delivered to the metrics observer wired
with `imposta_osservatore`, not into the per-call `usage` estimate.

## Models (lazy)

| symbol | file | role |
|---|---|---|
| `NaiveBayes`, `normalize` | `naive_bayes.py` | text classifier (sklearn/TF-IDF); `normalize` is also used by the rules |
| `ToxicityClassifier` | `toxicity.py` | multilingual toxicity (XLM-R) |
| `YoloCV` | `yolo_cv.py` | detection (YOLO) + nudity (NudeNet) + blurring (OpenCV) |
| `VLM`, `DEVICE` | `vlm.py` | local vision (SmolVLM, `AutoModelForVision2Seq`) |
| `TARGET_CLASSES`, `NUDITY_CLASSES` | `classi.py` | detector labels (lightweight constants) |
| `*_PROMPT`, `COHERENCE_PROMPTS` | `vlm_prompt.py` | VLM prompts (reused by the remote VLM too) |

## LLM client (lazy, stdlib only)

`LLMHandler` (`llm.py`) is a **lightweight** constrained-decoding chat client:
**standard library only** — no torch, and **no `aicommons`**. Its `esterno`/`aipool`
HTTP clients come from a factory the host registers with `imposta_provider_llm`
(in the `pertineo_agentic` monorepo that factory wraps `aicommons`, the sole home
of that code); `ollama` pulls only the `ollama` package, on its branch. Without a
provider the `esterno`/`aipool` backends raise a clear error. The trace helpers
(`imposta_osservatore`, `reset_call_trace`, `get_call_trace`) and `backend_attivo`
are exposed alongside it. The `esterno`/`aipool`/`ollama` backends share the
external model's OpenAI/vLLM response shape as the reference (ollama is translated
into it); image calls on `esterno` use a separate vision client (`PAAI_LLM_VL_*`).

## Scaling out — contracts (design only)

Beyond a single process, `xaipool_li.scaling` **defines the model and interfaces**
for replication and load-balancing across several xaipool-li instances. It is
**not implemented**: every method raises `NotImplementedError`. The contracts are
fixed so the application keeps the **same** `chat.completions.create(...)` surface
when it scales from one instance to many.

| contract | role |
|---|---|
| `Replica` | one reachable instance: `create(request)`, `models()`, `health()` (transport-agnostic) |
| `ReplicaRegistry` | the set of known replicas (join/leave via config or discovery) |
| `Balancer` | the front door, same surface as `InProcessAI`; picks a replica and fails over |
| `BalancingStrategy` | which replica among candidates (round-robin, least-in-flight, least-latency, weighted, sticky) |
| `FailoverPolicy` | how many replicas to try, and on which errors |
| `Health` / `ModelCapacity` | live per-model spare capacity (`instances − in_flight`, from the pool's stats) |
| `Request` | a balancer-level request mirroring `create(...)`, with an optional `routing_key` |
| `NoReplicaAvailable` | cluster-level analogue of `CapacityError` when no replica can serve |

```python
from xaipool_li import Balancer, Request      # contracts only — NotImplementedError today
# future: balancer.create(Request(model="tox", messages=[...]))  # unchanged caller
```

The design narrative and deployment shapes are in the README (§ Scaling out). The
semantics mirror the single-instance ones (`CapacityError` → `NoReplicaAvailable`),
so behaviour stays predictable at any scale.

## The models served (versions and sources)

Which weights each **in-process** stage runs, with the **code default** and the
**source**. The actual model is chosen by the app via the `configuration: dict`
(the component does not read the environment): the values here are the defaults of
`toxicity.py`/`vlm.py` and, where different, what **`aiasm`** sets in its
`config.json`. The **remote** models (`vlm-remoto`, `llm`) have no local weights —
their source is an endpoint (see [setup](xaipool-li-setup.md)).

| stage | model | version | source | device |
|---|---|---|---|---|
| `nb` | TF-IDF + Multinomial Naive Bayes (`scikit-learn`) | trained in place (no weights downloaded) | dataset via `aiasm/tools/download_dataset.py` | always CPU |
| `tox` | XLM-RoBERTa large, multilingual toxicity | `textdetox/xlmr-large-toxicity-classifier` (rev. `main`) | [huggingface.co/textdetox/xlmr-large-toxicity-classifier](https://huggingface.co/textdetox/xlmr-large-toxicity-classifier) | always CPU |
| `yolo` | YOLO11n — people, vehicles | `yolo11n.pt` (Ultralytics, latest published) | [github.com/ultralytics/assets](https://github.com/ultralytics/assets/releases) (downloaded by name by `ultralytics`) | GPU if usable, otherwise CPU |
| `yolo`/nudity | NudeNet — explicit nudity | `NudeDetector` (default of the `nudenet` package) | [github.com/notAI-tech/NudeNet](https://github.com/notAI-tech/NudeNet) | CPU |
| `vlm` local | SmolVLM-Instruct | component default **`HuggingFaceTB/SmolVLM-256M-Instruct`**; `aiasm` configures **`…/SmolVLM-500M-Instruct`** (`VLM_MODEL`) | [256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) · [500M](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) | GPU if usable, otherwise CPU |
| `vlm-remoto` | remote vision (e.g. Qwen3-VL on vLLM) | chosen by the remote server / `VLM_REMOTO_MODEL` | remote endpoint `VLM_REMOTO_URL` | remote |
| `llm` | external chat LLM (constrained decoding) | chosen by the app / server (`LGX_LLM_MODEL`) | remote vLLM/OpenAI, AI-pool, or local ollama | remote |

The in-process weights are downloaded the first time into the HuggingFace cache
(`HF_HOME`). To **obtain and prepare them per hardware** see [`../tools/install/`](../tools/install/)
— the reference profile is the Tesla V100
([`../tools/install/nvidia-volta/`](../tools/install/nvidia-volta/)).

### Listing them at runtime (`modelli_disponibili`)

This same table is exposed **as data**, for a health-check or a configuration UI,
by `xaipool_li.modelli_disponibili()` (module `modelli.py`). It is **lightweight**:
importing and calling it does **not** load torch or the weights. It returns a list
of serializable dicts (one per model): `stadio`, `descrizione`, `modello`, `fonte`,
`device`, `dipendenze`, `trasporto` (`in-process`|`http`), `nel_pool`,
`chiave_config`, `chiave_endpoint`, `caricabile`, `note`.

```python
from xaipool_li import modelli_disponibili, modello_per

modelli_disponibili()                      # the in-process cascade stages, with defaults
modelli_disponibili(config=cfg)            # `modello` reflects VLM_MODEL/TOX_MODEL…; and the
                                           #   remote http entries appear when their endpoint
                                           #   (VLM_REMOTO_URL / PAAI_LLM_CHAT_URL) is configured
modelli_disponibili(config=cfg, solo_caricabili=True)   # only what would really start here
modello_per("tox")                         # the ModelloInfo row of one model
modello_per("llm")                         # the http entry (transport "http", device "remoto")
```

- **transport & remote entries**: a no-argument call returns just the in-process
  stages. The `vlm-remoto`/`llm` entries are **http** and appear only when `config`
  provides their endpoint key — so a diagnostics UI never advertises a remote model
  that is not wired up.
- `config`: the same `configuration: dict` as the loaders; when a key (`VLM_MODEL`,
  `TOX_MODEL`, `LGX_LLM_MODEL`, …) is set, `modello` shows the value **configured by
  the app** instead of the component default.
- `solo_caricabili`: keeps only what would really start here — an in-process stage
  whose Python dependencies are importable *here and now* (it tries only the
  `import`, no weights, no GPU), or an http entry whose endpoint is configured.
- `caricabile` (field of each item): the same check, per model.

Mind the two different "available": `modelli_disponibili` is the **component's
catalog** (what xpool-li *knows how to* serve, local and remote); the stages
**actually loaded into the pool** in this process are given instead by
`ModelPool.stadi_caricati()`.

## Configuration

The loaders and the catalog receive a `configuration: dict` passed by the
application (they do not read the environment here): it carries the weight/model
paths, the per-stage parameters, and the remote endpoints. `HF_HOME` (the
HuggingFace weights cache) should point at a large disk, in the environment of the
process that loads the models. The full set of keys and the backend/endpoint env
vars are in [`xaipool-li-setup.md`](xaipool-li-setup.md).

## Dependencies & install

The **core** (pool, device, detector classes, VLM prompts, catalog, and the
stdlib-only `LLMHandler`) is **standard library only**. Each in-process model stage
is an **optional extra** in [`../pyproject.toml`](../pyproject.toml) — install only
what you use (distribution name `xpool-li`, import package `xaipool_li`):

```bash
pip install xpool-li              # core only (stdlib) — includes LLMHandler (ollama needs `pip install ollama`)
pip install "xpool-li[nb]"        # + Naive Bayes
pip install "xpool-li[tox]"       # + toxicity (XLM-R)
pip install "xpool-li[yolo]"      # + YOLO + NudeNet + OpenCV
pip install "xpool-li[vlm]"       # + SmolVLM
pip install "xpool-li[all]"       # every in-process stage
```

The `llm` extra is **empty** (`pip install "xpool-li[llm]"` resolves to nothing):
`LLMHandler` is stdlib only and its external clients come from the injected
provider. The torch-based extras (`tox`/`yolo`/`vlm`) default to a CUDA build of
torch `>=2.6`; for CPU-only or Blackwell GPUs install torch yourself first (see
[setup §3](xaipool-li-setup.md#3-hardware-profiles--gpu-classes-and-cpu)). The
component imports every stage's dependency **lazily**, so an app that skips a stage
pays nothing. [`../requirements.in`](../requirements.in) lists the same set flat for
an application that prefers a single install over the extras.

## References

- [`xaipool-li-overview.md`](xaipool-li-overview.md) — what xpool-li is.
- [`xaipool-li-setup.md`](xaipool-li-setup.md) — transports, hardware, configuration.
- [`../tools/install/`](../tools/install/) — per-hardware weight-preparation guides and scripts.
