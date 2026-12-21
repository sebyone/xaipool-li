<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# xpool-li — setup

How to **deploy and configure** each model xpool-li serves, across the different
**transports** (how the model is delivered and reached) and the different
**hardware** (which GPU class, or CPU only). For what xpool-li *is*, read
[`xaipool-li-overview.md`](xaipool-li-overview.md); for the API and complete
usage examples, [`xaipool-li-refs.md`](xaipool-li-refs.md).

This page covers a **single xaipool-li instance** (one process). Scaling to
**several** instances with replication and balancing is **designed but not yet
implemented** — the contracts are in `xaipool_li.scaling` and the design is in the
README (§ Scaling out).

The golden rule: **xpool-li reads nothing from the environment itself.** The host
application builds a `configuration: dict` (often from its own `config.json` / env)
and passes it to the loaders and to `modelli_disponibili(config=…)`. The
environment variables named below (`PAAI_LLM_CHAT_*`, `LGX_*`, `HF_HOME`) are read
by the **host** and by the **injected LLM provider**, not by xpool-li. They are
documented here because that is what you actually set to wire a deployment up.

---

## 1. Transports — how each model is delivered and reached

xpool-li serves a model over one of two transports. The catalog tags every model
with its own (`trasporto`: `in-process` or `http`).

| transport | where the model runs | how xpool-li reaches it | models |
|---|---|---|---|
| **in-process** | this Python process, on its GPU/CPU | direct call through the `ModelPool` | `nb`, `tox`, `yolo`, `vlm` (local) |
| **http** (local container) | a container/daemon on the **same host** (ollama, a local vLLM) | HTTP/httpx to `localhost:PORT` | `llm` (ollama backend), `vlm-remoto` on localhost |
| **http** (remote container) | a vLLM / OpenAI-compatible server or an AI-pool gateway on **another host** | HTTP/httpx to a remote URL, OpenAI-shaped | `llm` (esterno/aipool), `vlm-remoto` |

### 1a. In-process (no container)

The cascade stages load their weights inside the process and run on the machine's
GPU (or CPU). There is no network hop and no container: you only prepare the
weights once (see [§3](#3-hardware-profiles--gpu-classes-and-cpu) and
[`../tools/install/`](../tools/install/)) and point the `configuration` at them.

```python
pool = ModelPool()
carica_nb(config, n_workers, pool)     # config["NB_PATH"], config["NB_DATASET_PATH"]
carica_tox(config, n_workers, pool)    # config["TOX_MODEL"]
carica_yolo(config, n_workers, pool)   # config["YOLO_PATH"], config.get("YOLO_EXTRA_PATHS")
pool.add_model("vlm", carica_vlm_locale(config))   # config["VLM_MODEL"], VLM_* flags
```

Device is chosen automatically by `dispositivo()` (a real CUDA probe, CPU
fallback). `nb`/`tox` run on CPU by nature; `yolo`/`vlm` use the GPU when usable.

### 1b. HTTP — local container (ollama / local vLLM)

A model served by a container on the same machine, reached over `localhost`. The
typical case is the **`ollama`** LLM backend (development), or a vLLM container you
run locally and treat as a remote endpoint.

```bash
# ollama backend (LLMHandler): no provider injection needed
export LGX_LLM_BACKEND=ollama
export LGX_OLLAMA_URL=http://localhost:11434/
export LGX_OLLAMA_KEY=                     # optional bearer token
```

`ollama` is the one backend that works **without** an injected provider: `LLMHandler`
pulls the `ollama` package only on this branch. Install it yourself (`pip install
ollama`) or add it to the `llm` extra for your deployment.

### 1c. HTTP — remote container (vLLM/OpenAI, or AI-pool gateway)

A model served by another host, reached over HTTP in the OpenAI/vLLM response shape.
Two backends:

- **`esterno`** — a remote vLLM/OpenAI-compatible text model (and, for images, a
  separate vision model). Selected automatically when `PAAI_LLM_CHAT_URL` is set.
- **`aipool`** — an asynchronous AI-pool gateway that already answers in OpenAI
  shape. Selected with `LGX_LLM_BACKEND=aipool` + `LGX_AIPOOL_URL`.

For these two, xpool-li does **not** build the HTTP client: the host registers a
factory with `imposta_provider_llm(factory)` (in the monorepo it wraps `aicommons`).
See [§2](#2-configuring-the-llm-client-llmhandler) and
[`xaipool-li-refs.md`](xaipool-li-refs.md).

```bash
# esterno backend: a remote vLLM/OpenAI text model + a vision model for images
export PAAI_LLM_CHAT_URL=https://llm.internal:8001/v1
export PAAI_LLM_CHAT_MODEL=qwen3-32b
export PAAI_LLM_CHAT_KEY=…                  # if the server requires a key
export PAAI_LLM_CHAT_TRANSPORT=http         # transport knob read by the provider
# images need a vision-capable endpoint (the text model does not read them):
export PAAI_LLM_VL_URL=https://vl.internal:8002/v1
export PAAI_LLM_VL_MODEL=qwen3-vl
```

> The `PAAI_LLM_*` keys (URL, MODEL, KEY, TRANSPORT, timeout) are consumed by the
> **injected provider**, which builds the client from them. xpool-li only calls the
> factory and uses the client's `.chat(...)`. The `TRANSPORT` value is whatever your
> provider understands (e.g. plain HTTP vs a pooled/keep-alive httpx transport).

### 1d. Remote VLM (`vlm-remoto`) as an alternative to the local `vlm`

The vision stage can be served **remotely** instead of locally — same VLM prompts,
a host that runs the vision model (e.g. Qwen3-VL on vLLM). The app arbitrates
local-vs-remote; when it chooses remote, it points the config at the endpoint and
the catalog lists `vlm-remoto` (transport `http`, device `remoto`). The local
`carica_vlm_locale` is then not used.

```bash
export VLM_REMOTO_URL=https://vl.internal:8002/v1
export VLM_REMOTO_MODEL=qwen3-vl           # optional; the server may decide
```

---

## 2. Configuring the LLM client (`LLMHandler`)

`LLMHandler` is stdlib only; it speaks HTTP to a chat model in one of three
backends. Pick the backend explicitly with `LGX_LLM_BACKEND`, or let it be inferred
(`esterno` if `PAAI_LLM_CHAT_URL` is set, otherwise `aipool`) — `backend_attivo()`
reports the choice without building anything.

| backend | selected by | needs a provider? | key env |
|---|---|---|---|
| `esterno` | `LGX_LLM_BACKEND=esterno`, or `PAAI_LLM_CHAT_URL` set | **yes** (`imposta_provider_llm`) | `PAAI_LLM_CHAT_*`, images `PAAI_LLM_VL_*` |
| `aipool` | `LGX_LLM_BACKEND=aipool` | **yes** | `LGX_AIPOOL_URL` |
| `ollama` | `LGX_LLM_BACKEND=ollama` | no | `LGX_OLLAMA_URL`, `LGX_OLLAMA_KEY` |

Common knobs (read by the host / the client):

```bash
export LGX_LLM_TIMEOUT=900                  # seconds; vLLM cold start + queue included
export LGX_LLM_MAX_TOKENS=1024              # optional cap
export LGX_LLM_VISION_MODEL=smallvlm        # model used for image calls
export LGX_CACHE_DB_FILE=./cached_prompt.db # SQLite prompt cache (default: cwd)
export LGX_SKIP_LLM=false                   # true builds the handler without a client (tests)
```

Registering the provider (for `esterno`/`aipool`), once at startup:

```python
import xaipool_li

def provider(kind, **kw):
    # kind: "esterno" | "esterno_vl" | "aipool"
    #   esterno/esterno_vl -> a chat client with .chat(messages, schema=…, **params) and .modello,
    #                         or None when its URL is not configured
    #   aipool             -> a client with .chat(model, messages, **params) and .status(),
    #                         built with kw url=…, timeout=…
    ...

xaipool_li.imposta_provider_llm(provider)   # before constructing any LLMHandler
```

Without a provider, `esterno`/`aipool` raise a clear error at construction; `ollama`
does not need one.

---

## 3. Hardware profiles — GPU classes and CPU

Only the **in-process** stages (`yolo`, `vlm`; `nb`/`tox` are CPU by nature) care
about the GPU. The weights and the preparation scripts are the **same** across
cards; only the **torch build** changes. [`../tools/install/`](../tools/install/) documents each
profile and carries the idempotent `prepara.sh` scripts (under `nvidia-volta/`, the
reference; the others reuse them).

| profile | card(s) | compute | torch build | notes |
|---|---|---|---|---|
| [`nvidia-volta/`](../tools/install/nvidia-volta/) | Tesla V100 | sm_70 | `torch==2.6.0+cu126` | **reference**; whole cascade ~3 GB at 1 worker/stage |
| [`nvidia-rtx/`](../tools/install/nvidia-rtx/) | GeForce/RTX workstation | sm_75+ | `torch==2.6.0+cu126` (or newer, driver-consistent) | development; same weights/scripts |
| [`nvidia-ampere/`](../tools/install/nvidia-ampere/) | A100/A30/A40, RTX 30xx | sm_80/sm_86 | `cu126` or any recent stable | datacenter: bf16, ample VRAM |
| [`nvidia-blackwell/`](../tools/install/nvidia-blackwell/) | B100/B200/GB200, RTX 50xx | sm_100/sm_120 | **`torch>=2.7.0` cu128** (cu126 lacks the kernels) | needs CUDA 12.8+ |
| [`cpu-only/`](../tools/install/cpu-only/) | no GPU (x86_64 CPU) | — | **`torch…+cpu`** (no CUDA) | `nb`/`tox` efficient; `yolo`/`vlm` work but slow |

**Why the torch build matters.** `torch.cuda.is_available()` can be `True` on a
build that lacks *this* card's kernels (e.g. a `cu126` build on Blackwell → "no
kernel image is available for execution on the device"). xpool-li's
`dispositivo()`/`cuda_funziona()` run a **real tensor op** to tell, and fall back to
`cpu` cleanly — but you still want the right build so the GPU is actually used.

### Install torch for your hardware, then the extra

The `tox`/`yolo`/`vlm` extras pull a **CUDA** torch by default (`cu126`). For CPU
only or Blackwell, install torch **first**, then the stage extra:

```bash
# CPU-only
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "xpool-li[tox]"           # (or [yolo], [vlm], [all])

# Blackwell (sm_100/sm_120)
pip install "torch>=2.7" --index-url https://download.pytorch.org/whl/cu128
pip install "xpool-li[vlm]"
```

### Which models run where

| model | device | on CPU-only |
|---|---|---|
| `nb` | always CPU | unchanged (fast) |
| `tox` | always CPU | unchanged (efficient) |
| `yolo` | GPU if usable, else CPU | works, slower |
| `vlm` (local) | GPU if usable, else CPU | works, **much** slower (float32, eager attention); seconds–tens of seconds/image |
| `vlm-remoto`, `llm` | remote host | unaffected by local hardware |

On CPU-only the VLM automatically switches to `float32` and disables flash-attn.
For a text-only deployment, serve `nb`+`tox` on CPU and offload vision to a remote
host (`vlm-remoto`) or skip it.

---

## 4. Preparing the weights (HuggingFace cache)

The `tox`/`yolo`/`vlm` weights download on first use into the HuggingFace cache.
Point `HF_HOME` at a large disk, in the environment of the process that loads the
models:

```bash
export HF_HOME=/data/hf-cache
```

A process started via `screen … bash -c` does not read `.bashrc`, so pass `HF_HOME`
explicitly. To pre-download (so the first start does not pull on the hot path), run
the per-model scripts under [`../tools/install/`](../tools/install/):

```bash
# example: V100, from the host app's venv
cd tools/install/nvidia-volta
VENV=/path/to/app/.venv ./naive-bayes/prepara.sh
VENV=/path/to/app/.venv ./xlmr-toxicity/prepara.sh
VENV=/path/to/app/.venv ./yolo-nudenet/prepara.sh
VENV=/path/to/app/.venv ./smolvlm/prepara.sh
```

---

## 5. Verify the configuration

`modelli_disponibili(config=…)` reports what is wired up — local stages always,
remote http entries only when their endpoint is configured — and `caricabile` tells
whether each would really start here (in-process: deps importable; http: endpoint
set). The [`../tools/check/`](../tools/check/) tool prints it:

```bash
tools/check/check.sh --config /path/to/config.json
tools/check/check.sh --config /path/to/config.json --json
tools/check/check.sh --solo-caricabili          # only what would start here
```

A health endpoint can return the same list, tagging each model with its
`trasporto` and `device`, so operators see at a glance which models are local on
this box and which are remote.

## References

- [`xaipool-li-overview.md`](xaipool-li-overview.md) — what xpool-li is.
- [`xaipool-li-refs.md`](xaipool-li-refs.md) — API + usage examples per implementation.
- [`../tools/install/`](../tools/install/) — per-hardware weight-preparation guides and scripts.
