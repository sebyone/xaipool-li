<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# xpool-li — overview

`xpool-li` (package `xaipool_li`) is a Python component that **serves several AI
models behind one package interface, with an in-process pattern**. Its heart is
the **local** case: the code that loads weights and runs inference **inside the
process**, on the machine's GPU/CPU, plus the `ModelPool` that lends model
instances to the request threads — the models **never leave the process**. Around
that it adds a **remote** case: the same package can reach models **served by other
hosts over HTTP/httpx**, in an OpenAI-shaped exchange, so the application talks to
every model — local or remote — through one consistent surface.

Two transports, one interface:

- **in-process** — the **cascade of moderation stages**, to compose however you
  like: `nb` (Naive Bayes text classifier), `tox` (multilingual toxicity, XLM-R),
  `yolo` (YOLO image detection + NudeNet + OpenCV blurring), `vlm` (local
  vision-language, SmolVLM). Each stage is independent: the app loads only the ones
  it uses, lent concurrently by the `ModelPool`. This is the only part that needs
  torch/CUDA.
- **remote over HTTP** — a **lightweight constrained-decoding LLM client**
  (`LLMHandler`): **standard library only** (no torch, no `aicommons`), backends
  `esterno`/`aipool`/`ollama`, all aligned to the OpenAI/vLLM response shape; and,
  as an alternative to the local `vlm`, a **remote VLM** served by another host.
  These carry no in-process weights — an HTTP client is enough.

A single **catalog** (`modelli_disponibili()`) reports **both**: the models served
locally on this hardware and those served by remote hosts, each tagged with its
transport (`in-process` / `http`) — for a health-check, diagnostics or a
configuration UI, without loading any weights.

## One interface: the in-process OpenAI API

On top of the pool, `InProcessAI` offers a **real OpenAI-shaped** surface —
`client.chat.completions.create(model=…, messages=…)` returning
`choices[0].message` and `usage` — but served **inside the process, with no HTTP**.
It is the familiar OpenAI *protocol* without the socket: a call leases a worker from
the `ModelPool`, runs the model, and returns an OpenAI-shaped object.

```python
from xaipool_li import InProcessAI
client = InProcessAI(pool)                     # pool already loaded with the stages
r = client.chat.completions.create(model="tox",
        messages=[{"role": "user", "content": text}])
r.choices[0].message.parsed                    # {"model":"tox","score":0.87,"toxic":true}
```

Every model is reached through one uniform call; a small **adapter** per stage maps
the chat request to the model's native method (`tox.score`, `nb.classify`,
`yolo.detect`, `vlm.moderate`) and shapes the result back. The **concurrency is the
pool's**: a model admits as many simultaneous calls as it has instances
(`pool.size(model)`), several threads can call `create(...)` at once, and when a
model is saturated the call raises `CapacityError` (the in-process analogue of a
429) after its timeout — it never hangs. The remote `llm` is routed to `LLMHandler`
behind the same interface. Full examples in
[`xaipool-li-refs.md`](xaipool-li-refs.md#d-in-process-openai-interface--inprocessai-no-http).

## Design principles

What the component is designed to give you, and exactly how far each guarantee
reaches (so you can rely on it):

- **Logical pipelines that scale by configuration, not by code.** Analysis and
  transformation stages compose freely — chain `nb → tox → yolo → vlm → llm` as a
  sequence of calls, or route each through the one `InProcessAI` interface. How
  much each model scales is its **worker count** (`n_workers`), a configuration
  value passed to the loader, not a code change: you widen or narrow a stage's
  concurrency without touching the pipeline. `copy()` shares the weights, so more
  workers cost concurrency, not memory.
- **In-process access removes transport overhead and replaces uncontrolled buffers
  with bounded backpressure.** A local model is a direct call: no socket, no
  serialization, no message queue between producer and consumer. The pool does keep
  one deliberate queue per model — it is the **concurrency limiter**: when every
  instance is busy, a call waits briefly or returns `CapacityError`/`PoolExhausted`
  after its timeout, so load is shed cleanly instead of piling up in unbounded
  buffers. You get backpressure that is synchronous and bounded, not a buffer you
  must size and drain.
- **One synchronous interface over local and remote sources.** Every action is
  synchronous from the caller's side — the call returns when the result is ready,
  no callbacks, no polling — whether the model runs **in-process** or is a
  **remote** host reached over HTTP. The transport differs underneath (a remote
  model still speaks HTTP), but the calling contract does not: the same
  `create(...)` serves both, hiding where the model lives.
- **Every action is traceable: time, tokens and the model's own result.** The pool
  measures, per stage, the **queue wait** and the **inference (busy) time**
  separately (`pool.stats()`), and each call reports `waited_ms` and a `usage`
  block. The model's structured output travels on `message.parsed`. **Tokens** are
  exact where a real tokenizer backs them (`tox`, and the LLM backend via
  `imposta_osservatore`) and marked `estimated` otherwise (`nb`/`yolo`/`vlm` have
  no token notion) — so usage numbers are never passed off as exact when they are
  not.

## The ModelPool

The `ModelPool` **is not a thread pool**: it holds **N model instances** per stage
and lends them to the threads (`with pool.lease("tox", timeout=...) as lease:`, always
returned, even on error). The pool's queue is the **concurrency limiter**; once the
timeout expires the request gets `PoolExhausted` instead of hanging — the app
translates it into whatever response it prefers (e.g. a "too busy"). Instances are
duplicated with `copy()`, which **shares the weights**: N workers per stage cost in
concurrency, not in model memory. Queue wait and inference stay measured separately.

## Lazy exposure

The heavy **models** (`NaiveBayes`, `ToxicityClassifier`, `YoloCV`, `VLM`,
`normalize`, `DEVICE`) and the **`LLMHandler`** client are exposed **lazily** (PEP
562): importing `xaipool_li` or taking `ModelPool`/`NUDITY_CLASSES` from it does
**not** load torch; a model's dependencies are pulled only when you use that model.
`LLMHandler` itself is stdlib only (its `esterno`/`aipool` HTTP clients come from a
provider the host injects, see below), so it adds nothing heavy. This way a test
without the models imports the package, and an app that skips a stage — or never
uses the LLM client — does not pay its dependency. Constants and prompts
(`TARGET_CLASSES`, `NUDITY_CLASSES`, `*_PROMPT`) and the model catalog
(`modelli_disponibili`, …) are lightweight instead and imported directly.

## The LLM client — standalone, provider injected

`LLMHandler` speaks HTTP to a chat model and is **standard library only** — it does
not depend on `aicommons`. Its two external backends need a client (`esterno` a
remote vLLM/OpenAI model, `aipool` an async AI-pool gateway), and the host supplies
it by registering a factory with `imposta_provider_llm(factory)`. Without a provider
those two backends raise a clear error; `ollama` works with no injection (it pulls
the `ollama` package only on that branch). In the `pertineo_agentic` monorepo the
factory wraps `aicommons`, the sole home of that code, so it is not duplicated here
and the `llm` extra stays **empty**.

## Device

`dispositivo()` picks `cuda` only if a **real test** succeeds: `torch.cuda.is_available()`
is not enough, because a torch build may have the kernels for certain compute
capabilities and not for others (the `cu126` build covers sm_70/Volta and up,
`cu128`/`cu130` do not). Without a GPU it falls back to `cpu` (the VLM slows down a
lot). It is the only reliable way to know whether the GPU is actually usable.

## In-process vs over HTTP — what xpool-li does, and what the host does

xpool-li **runs** the in-process stages (it owns their weights and the pool) and
**reaches** the remote models (it owns the HTTP exchange and the OpenAI-shaped
protocol), but it does not run the remote servers themselves: standing up a vLLM
host, an AI-pool gateway or an ollama daemon is the host/infra's job. For the two
external LLM backends, xpool-li does not even build the HTTP client — the host
injects it through `imposta_provider_llm` — which is what keeps the package stdlib
only. So the division is: xpool-li gives the **uniform interface and the local
inference**; the application provides the **endpoints, the configuration and the
external clients**.

The heavy dependencies of the in-process stages (torch, transformers, ultralytics,
…) are **optional extras** in [`../pyproject.toml`](../pyproject.toml)
(`nb`/`tox`/`yolo`/`vlm`, plus the empty `llm` and the aggregate `all`), also listed
flat in [`../requirements.in`](../requirements.in); the application installs only
what it needs, and xaipool_li imports each lazily, so whoever does not use a stage
pays nothing.

## Scaling: within a process, and beyond

Within one process, a model scales by its **worker count** (`n_workers`) — N
instances = N simultaneous calls, lent by the pool, weights shared via `copy()`.
Beyond one process, xpool-li **defines** (does not yet implement) a replication and
load-balancing model across several instances — `Replica`, `ReplicaRegistry`,
`Balancer`, `BalancingStrategy`, `FailoverPolicy`, with live per-model capacity from
the pool's own stats — behind the **same** `chat.completions.create(...)` surface,
so the application code does not change when it goes from one instance to many. The
contracts live in [`../xaipool_li/scaling.py`](../xaipool_li/scaling.py); the design
is in the README (§ Scaling out).

## References

- [`xaipool-li-setup.md`](xaipool-li-setup.md) — setup: container transports, GPU
  hardware classes, CPU-supported models, and how to configure each.
- [`xaipool-li-refs.md`](xaipool-li-refs.md) — reference guide (API, loaders, device)
  with complete usage examples per physical/logical implementation.
- [`../README.md`](../README.md) — the component, prerequisites, quick start,
  features, and the scaling-out design.
