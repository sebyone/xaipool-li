<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# xpool-li — overview

`xpool-li` (package `xaipool_li`) is a component for running **local in-process
models**: the code that loads weights and runs inference **inside the process**, on
the machine's GPU/CPU, plus the `ModelPool` that lends model instances to the request
threads. It is meant for an application that wants its models **in-process** rather
than behind a remote service: here the models **never leave the process network**.

It provides a **cascade of stages** for text+image moderation, to compose however you
like: `nb` (Naive Bayes text classifier), `tox` (multilingual toxicity, XLM-R),
`yolo` (YOLO image detection + NudeNet + OpenCV blurring), `vlm` (local
vision-language, SmolVLM). Each stage is independent: the app loads only the ones it
uses. It is the only piece that requires torch/CUDA.

It also hosts a **lightweight constrained-decoding LLM client** (`LLMHandler`):
standard library plus `aicommons` only, **no torch**, with backends
`esterno`/`aipool`/`ollama`. It is a chat client, not one of the cascade stages,
and it does not load weights in-process.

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
**not** load torch, nor pull in `aicommons`; a model's dependencies are pulled only
when you use that model, and `aicommons` (the `llm` extra) only when you use the LLM
client. This way a test without the models imports the package, and an app that skips
a stage — or never uses the LLM client — does not pay its dependency. Constants and
prompts (`TARGET_CLASSES`, `NUDITY_CLASSES`, `*_PROMPT`) and the model catalog
(`modelli_disponibili`, …) are lightweight instead and imported directly.

## Device

`dispositivo()` picks `cuda` only if a **real test** succeeds: `torch.cuda.is_available()`
is not enough, because a torch build may have the kernels for certain compute
capabilities and not for others (the `cu126` build covers sm_70/Volta and up,
`cu128`/`cu130` do not). Without a GPU it falls back to `cpu` (the VLM slows down a
lot). It is the only reliable way to know whether the GPU is actually usable.

## Boundaries

The component provides only the **local, in-process** branches. A possible textual
LLM-based judgment stage (which speaks HTTP to an external server) and a **remote** VLM
are not here: they stay with the app, which builds them with its own HTTP clients. The
heavy dependencies (torch, transformers, ultralytics, …) are **optional extras** in
[`../pyproject.toml`](../pyproject.toml) (`nb`/`tox`/`yolo`/`vlm`/`llm`/`all`), also
listed flat in [`../requirements.in`](../requirements.in); the **application** that
uses the component installs only what it needs, and xaipool_li imports each lazily, so
whoever does not use a stage pays nothing.

## References

- [`xaipool-li-refs.md`](xaipool-li-refs.md) — reference guide (API, loaders, device).
- [`../README.md`](../README.md) — overview, hardware/software prerequisites.
