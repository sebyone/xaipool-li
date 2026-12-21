<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# Changelog

All notable changes to **xpool-li** are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to
follow [Semantic Versioning](https://semver.org/). Versioning concerns the
**package API** (`from xaipool_li import …`) and the `server/` hardware profiles.

## [0.1.2] — 2026-12-21

### Added
- **`todo.txt`** — roadmap of planned work: meta-descriptor model wrappers (no
  per-model wrapper), an injectable usage-metering + authorization interface,
  pool-architecture / resource-use improvements, model benchmarking, and
  completing the distributed scalable architecture (failover + performance).
- **Hardened PyPI publishing.** `publish_pypi.yml` now runs a pre-publish
  `verify` job (release tag must be `vX.Y.Z` and match `VERSION`/`pyproject`;
  core imports without torch; the `unittest` suite passes), a concurrency guard,
  and uploads **PEP 740 digital attestations** (provenance) with the files.
- **`server/` moved to `tools/install/`** (via `git mv`, history preserved), now
  the home of installation too. New top-level scripts: **`check-prereqs.sh`**
  (verify Python/pip/venv, a real CUDA probe, HF cache disk; `--serve` also checks
  vLLM), **`install.sh`** (venv + `pip install` with chosen extras; optional
  `TORCH_INDEX` for CPU/cu128 torch), **`install-service.sh`** (systemd unit that
  serves a remote model via vLLM). All sdist/doc references updated; `pyproject`
  sdist include drops `server` (covered by `tools`).
- **Remote model servers for Qwen3 / Qwen3-VL / embedding / reranking** under
  `tools/install/nvidia-ampere/<model>/` (and reused on `nvidia-blackwell/` with a
  cu128 build): each `prepara.sh` downloads the weights and, with `--serve`, starts
  an OpenAI-compatible vLLM server (default ports 8001–8004, bind `0.0.0.0` for LAN
  testing). These are the remote models xaipool-li reaches (`llm`/`vlm-remoto`) and
  the retrieval services the host app uses.
- **`tools/examples/`** — runnable usage examples with READMEs: `01_pool_cascade.py`,
  `02_inprocess_openai.py`, `03_llm_client.py`, `04_catalog_health.py`. Each runs as
  is (fake-model fallback when an extra is absent) and is listed in
  `tools/examples/README.md` and `tools/README.md`.
- **Replication & load-balancing contracts (`xaipool_li/scaling.py`) — design only,
  not implemented.** `Replica`, `ReplicaRegistry`, `Balancer`, `BalancingStrategy`,
  `FailoverPolicy`, plus the value objects `Health`/`ModelCapacity`/`Request` and
  the errors `NoReplicaAvailable`/`ReplicaUnreachable`. Fixed `Protocol`/`ABC`
  shapes (methods raise `NotImplementedError`) so an application keeps the same
  `chat.completions.create(...)` surface when scaling from one instance to many.
  Stdlib + typing only; exported from the package.
- **README reworked**: new project presentation (one in-process interface over many
  models, local + remote), a **Features table**, a "Why it helps" section
  (optimize implementations, scale by configuration without changing the pipeline
  logic), and a "Scaling out" section describing the (design-only) replication/
  balancing model. Doc premises (overview/refs/setup) point at the scaling design.
- **In-process OpenAI interface (`InProcessAI`) — no HTTP.** A real OpenAI-shaped
  client (`client.chat.completions.create(model=…, messages=…)` →
  `choices[0].message` + `usage`) served **inside the process** from the
  `ModelPool`: a call leases a worker, runs the model, returns an OpenAI-shaped
  object (`xaipool_li/openai_api.py`, stdlib only). Per-stage **adapters**
  (`ADATTATORI`) map the chat request to each model's native call
  (`tox.score`/`nb.classify`/`yolo.detect`/`vlm.moderate`); the remote `llm` routes
  to `LLMHandler`. Concurrency is the pool's — a model admits as many simultaneous
  calls as it has instances, and saturation raises `CapacityError` (in-process 429)
  after `timeout`, never hangs. New exports: `InProcessAI`, `ChatCompletion`,
  `ADATTATORI`, `OpenAIAPIError`, `ModelNotFound`, `CapacityError`. Covered by
  `tests/test_openai_api.py` (shape, errors, and concurrency — stdlib unittest, no
  torch/pytest), run in CI.
- **Catalog now covers remote (HTTP) models, not just the local cascade.**
  `ModelloInfo`/`modelli_disponibili()` gained a `trasporto` field
  (`"in-process"` | `"http"`) and a `chiave_endpoint`, and two logical http entries
  (`vlm-remoto`, `llm`, `device="remoto"`). A no-argument call still returns only
  the in-process stages (backward compatible); the http entries appear when their
  endpoint key (`VLM_REMOTO_URL` / `PAAI_LLM_CHAT_URL`) is present in `config`.
  `solo_caricabili` now means deps-importable (in-process) or endpoint-configured
  (http). `tools/check` shows a `transport` column.
- **New doc `docs/xaipool-li-setup.md`**: container transports (in-process, local
  container, remote HTTP), GPU hardware classes and CPU-supported models, and how
  to configure each (endpoints, env vars, torch builds).
- **"Design principles" section** in the overview: scalable-by-config pipelines,
  in-process access with bounded backpressure, one synchronous interface over
  local/remote sources, and per-action accounting (time/tokens/data).
- **Honest token accounting in `InProcessAI`.** `Usage` gained an `estimated` flag:
  `tox` now reports a **real** prompt-token count from its XLM-R tokenizer
  (`estimated=False`); `nb`/`yolo`/`vlm` mark their counts `estimated=True` (no
  token notion / estimate), and the LLM's exact counts still flow to
  `imposta_osservatore`. So `usage` never presents an estimate as exact.
- **The LLM client is now standalone — no `aicommons` dependency.** `LLMHandler`
  (`xaipool_li/llm.py`) no longer imports `aicommons`: it is stdlib only. The
  `esterno` (external vLLM/OpenAI) and `aipool` backends need a chat client, which
  the host now **injects** via the new `imposta_provider_llm(factory)` hook
  (parallel to `imposta_osservatore`). The factory builds the clients for the kinds
  `"esterno"`/`"esterno_vl"`/`"aipool"`; without it those two backends raise a clear
  error, while `ollama` keeps working unconfigured. `imposta_provider_llm` is
  exported from the package (lazy, like the other `llm` symbols). This removes the
  package's only tie to `aicommons`, so `import xaipool_li` and `LLMHandler` work
  with **no `aicommons` installed**.

### Changed
- **`tests/` is no longer shipped in the sdist** and is now gitignored
  (developer-only). The pre-publish `verify` job still runs the suite from the
  checkout, so coverage is unchanged.
- **The `llm` extra is now empty** (`llm = []`): the LLM client has no hard
  dependency. It is kept so `pip install "xpool-li[llm]"` still resolves; add
  `ollama` yourself if you use that backend. Previously the extra declared
  `aicommons`.
- In the `pertineo_agentic` monorepo the injected factory wraps
  `aicommons.modelli`/`aicommons.aipool` (the sole home of that code — not
  duplicated here); the package stays agnostic. Docs (README, CLAUDE.md) updated to
  describe the provider injection in place of the `aicommons` dependency.
- **Documentation reworked around the two transports.** `docs/xaipool-li-overview.md`
  and `docs/xaipool-li-refs.md` now explain the in-process vs HTTP model, the
  unified OpenAI-shaped surface, and carry complete usage examples per
  physical/logical implementation (local GPU/CPU cascade, remote VLM, LLM client).
  Stale `aicommons`/`llm`-extra install instructions in the refs were replaced.

## [0.1.1] — 2026-12-21

Packaging for PyPI, plus documentation and source-file housekeeping. The public
API is unchanged.

### Fixed
- **`dispositivo()` on a core-only install**: `cuda_funziona()` now treats a
  missing `torch` (an optional extra) as "no GPU" and falls back to `cpu`, instead
  of raising `ModuleNotFoundError`. This makes the stdlib-only core behave as its
  docs and the smoke check already described.

### Added
- **PyPI publishing** (distribution name **`xpool-li`**, import package
  `xaipool_li`). xpool-li is pure Python, so a release builds one sdist and a
  single universal wheel (`py3-none-any`) — no compiled matrix. Automated by
  `.github/workflows/publish_pypi.yml` via **Trusted Publishing** (OIDC), and a
  light `.github/workflows/ci.yml` that smoke-imports the core (no torch pulled)
  across Python 3.10–3.13 and runs `twine check --strict` on the built dists.
- **`py.typed`** marker: the package ships its type information.
- PyPI metadata: OSI **MPL-2.0** license classifier, supported-Python and
  OS-Independent classifiers, and `Repository`/`Changelog`/`Issues` project URLs.

### Changed
- **`llm` extra decoupled from the git URL** (PyPI forbids direct/git references in
  published metadata): the extra stopped pinning `aicommons` by git. (Superseded in
  `[Unreleased]`, where the LLM client dropped `aicommons` entirely and the extra
  became empty.)
- **Documentation aligned** with the current public surface: the reference guide
  (`docs/xaipool-li-refs.md`) and the overview (`docs/xaipool-li-overview.md`) now
  cover the **`LLMHandler`** LLM client and the **model catalog** symbols
  (`modelli_disponibili`, `modello_per`, `ModelloInfo`, `MODELLI`) in the import
  surface and the lazy-exposure notes, and describe installation through the
  **`pyproject.toml` extras** (`nb`/`tox`/`yolo`/`vlm`/`llm`/`all`) rather than only
  the flat `requirements.in`.
- **File headers** added across the codebase: every Python, shell and PowerShell
  source file now carries a copyright line next to its `SPDX-License-Identifier:
  MPL-2.0`, and every Markdown file carries an equivalent SPDX + copyright
  HTML-comment header.

## [0.1.0] — 2026-12-20

First standalone release. xpool-li (import package `xaipool_li`) was extracted
into its own repository from the Pertineo agents monorepo, where it had lived as a
vendored common package (`xai/xaipool-li/`), and translated to English (comments,
docstrings and docs — the Italian public identifiers are kept unchanged). It is
the local counterpart of a remote AI pool: models that load weights and run
inference **in-process**.

### Added
- **`ModelPool`** (+ `Lease`, `PoolStats`, `PoolExhausted`): N model instances per
  stage, lent to request threads (`lease(stage, timeout=…)`, always returned, even
  on error); the pool queue is the concurrency limiter, and a timed-out lease
  raises `PoolExhausted` instead of hanging. Instances are duplicated with
  `copy()` (shared weights).
- **Device selection**: `dispositivo()` (`"cuda"`/`"cpu"`) and `cuda_funziona()`
  with a **real probe** (a CUDA build may report `is_available()` yet lack this
  card's kernels), so the CPU fallback is clean.
- **Moderation-cascade stages and loaders**: `carica_nb`/`carica_tox`/
  `carica_yolo`/`carica_vlm_locale` (+ `CARICATORI`) — Naive Bayes, XLM-R
  toxicity, YOLO + NudeNet + OpenCV, SmolVLM — plus the lightweight **model
  catalog** (`modelli_disponibili`, `modello_per`, `MODELLI`, `ModelloInfo` — no
  torch), the detector-class constants (`TARGET_CLASSES`, `NUDITY_CLASSES`) and
  the VLM prompts (`COHERENCE_PROMPT(S)`, `RECENSIONE_PROMPT`, `SAFETY_PROMPT`,
  `TESTO_LEGGIBILE_PROMPT`).
- **`LLMHandler`** (`xaipool_li/llm.py`): a constrained-decoding chat client with
  an SQLite cache and a finetuning trace, backends `esterno`/`aipool`/`ollama`,
  stdlib + `aicommons` only. Pulling it (`from xaipool_li import LLMHandler`) does
  **not** inherit torch.
- **Lazy exposure (PEP 562)**: importing the package does not load torch; the
  heavy models are pulled only when their symbol is actually taken.
- **Configurable, per-stage install** (`pyproject.toml` extras): the core is
  stdlib-only; `nb`, `tox`, `yolo`, `vlm`, `llm` and `all` pull only what they
  need. The `aicommons` dependency (for the LLM client only) is declared under the
  `llm` extra and points at the monorepo, which provides that package.
- **`server/`**: per-hardware guides to prepare model weights — `nvidia-volta/`
  (the reference, with the `prepara.sh` scripts), `nvidia-rtx/`, `nvidia-ampere/`,
  `nvidia-blackwell/` (needs CUDA 12.8+ and torch cu128), and `cpu-only/` (no GPU,
  `torch…+cpu`). Only `nvidia-volta/` carries the scripts; the others reuse them
  and document the build constraints that change.
- **Documentation** (English): `docs/xaipool-li-overview.md`,
  `docs/xaipool-li-refs.md`, plus `tools/` (a quick import/availability check).

### License
- Released under the **Mozilla Public License 2.0** (see `LICENSE`).

[0.1.2]: https://github.com/sebyone/xpool-li/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/sebyone/xpool-li/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/sebyone/xpool-li/releases/tag/v0.1.0
