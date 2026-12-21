<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# Changelog

All notable changes to **xpool-li** are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to
follow [Semantic Versioning](https://semver.org/). Versioning concerns the
**package API** (`from xaipool_li import …`) and the `server/` hardware profiles.

## [0.1.1] — 2026-12-21

Documentation and source-file housekeeping. No change to the package API or to any
runtime behaviour.

### Changed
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

[0.1.1]: https://github.com/sebyone/xpool-li/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/sebyone/xpool-li/releases/tag/v0.1.0
