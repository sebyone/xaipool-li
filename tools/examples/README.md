<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# xpool-li/tools/examples/ — runnable usage examples

Small, self-contained programs that show how to use xaipool-li. Each one **runs as
is**: where a real model stage is not installed (no `torch`), the example falls back
to a tiny fake model so you still see the mechanics (pool, OpenAI shape, backpressure,
catalog). Install the matching extra to exercise the real models.

| example | shows | needs (for the real path) |
|---|---|---|
| [`01_pool_cascade.py`](01_pool_cascade.py) | `ModelPool` directly: lease a worker, run a stage, timeout → `PoolExhausted`, stats | `pip install "xpool-li[tox]"` |
| [`02_inprocess_openai.py`](02_inprocess_openai.py) | `InProcessAI`: OpenAI shape in-process, `usage`/`waited_ms`, thread concurrency, `CapacityError` | `pip install "xpool-li[tox]"` |
| [`03_llm_client.py`](03_llm_client.py) | `LLMHandler` + `imposta_provider_llm` (injected client), metrics observer, routing `model="llm"` | a real provider / a served `qwen3` (uses a fake otherwise) |
| [`04_catalog_health.py`](04_catalog_health.py) | `modelli_disponibili()` as `/health` data — local + remote (http) — no torch loaded | core only (no extras) |

## Run

```bash
# from the repo (editable) or an installed package:
python tools/examples/01_pool_cascade.py
python tools/examples/02_inprocess_openai.py
python tools/examples/03_llm_client.py
python tools/examples/04_catalog_health.py
```

If `xaipool_li` is not importable, install it first — core only is enough for 03/04:

```bash
pip install .            # or "xpool-li" from PyPI
pip install ".[tox]"     # to run 01/02 against the real toxicity stage
```

## Notes

- **04 proves the lazy contract**: it lists the catalog and probes the device without
  importing `torch` (`"torch" in sys.modules` is `False`).
- **01/02 fall back to a fake** `tox` when the extra is missing, so they always run;
  the pool/concurrency/backpressure behaviour shown is the real one.
- **03 injects a fake chat client**; point the provider at a real vLLM/OpenAI endpoint
  (e.g. serve [`../install/nvidia-ampere/qwen3/`](../install/nvidia-ampere/qwen3/)) to
  talk to an actual model.

See [`../../docs/xaipool-li-refs.md`](../../docs/xaipool-li-refs.md) for the full API
and [`../install/`](../install/) to prepare/serve the models.
