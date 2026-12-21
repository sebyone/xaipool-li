#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
"""Example 03 — the LLM client (`LLMHandler`) and provider injection.

`LLMHandler` is stdlib only; its `esterno`/`aipool` backends get their HTTP client
from a factory the host injects with `imposta_provider_llm`. This example injects a
**fake provider** so it runs with no server, showing the wiring, the metrics
observer, and routing `model="llm"` through `InProcessAI`. Point `provider` at a
real vLLM/OpenAI client (e.g. serve `tools/install/.../qwen3`) to talk to a model.

Run:  python tools/examples/03_llm_client.py
"""

from __future__ import annotations

import xaipool_li
from xaipool_li import InProcessAI, ModelPool, backend_attivo, imposta_osservatore


class FakeChatClient:
    """Stands in for the real vLLM/OpenAI client the provider would build."""
    modello = "fake-qwen3"

    def chat(self, messages, schema=None, **params):
        # Return the OpenAI-shaped response the LLMHandler extractor expects.
        last = messages[-1]["content"] if messages else ""
        text = f'{{"echo": {last!r}}}' if schema else f"echo: {last}"
        return {"choices": [{"message": {"content": text}},],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2}}


def provider(kind, **kw):
    # kind: "esterno" | "esterno_vl" | "aipool"
    print(f"  provider asked for a {kind!r} client")
    if kind in ("esterno", "esterno_vl"):
        return FakeChatClient()
    return None


def main() -> int:
    # 1) inject the provider and a metrics observer.
    xaipool_li.imposta_provider_llm(provider)
    imposta_osservatore(lambda tin, tout, ns: print(f"  observed: {tin} in, {tout} out, {ns} ns"))

    import os
    os.environ.setdefault("LGX_LLM_BACKEND", "esterno")
    os.environ.setdefault("PAAI_LLM_CHAT_URL", "http://fake:8001/v1")   # just to select esterno
    print("backend_attivo():", backend_attivo())

    # 2) route model="llm" through InProcessAI (no pool stage needed for it).
    try:
        from xaipool_li import LLMHandler
        handler = LLMHandler(llm_model="qwen3", system_prompt="You are a classifier.")
    except Exception as e:
        print(f"(LLMHandler could not be constructed in this environment: {e!r})")
        return 0

    client = InProcessAI(ModelPool(), llm=handler)
    print("models via client:", client.modelli())
    r = client.chat.completions.create(
        model="llm",
        messages=[{"role": "system", "content": "classify"},
                  {"role": "user", "content": "is this spam?"}],
    )
    print("llm content:", r.choices[0].message.content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
