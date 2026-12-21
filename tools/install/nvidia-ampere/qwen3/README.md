<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# nvidia-ampere/qwen3/ — remote chat LLM (Qwen3 on vLLM)

The **external chat model** xaipool-li reaches over HTTP with its `esterno`/`aipool`
backend (not an in-process stage). Served by **vLLM**, OpenAI-compatible, on this
Ampere host or any host on the LAN; used for the constrained-decoding `llm` logical
model and for local testing across machines.

| field | value |
|---|---|
| role | remote chat LLM (`llm`, transport `http`) |
| model (default) | **`Qwen/Qwen3-8B`** (override with `QWEN3_MODEL`) |
| serving | vLLM OpenAI server, `/v1/chat/completions` |
| default port | **8001** (`SERVE_PORT`), bind `0.0.0.0` → reachable on the LAN |
| xaipool-li wiring | `esterno` backend: `PAAI_LLM_CHAT_URL`, `PAAI_LLM_CHAT_MODEL=qwen3` |
| served from | this host, or another LAN host (same script) for local multi-node tests |

## Prepare & serve

```bash
# from a venv with vllm + huggingface-hub installed
./prepara.sh            # download the weights into HF_HOME
./prepara.sh --serve    # download (if needed) and start the vLLM server
```

Then point xaipool-li's LLM client at it (on this host or across the LAN):

```bash
export PAAI_LLM_CHAT_URL=http://<host>:8001/v1
export PAAI_LLM_CHAT_MODEL=qwen3
# xaipool_li.backend_attivo() -> "esterno"; LLMHandler now calls this server.
```

## Ampere notes

- Any recent torch/vLLM build works (sm_80/sm_86 kernels are covered by all); bf16 is
  available. An A100 (40/80 GB) runs Qwen3-8B comfortably; tune `GPU_UTIL`/`MAX_LEN`
  and the port per host when serving several models on one card or across the LAN.
- For **Blackwell** the same model/script apply with a newer CUDA/torch — see
  [`../../nvidia-blackwell/qwen3/`](../../nvidia-blackwell/qwen3/).
