<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# nvidia-ampere/qwen3-vl/ — remote VLM (Qwen3-VL on vLLM)

The **remote vision model** — the `vlm-remoto` alternative to the in-process SmolVLM.
Served by **vLLM** (OpenAI-compatible, multimodal) on this Ampere host or a LAN host;
xaipool-li reaches it for image calls through `LLMHandler`'s vision client or the
`vlm-remoto` catalog entry.

| field | value |
|---|---|
| role | remote vision (`vlm-remoto`, transport `http`) |
| model (default) | **`Qwen/Qwen3-VL-8B-Instruct`** (override with `QWEN3VL_MODEL`) |
| serving | vLLM OpenAI server, `/v1/chat/completions` with image parts |
| default port | **8002** (`SERVE_PORT`), bind `0.0.0.0` |
| xaipool-li wiring | `PAAI_LLM_VL_URL`/`PAAI_LLM_VL_MODEL` (LLMHandler images), or `VLM_REMOTO_URL`/`VLM_REMOTO_MODEL` (catalog) |

## Prepare & serve

```bash
./prepara.sh            # download the weights
./prepara.sh --serve    # start the vision vLLM server on :8002
```

Wire it as the remote VLM:

```bash
export VLM_REMOTO_URL=http://<host>:8002/v1
export VLM_REMOTO_MODEL=qwen3-vl
# or, for LLMHandler image calls on the esterno backend:
export PAAI_LLM_VL_URL=http://<host>:8002/v1
export PAAI_LLM_VL_MODEL=qwen3-vl
```

## Ampere notes

- Vision models are heavier than text: give it its own GPU budget (or its own card)
  and a sensible `MAX_LEN`. bf16 is available on Ampere; VRAM on an A100 is ample.
- The shared VLM **prompts** (`vlm_prompt.py`) are reused as-is whether the VLM runs
  local (SmolVLM) or remote (here) — same protocol, different transport.
