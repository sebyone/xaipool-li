<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# nvidia-blackwell/qwen3-vl/ — remote VLM (Qwen3-VL on vLLM)

Same **remote Qwen3-VL vision** service as
[`../../nvidia-ampere/qwen3-vl/`](../../nvidia-ampere/qwen3-vl/) — the `vlm-remoto`
alternative to the local SmolVLM — on a **Blackwell** card. Same model and script;
only the build changes.

> ⚠️ **Blackwell build**: CUDA 12.8+, torch ≥ 2.7 (cu128), a Blackwell-capable vLLM.
> cu126 lacks the sm_100/sm_120 kernels.

## Prepare & serve

```bash
VENV=/path/to/blackwell-venv ../../nvidia-ampere/qwen3-vl/prepara.sh --serve
export VLM_REMOTO_URL=http://<host>:8002/v1
export VLM_REMOTO_MODEL=qwen3-vl
# or PAAI_LLM_VL_URL / PAAI_LLM_VL_MODEL for LLMHandler image calls.
```

Defaults, ports and wiring are as in the Ampere README; Blackwell's large VRAM gives
the vision model ample headroom.
