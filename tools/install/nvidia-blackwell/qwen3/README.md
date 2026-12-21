<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# nvidia-blackwell/qwen3/ — remote chat LLM (Qwen3 on vLLM)

Same **remote Qwen3 chat** service as [`../../nvidia-ampere/qwen3/`](../../nvidia-ampere/qwen3/)
— OpenAI-compatible vLLM, reached by xaipool-li's `esterno` backend — run on a
**Blackwell** card (B100/B200/GB200 sm_100, RTX 50xx sm_120). The **model and the
script are the same**; only the **torch/CUDA/vLLM build** changes.

> ⚠️ **Blackwell needs a newer stack.** sm_100/sm_120 kernels require **CUDA 12.8+**
> and **torch ≥ 2.7 (cu128)**, and a **vLLM build compiled for Blackwell**. A cu126
> stack gives "no kernel image is available for execution on the device". This is the
> only difference from Ampere; the weights, ports and wiring are identical.

## Prepare & serve

Reuse the Ampere script (no duplicate here), from a Blackwell-ready venv (torch cu128
+ a Blackwell vLLM):

```bash
VENV=/path/to/blackwell-venv ../../nvidia-ampere/qwen3/prepara.sh --serve
# wiring (unchanged):
export PAAI_LLM_CHAT_URL=http://<host>:8001/v1
export PAAI_LLM_CHAT_MODEL=qwen3
```

Everything else (defaults, env vars, LAN serving) is as documented in the Ampere
README.
