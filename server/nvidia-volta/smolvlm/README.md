<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# nvidia-volta/smolvlm/ — `vlm` stage (local)

The costly stage (~1–4 s): **SmolVLM-Instruct** on the process's GPU, for image-text
coherence and the offensiveness of the pair. It is the **local** branch of the VLM;
the **remote** one (Qwen3-VL on vLLM) is handled by the host app's own server tooling.

| field | value |
|---|---|
| stage | `vlm` (local) |
| model (component default) | **`HuggingFaceTB/SmolVLM-256M-Instruct`** |
| model (configured by `aiasm`) | **`HuggingFaceTB/SmolVLM-500M-Instruct`** (`VLM_MODEL`) |
| source | [huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) · [500M](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) |
| weight | 256M ~0.5 GB · 500M ~1.5 GB (fp16) in the `HF_HOME` cache |
| device | **GPU** if usable, otherwise CPU (much slower) |
| `xaipool_li` class | `VLM` (`vlm.py`, `AutoModelForVision2Seq`); prompt in `vlm_prompt.py` |

> **Two models, same class.** The code default is the **256M** (`vlm.py`); in its
> `config.json` **aiasm points to the 500M** (`VLM_MODEL`), which is more capable.
> Prepare the one you will actually use — normally the **500M** on aiasm — with
> `VLM_MODEL=<repo>`.

## How it is obtained

```bash
# from the host app's venv (default: aiasm's; default model: 500M)
VENV=../../../../../aiasm/.venv ./prepara.sh
# the 256M (the component default):
VLM_MODEL=HuggingFaceTB/SmolVLM-256M-Instruct VENV=... ./prepara.sh
```

The script pre-downloads the processor and weights into the HuggingFace cache.
Idempotent: if they are already in cache, it does not re-download.

## V100 notes

- It needs **`torch==2.6.0+cu126`** (sm_70 kernels): at startup the VLM tries the GPU
  and **falls back to CPU** if CUDA is not usable (`CUDA not usable, using CPU`), where
  the per-image latency grows a lot.
- **`flash-attn` is optional**: if present, the VLM uses `flash_attention_2`,
  otherwise `eager` (no error). On the V100, `eager` attention is the safe route.
- It is the stage to keep with the **fewest workers** (`vlm_workers` in aiasm) so as
  not to saturate the VRAM: the instances share the weights (`copy()`), but concurrent
  inference is heavy.
