<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# nvidia-blackwell/embedding/ — remote embeddings (vLLM)

Same **remote embeddings** service as
[`../../nvidia-ampere/embedding/`](../../nvidia-ampere/embedding/) on a **Blackwell**
card. Same model and script; only the torch/CUDA/vLLM build changes.

> ⚠️ **Blackwell build**: CUDA 12.8+, torch ≥ 2.7 (cu128), Blackwell-capable vLLM.

## Prepare & serve

```bash
VENV=/path/to/blackwell-venv ../../nvidia-ampere/embedding/prepara.sh --serve
export EMBED_URL=http://<host>:8003/v1
export EMBED_MODEL=embedding
```
