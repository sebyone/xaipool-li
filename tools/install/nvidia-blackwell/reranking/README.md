<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# nvidia-blackwell/reranking/ — remote reranker (vLLM)

Same **remote reranking** service as
[`../../nvidia-ampere/reranking/`](../../nvidia-ampere/reranking/) on a **Blackwell**
card. Same model and script; only the torch/CUDA/vLLM build changes.

> ⚠️ **Blackwell build**: CUDA 12.8+, torch ≥ 2.7 (cu128), Blackwell-capable vLLM.

## Prepare & serve

```bash
VENV=/path/to/blackwell-venv ../../nvidia-ampere/reranking/prepara.sh --serve
export RERANK_URL=http://<host>:8004/v1
export RERANK_MODEL=reranking
```
