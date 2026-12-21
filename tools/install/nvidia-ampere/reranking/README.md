<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# nvidia-ampere/reranking/ — remote reranker (vLLM)

The **reranking model** served over HTTP (vLLM `/v1/rerank` / score endpoint) to
re-order retrieval candidates for the host application. Like embeddings, it is a LAN
service, not an xaipool-li in-process stage.

| field | value |
|---|---|
| role | remote reranking (HTTP) |
| model (default) | **`Qwen/Qwen3-Reranker-0.6B`** (override with `RERANK_MODEL`) |
| serving | vLLM OpenAI server, `--task score` |
| default port | **8004** (`SERVE_PORT`), bind `0.0.0.0` |

## Prepare & serve

```bash
./prepara.sh            # download the weights
./prepara.sh --serve    # start the reranker on :8004
```

```bash
# host app wiring (example):
export RERANK_URL=http://<host>:8004/v1
export RERANK_MODEL=reranking
```

## Ampere notes

- Light like embeddings (`GPU_UTIL` 0.30); pairs well on the same card as the
  embedding server for a local retrieval test bench (ports 8003/8004).
