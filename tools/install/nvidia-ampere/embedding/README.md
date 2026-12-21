<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# nvidia-ampere/embedding/ — remote embeddings (vLLM)

The **embedding model** served over HTTP (vLLM, OpenAI `/v1/embeddings`) for the host
application's retrieval/RAG. It is **not** an xaipool-li in-process stage; it is a LAN
service the application calls, prepared here alongside the other remote models.

| field | value |
|---|---|
| role | remote embeddings (HTTP) |
| model (default) | **`Qwen/Qwen3-Embedding-0.6B`** (override with `EMBED_MODEL`) |
| serving | vLLM OpenAI server, `/v1/embeddings` |
| default port | **8003** (`SERVE_PORT`), bind `0.0.0.0` |

## Prepare & serve

```bash
./prepara.sh            # download the weights
./prepara.sh --serve    # start the embeddings server on :8003
```

```bash
# host app wiring (example):
export EMBED_URL=http://<host>:8003/v1
export EMBED_MODEL=embedding
```

## Ampere notes

- Embeddings are light: `GPU_UTIL` defaults to 0.30 so this model can share a card
  with a reranker, or sit on a small LAN host. Co-locate embedding + reranking on one
  box for local tests, keeping distinct ports (8003/8004).
