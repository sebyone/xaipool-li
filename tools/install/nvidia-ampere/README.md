<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# server/nvidia-ampere/ — in-process models on Ampere cards (sm_80/sm_86)

The **Ampere** cards: datacenter **A100** (40/80 GB, **sm_80**), **A30/A40** and the
workstation/GeForce **RTX 30xx** (sm_86), on which to run `aiasm`'s in-process cascade
via `xaipool-li`. The **weights and scripts are the same** as in
[`../nvidia-volta/`](../nvidia-volta/): the only difference is that Ampere is covered
by every recent torch build (it has the sm_80/sm_86 kernels) and adds bf16 and plenty
of VRAM.

> **Not the reference environment.** The tested profile is the V100
> ([`../nvidia-volta/`](../nvidia-volta/)); here it is replicated on Ampere, where the
> build constraints are looser. Symmetrically, starting the three agents with the
> *external* language models on this class of card is covered by the host app's own
> server tooling.

## Differences from the V100

| aspect | V100 (sm_70) | Ampere (sm_80/sm_86) |
|---|---|---|
| compute | sm_70 (Volta) | **sm_80** (A100) · **sm_86** (A30/A40, RTX 30xx) |
| torch build | `torch==2.6.0+cu126` (required: sm_70 kernels) | `torch==2.6.0+cu126` is perfectly fine; you can use **any recent stable build** (cu121/cu124/cu126/cu128) consistent with the driver — Ampere is covered by all of them |
| bf16 | absent | **present** (not required by the cascade, but available) |
| TF32 | absent | present (default accelerator in torch) |
| `flash-attn` | not recommended (`eager`) | **usable** if installed (the VLM uses `flash_attention_2`) |
| VRAM | 16 GB | A100 **40/80 GB**, A40 48 GB, RTX 30xx 8–24 GB: 8 GB is enough at 1 worker/stage; on an A100 there is headroom for more workers |

Otherwise, **same models, same sources, same scripts**: the whole cascade fits in
~3 GB at 1 worker/stage (see the versions/sources summary in
[`../README.md`](../README.md)).

## System prerequisites (one-off, as root)

The subfolder scripts do not install these. On Ubuntu:

```bash
# CUDA toolkit 12.x — official NVIDIA instructions for your distro.
# 12.4 / 12.6 / 12.8 all work: Ampere is covered by all of them. Match the toolkit to
# the torch build you install in the app's venv.
#   https://developer.nvidia.com/cuda-downloads
sudo apt update && sudo apt install -y cuda-toolkit-12-6
sudo apt install -y python3.12-venv python3-dev build-essential
```

The **NVIDIA driver** must be compatible with the chosen toolkit (`nvidia-smi` must
see the Ampere card). The HuggingFace weights cache (`HF_HOME`) should go on a **large
disk** (project default `/mnt/sdb1/huggingface`): a startup via `screen … bash -c`
does not read `.bashrc`, so pass `HF_HOME` explicitly.

## The venv: the host app's

The models are loaded by the application (today `aiasm`) in **its** venv, which pulls
`xaipool-li/requirements.in`. On Ampere you can keep the project build
(`torch==2.6.0+cu126`, the same as `aiasm`'s lock) or install a more recent one **in
the app's venv** before preparing the models — the weights do not change.

```bash
cd aiasm && python3.12 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
```

## Preparation

The scripts in the subfolders of `../nvidia-volta/` are **card-agnostic** (they
prepare the weights, they don't choose GPU/CPU). From an Ampere machine:

```bash
cd xai/xaipool-li/tools/install/nvidia-volta
VENV=../../../../../aiasm/.venv ./naive-bayes/prepara.sh
VENV=../../../../../aiasm/.venv ./xlmr-toxicity/prepara.sh
VENV=../../../../../aiasm/.venv ./yolo-nudenet/prepara.sh
VENV=../../../../../aiasm/.venv ./smolvlm/prepara.sh
```

GPU vs CPU is decided by the runtime: on Ampere the CUDA probe succeeds and YOLO/VLM
use the GPU. With an A100/A40 (plenty of VRAM) it makes sense to raise the workers per
stage in `aiasm`'s `config.json`, since the whole cascade is small.

## Remote models served here (vLLM, over HTTP)

Besides the in-process cascade, this host (and other LAN hosts) serves the **remote**
models xaipool-li reaches over HTTP — the `llm` / `vlm-remoto` logical models and the
retrieval services. Each subfolder has a `prepara.sh` that downloads the weights and,
with `--serve`, starts a vLLM OpenAI-compatible server. They bind `0.0.0.0` by default,
so the same script serves this host and the LAN for local multi-node testing.

| subfolder | model (default) | role | default port | xaipool-li wiring |
|---|---|---|---|---|
| [`qwen3/`](qwen3/) | `Qwen/Qwen3-8B` | remote chat `llm` | 8001 | `PAAI_LLM_CHAT_URL`, `…_MODEL=qwen3` |
| [`qwen3-vl/`](qwen3-vl/) | `Qwen/Qwen3-VL-8B-Instruct` | remote `vlm-remoto` | 8002 | `VLM_REMOTO_URL` / `PAAI_LLM_VL_URL` |
| [`embedding/`](embedding/) | `Qwen/Qwen3-Embedding-0.6B` | embeddings (host app) | 8003 | `EMBED_URL` (host app) |
| [`reranking/`](reranking/) | `Qwen/Qwen3-Reranker-0.6B` | reranking (host app) | 8004 | `RERANK_URL` (host app) |

```bash
# e.g. serve Qwen3 chat + Qwen3-VL on this Ampere host for local tests
VENV=/path/to/vllm-venv ./qwen3/prepara.sh --serve      # :8001
VENV=/path/to/vllm-venv ./qwen3-vl/prepara.sh --serve   # :8002 (another terminal/card)
```

These need **vLLM** in the venv (not the in-process cascade's deps). Override the model
repo (`QWEN3_MODEL`, `QWEN3VL_MODEL`, `EMBED_MODEL`, `RERANK_MODEL`), port (`SERVE_PORT`)
and `GPU_UTIL` per host. On **Blackwell** the same models/scripts apply with a cu128
build — see [`../nvidia-blackwell/`](../nvidia-blackwell/).
