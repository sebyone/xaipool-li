<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# server/nvidia-blackwell/ — in-process models on Blackwell cards (sm_100/sm_120)

The **Blackwell** cards: datacenter **B100/B200/GB200** (**sm_100**) and the
workstation/GeForce **RTX 50xx** and **RTX PRO Blackwell** (**sm_120**), on which to
run `aiasm`'s in-process cascade via `xaipool-li`. The **weights and scripts are the
same** as in [`../nvidia-volta/`](../nvidia-volta/): **only the torch build** changes,
which here is constrained upward.

> ⚠️ **Blackwell requires a more recent torch build than the V100.** The
> **sm_100/sm_120 kernels exist only from CUDA 12.8 (cu128) and PyTorch 2.7.0**: the
> project build `torch==2.6.0+cu126` does **NOT** have those kernels and on Blackwell
> gives "CUDA error: no kernel image is available for execution on the device". This
> is the only real card-specific constraint; the weights and the procedure do not
> change.

> **Not the reference environment.** The tested profile is the V100
> ([`../nvidia-volta/`](../nvidia-volta/)); here it is replicated on Blackwell, with
> the appropriate torch build. Symmetrically, starting the three agents with the
> *external* language models on this class of card is covered by the host app's own
> server tooling.

## Differences from the V100

| aspect | V100 (sm_70) | Blackwell (sm_100/sm_120) |
|---|---|---|
| compute | sm_70 (Volta) | **sm_100** (B100/B200/GB200) · **sm_120** (RTX 50xx, RTX PRO Blackwell) |
| torch build | `torch==2.6.0+cu126` (required: sm_70 kernels) | **`torch>=2.7.0` cu128 build** (extra-index `download.pytorch.org/whl/cu128`). cu126/cu124 do **not** have the sm_100/sm_120 kernels |
| CUDA toolkit | 12.6 | **12.8 or newer** (first version that compiles for Blackwell) |
| bf16 / fp8 | absent | **present** (bf16; native fp8 on Blackwell — not required by the cascade) |
| `flash-attn` | not recommended (`eager`) | usable, but you need a `flash-attn` build compatible with torch cu128; if in doubt leave `eager` |
| VRAM | 16 GB | B200 **180 GB**, RTX 50xx 8–32 GB: the cascade (~3 GB at 1 worker/stage) fits with ample margin |

Otherwise, **same models, same sources, same scripts** (see the versions/sources
summary in [`../README.md`](../README.md)).

## System prerequisites (one-off, as root)

The subfolder scripts do not install these. On Ubuntu:

```bash
# CUDA toolkit 12.8 or newer — official NVIDIA instructions for your distro.
# It is the MINIMUM for Blackwell (first version with the sm_100/sm_120 kernels).
#   https://developer.nvidia.com/cuda-downloads
sudo apt update && sudo apt install -y cuda-toolkit-12-8
sudo apt install -y python3.12-venv python3-dev build-essential
```

The **NVIDIA driver** must be recent (the one that ships with CUDA 12.8+;
`nvidia-smi` must see the Blackwell card). The HuggingFace weights cache (`HF_HOME`)
should go on a **large disk** (project default `/mnt/sdb1/huggingface`): a startup via
`screen … bash -c` does not read `.bashrc`, so pass `HF_HOME` explicitly.

## The venv: the host app's, with torch cu128

The models are loaded by the application (today `aiasm`) in **its** venv. On Blackwell
the project lock's torch build (`cu126`) **is not enough**: install a **cu128** build
in the app's venv **before** preparing the models. The weights do not change.

```bash
cd aiasm && python3.12 -m venv .venv
# first the service lock (transitive deps, transformers<5, ultralytics, …):
./.venv/bin/pip install -r requirements.txt
# then REPLACE torch with the Blackwell build (cu128), without touching the other deps:
./.venv/bin/pip install --upgrade --index-url https://download.pytorch.org/whl/cu128 \
    "torch>=2.7.0"
# check that the Blackwell kernels are present:
./.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
```

> **Note on the lock.** `aiasm`'s `requirements.txt` pins `torch==2.6.0+cu126`
> (V100/reference profile): on Blackwell you **override it by hand** as above, or you
> regenerate a dedicated lock with `PAAI`/`torch` at `cu128`. Don't change the project
> lock for a single Blackwell machine: keep the override in the venv.

## Preparation

The scripts in the subfolders of `../nvidia-volta/` are **card-agnostic** (they
prepare the weights, they don't choose GPU/CPU nor the torch build). From a Blackwell
machine, after putting torch cu128 in the venv:

```bash
cd xai/xaipool-li/tools/install/nvidia-volta
VENV=../../../../../aiasm/.venv ./naive-bayes/prepara.sh
VENV=../../../../../aiasm/.venv ./xlmr-toxicity/prepara.sh
VENV=../../../../../aiasm/.venv ./yolo-nudenet/prepara.sh
VENV=../../../../../aiasm/.venv ./smolvlm/prepara.sh
```

GPU vs CPU is decided by the runtime: with torch cu128 the CUDA probe succeeds and
YOLO/VLM use the GPU. If you see "no kernel image", the torch build is not cu128 —
reinstall as above. With a B200 (plenty of VRAM) it makes sense to raise the workers
per stage in `aiasm`'s `config.json`.

## Remote models served here (vLLM, over HTTP)

The same **remote** models as Ampere — the `llm`/`vlm-remoto` logical models and the
retrieval services — served by vLLM on a Blackwell card. **Same models, same scripts**
as [`../nvidia-ampere/`](../nvidia-ampere/); only the build is newer (**CUDA 12.8+,
torch ≥ 2.7 cu128, a Blackwell-capable vLLM**). Each subfolder here documents that and
reuses the Ampere `prepara.sh`.

| subfolder | model (default) | role | port |
|---|---|---|---|
| [`qwen3/`](qwen3/) | `Qwen/Qwen3-8B` | remote chat `llm` | 8001 |
| [`qwen3-vl/`](qwen3-vl/) | `Qwen/Qwen3-VL-8B-Instruct` | remote `vlm-remoto` | 8002 |
| [`embedding/`](embedding/) | `Qwen/Qwen3-Embedding-0.6B` | embeddings | 8003 |
| [`reranking/`](reranking/) | `Qwen/Qwen3-Reranker-0.6B` | reranking | 8004 |

```bash
# from a Blackwell-ready venv (torch cu128 + Blackwell vLLM), reusing the Ampere script:
VENV=/path/to/blackwell-venv ../nvidia-ampere/qwen3/prepara.sh --serve
```
