<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# server/cpu-only/ — in-process models without a GPU (CPU only)

The in-process cascade of `aiasm` **without a GPU**: torch runs on the CPU and every
stage uses the CPU. The **weights and scripts are the same** as in
[`../nvidia-volta/`](../nvidia-volta/): only the torch build changes (a **CPU-only**
one, `+cpu`, without CUDA) and the fact that the heavy inference (YOLO, VLM) is **much
slower**.

> **When it makes sense.** Development and testing on a machine without an NVIDIA
> card, or a deployment where only **text** moderation matters (filters + `nb` +
> `tox`, already on CPU by nature). The image stages (`yolo`, `vlm`) work all the
> same but at CPU latencies (seconds/tens of seconds for the VLM): tune workers and
> timeouts accordingly, or disable them (`--no-yolo`/`--no-vlm`, only in dev or with
> `--unsafe-behaviour`).

> **Automatic fallback.** You don't need to force anything: `xaipool_li.dispositivo()`
> tries CUDA and, if it is not usable, falls back to `cpu` (`cuda_funziona()`), the
> VLM switches to `float32` and disables flash-attn outside CUDA. With a **CPU-only**
> torch build the fallback is immediate and clean.

## Differences from the V100

| aspect | V100 (sm_70) | CPU-only |
|---|---|---|
| hardware | NVIDIA GPU sm_70 | **no GPU** (any x86_64 CPU) |
| torch build | `torch==2.6.0+cu126` (CUDA sm_70 kernels) | **CPU-only build** (`torch…+cpu`, extra-index `download.pytorch.org/whl/cpu`) — no CUDA, no driver |
| CUDA toolkit / driver | 12.6 + NVIDIA driver | **not needed** |
| `nb` / `tox` | CPU (already) | CPU (unchanged) |
| `yolo` / `vlm` | GPU | **CPU**: they work, but slow (VLM from seconds to tens of seconds/image) |
| bf16 / flash-attn | — / not recommended | absent: the VLM uses `float32` and `eager` attention (automatic) |
| RAM | (VRAM 16 GB) | the cascade fits in ~3 GB of **RAM** at 1 worker/stage |

Otherwise, **same models, same sources, same scripts** (see the versions/sources
summary in [`../README.md`](../README.md)).

## System prerequisites (one-off, as root)

No CUDA, no NVIDIA driver. On Ubuntu, Python is enough:

```bash
sudo apt update && sudo apt install -y python3.12-venv python3-dev build-essential
```

The HuggingFace weights cache (`HF_HOME`) should go on a **large disk** (project
default `/mnt/sdb1/huggingface`): a startup via `screen … bash -c` does not read
`.bashrc`, so pass `HF_HOME` explicitly.

## The venv: the host app's, with CPU-only torch

The models are loaded by the application (today `aiasm`) in **its** venv. Without a
GPU the project lock's CUDA build (`+cu126`) is useless and heavy: install a
**CPU-only** build in the app's venv **before** preparing the models. The weights do
not change.

```bash
cd aiasm && python3.12 -m venv .venv
# first the service lock (transformers<5, ultralytics, nudenet, …):
./.venv/bin/pip install -r requirements.txt
# then REPLACE torch with the CPU-only build, without touching the other deps:
./.venv/bin/pip install --upgrade --index-url https://download.pytorch.org/whl/cpu \
    torch
# check: cuda available = False, device = cpu
./.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
./.venv/bin/python -c "from xaipool_li import dispositivo; print(dispositivo())"   # -> cpu
```

> **Note on the lock.** `aiasm`'s `requirements.txt` pins `torch==2.6.0+cu126`
> (V100/reference profile): on a machine without a GPU you **replace it by hand** with
> the `+cpu` build as above. Don't change the project lock for a CPU-only machine:
> keep the override in the venv.

## Preparation

The scripts in the subfolders of `../nvidia-volta/` are **device-agnostic** (they
prepare the weights, they don't choose GPU/CPU). From the CPU-only machine:

```bash
cd xai/xaipool-li/tools/install/nvidia-volta
VENV=../../../../../aiasm/.venv ./naive-bayes/prepara.sh
VENV=../../../../../aiasm/.venv ./xlmr-toxicity/prepara.sh
VENV=../../../../../aiasm/.venv ./yolo-nudenet/prepara.sh
VENV=../../../../../aiasm/.venv ./smolvlm/prepara.sh
```

At runtime the CUDA probe fails and all stages use the CPU, automatically. If the
image stages are too slow for the load, lower the workers or turn off `yolo`/`vlm`
(see above); **text** moderation stays efficient on CPU.
