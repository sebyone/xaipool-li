<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# server/nvidia-volta/ — in-process models on the Tesla V100 (sm_70)

The **reference** hardware: the **Tesla V100** (16 GB, compute **sm_70**/Volta) of
`nobile`, where `aiasm` loads the cascade in-process via `xaipool-li`. Here are the
common **system prerequisites** and, in a **subfolder per model**, the procedure to
obtain each weight.

> **Why the V100 constrains the versions.** Volta (sm_70) has no bf16 and is not
> covered by every recent torch build: you need a build with the **sm_70 kernels**.
> The project uses **`torch==2.6.0+cu126`** (extra-index
> `download.pytorch.org/whl/cu126`), the same as `aiasm`'s lock. No in-process vLLM
> here: the local VLM is SmolVLM via transformers (a *remote* VLM on vLLM is handled
> by the host app's own server tooling, and is the exception "vLLM on sm_70 with the
> right versions").

## 1. System prerequisites (one-off, as root)

The subfolder scripts do not install these. On Ubuntu:

```bash
# CUDA toolkit 12.6 — official NVIDIA instructions for your distro:
#   https://developer.nvidia.com/cuda-12-6-0-download-archive
sudo apt update && sudo apt install -y cuda-toolkit-12-6
sudo apt install -y python3.12-venv python3-dev build-essential
```

The **NVIDIA driver** must be compatible with CUDA 12.6 (`nvidia-smi` must see the
V100s). The HuggingFace weights cache (`HF_HOME`) should go on a **large disk**
(project default `/mnt/sdb1/huggingface`): a startup via `screen … bash -c` does not
read `.bashrc`, so pass `HF_HOME` explicitly.

## 2. The venv: the host app's

The models are loaded by the application (today `aiasm`) in **its** venv, which pulls
`xaipool-li/requirements.in` (torch `cu126`, transformers `<5`, scikit-learn,
ultralytics, nudenet, opencv). `xaipool-li` is **not** installed on its own: the
service lock brings it in.

```bash
cd aiasm && python3.12 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
```

The subfolder scripts use that venv via the `VENV` variable (default `../../.venv`
relative to the subfolder, i.e. aiasm's venv when the repo is in its standard form).

## 3. Preparing the models

One **subfolder per model**, each with a `README.md` (version, source, V100 notes) and
an **idempotent** `prepara.sh` script (downloads/trains only what is missing):

| subfolder | stage | model | device on V100 |
|---|---|---|---|
| [`naive-bayes/`](naive-bayes/) | `nb` | TF-IDF + Multinomial NB (trained locally) | CPU |
| [`xlmr-toxicity/`](xlmr-toxicity/) | `tox` | `textdetox/xlmr-large-toxicity-classifier` | CPU |
| [`yolo-nudenet/`](yolo-nudenet/) | `yolo` | YOLO11n + NudeNet | GPU (YOLO) / CPU (NudeNet) |
| [`smolvlm/`](smolvlm/) | `vlm` local | SmolVLM-Instruct (500M on aiasm) | GPU |

```bash
cd xai/xaipool-li/tools/install/nvidia-volta
VENV=../../../../../aiasm/.venv ./naive-bayes/prepara.sh
VENV=../../../../../aiasm/.venv ./xlmr-toxicity/prepara.sh
VENV=../../../../../aiasm/.venv ./yolo-nudenet/prepara.sh
VENV=../../../../../aiasm/.venv ./smolvlm/prepara.sh
```

## 4. Verification

GPU vs CPU is **decided by the runtime**: YOLO and the VLM try the GPU at startup and
fall back to CPU if it is not usable (`CUDA not usable, using CPU` in the log); `nb`
and `tox` are always on CPU. The weights prepared here are the **same** in both cases.

```bash
cd aiasm && ./.venv/bin/python main.py           # :9240
curl -s localhost:9240/health | jq .             # each in-process stage = 'caricato'
```
