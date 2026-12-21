<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# xpool-li/tools/install/ — install & prepare models, per hardware

Installation and model-preparation helpers for xaipool-li. This folder gathers,
**per reference hardware**, how to **obtain and prepare** every model xaipool-li uses:
the **in-process** cascade (weights loaded in the application process, on the GPU/CPU)
and the **remote** models it reaches over HTTP (served by vLLM on this host or on the
LAN). It also carries the top-level **install scripts** (prerequisite check, install,
install-service).

> **Formerly `server/`.** This directory was `server/`; it moved to `tools/install/`.
> Update any old link accordingly.

## Install scripts

| script | what it does |
|---|---|
| [`check-prereqs.sh`](check-prereqs.sh) | verify the environment (Python ≥ 3.10, pip/venv, a **real** CUDA probe, HF cache disk; `--serve` also checks vLLM). Read-only. |
| [`install.sh`](install.sh) | create a venv and `pip install` xaipool-li with the extras you choose (`EXTRAS=tox,yolo,vlm` …); optional `TORCH_INDEX` installs a CPU-only or cu128 torch first. |
| [`install-service.sh`](install-service.sh) | install a **systemd** service that serves one remote model (`MODEL=qwen3\|qwen3-vl\|embedding\|reranking`) via vLLM, wrapping `prepara.sh --serve`. |

```bash
tools/install/check-prereqs.sh                 # is the environment ready?
EXTRAS=tox,yolo,vlm tools/install/install.sh   # install the in-process stages into ./.venv
# serve a remote model as a service (on the serving host, as root):
MODEL=qwen3 VENV=/opt/vllm/.venv tools/install/install-service.sh
```

## Two kinds of model

- **In-process** (the cascade `nb`/`tox`/`yolo`/`vlm`): weights prepared here, loaded
  by the application in its own process. GPU vs CPU is decided at runtime by the real
  CUDA probe. Detail below and in the `nvidia-*/` subfolders (the model subfolders of
  `nvidia-volta/` carry the `prepara.sh`; the other profiles reuse them).
- **Remote over HTTP** (`qwen3`, `qwen3-vl`, `embedding`, `reranking`): served by vLLM
  on this host or a LAN host, reached by xaipool-li's `esterno`/`vlm-remoto` wiring or
  by the host app. Prepared/served from `nvidia-ampere/<model>/` (and reused on
  `nvidia-blackwell/` with a cu128 build). See each profile's README.

## The cascade models (versions and sources)

A single reference, valid for every hardware (the sources are the same; only the
torch/CUDA build constraints change per card). Per-model detail is in the subfolders.

| stage | model | version | source | device |
|---|---|---|---|---|
| `nb` | TF-IDF + Multinomial Naive Bayes | trained locally (no weight downloaded) | dataset via the host app's `download_dataset.py` | **always CPU** |
| `tox` | XLM-RoBERTa large (multilingual toxicity) | `textdetox/xlmr-large-toxicity-classifier` (revision `main`) | [huggingface.co/textdetox/xlmr-large-toxicity-classifier](https://huggingface.co/textdetox/xlmr-large-toxicity-classifier) | **always CPU** |
| `yolo` | YOLO11n (people, vehicles) | `yolo11n.pt` (Ultralytics, latest published) | [github.com/ultralytics/assets](https://github.com/ultralytics/assets/releases) (downloaded by name by `ultralytics`) | GPU if usable, otherwise CPU |
| `yolo`/nudity | NudeNet (explicit nudity) | `NudeDetector` (default of the `nudenet` package) | [github.com/notAI-tech/NudeNet](https://github.com/notAI-tech/NudeNet) (weight downloaded by the package) | CPU |
| `vlm` local | SmolVLM-Instruct | **component default**: `HuggingFaceTB/SmolVLM-256M-Instruct`; **`aiasm` configures** `HuggingFaceTB/SmolVLM-500M-Instruct` (`VLM_MODEL`) | [huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) · [500M](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) | GPU if usable, otherwise CPU |

> **The actual model is chosen by the app.** The `xaipool_li` loaders receive the
> names/paths in a `configuration: dict`: the values here are the code defaults
> (`toxicity.py`, `vlm.py`) and what `aiasm` sets in its `config.json`. Changing the
> config serves a different weight without touching the component.

## Reference hardware

| folder | card | compute | torch build | notes |
|---|---|---|---|---|
| [`nvidia-volta/`](nvidia-volta/) | **Tesla V100** (16 GB) | **sm_70** (Volta) | `torch==2.6.0+cu126` | the **reference** environment (nobile): the whole cascade fits in ~3 GB at 1 worker/stage |
| [`nvidia-rtx/`](nvidia-rtx/) | GeForce/RTX (workstation) | sm_75+ (Turing/Ampere/Ada) | `torch==2.6.0+cu126` (or a more recent build consistent with the driver) | **development**: same weights, same scripts; defers to `nvidia-volta/` |
| [`nvidia-ampere/`](nvidia-ampere/) | **A100/A30/A40**, RTX 30xx | sm_80 / sm_86 (Ampere) | `torch==2.6.0+cu126` or **any recent stable build** | datacenter/workstation: bf16, plenty of VRAM; same weights/scripts, defers to `nvidia-volta/` |
| [`nvidia-blackwell/`](nvidia-blackwell/) | **B100/B200/GB200**, RTX 50xx | sm_100 / sm_120 (Blackwell) | **`torch>=2.7.0` cu128** (cu126 is not enough) | the **newest**: needs CUDA 12.8+ and torch cu128 (sm_100/sm_120 kernels); same weights/scripts |
| [`cpu-only/`](cpu-only/) | **no GPU** (CPU x86_64) | — | **`torch…+cpu` build** (no CUDA) | without an NVIDIA card: `nb`/`tox` efficient; `yolo`/`vlm` work but slow. Automatic CPU fallback |

Each hardware has a `README.md` with the **system prerequisites** (driver, CUDA and
venv — for `cpu-only/` only the venv, no GPU) and the model-preparation procedure,
with the specific notes. Only [`nvidia-volta/`](nvidia-volta/) carries the actual
scripts (one **subfolder per model**, `prepara.sh`): the other profiles
(`nvidia-rtx/`, `nvidia-ampere/`, `nvidia-blackwell/`, `cpu-only/`) **reuse those
scripts** and document only the build constraints that change. The scripts are
**idempotent** (they re-download only what is missing) and, symmetrically with the
host app's own server tooling, they **only prepare** the weights: they do not start
services.

## In practice

Prepare **all** the models for the hardware in use (from the host app's venv, with the
dependencies already installed):

```bash
# example: V100, from aiasm's venv
cd xai/xaipool-li/tools/install/nvidia-volta
VENV=../../../../../aiasm/.venv ./naive-bayes/prepara.sh
VENV=../../../../../aiasm/.venv ./xlmr-toxicity/prepara.sh
VENV=../../../../../aiasm/.venv ./yolo-nudenet/prepara.sh
VENV=../../../../../aiasm/.venv ./smolvlm/prepara.sh
```

The `VENV=...` paths above are illustrative: the host application (e.g. `aiasm` in the
Pertineo monorepo) provides the venv, and if it ships an "all-in-one" helper to
prepare every local model at once, use that; here the subfolders serve to obtain **a
single model** and to document its version, source and per-card constraints.

## References

- [`../README.md`](../README.md) — the component, the hardware/software prerequisites.
- [`../docs/xaipool-li-refs.md`](../docs/xaipool-li-refs.md) — API, loaders, the models served.
