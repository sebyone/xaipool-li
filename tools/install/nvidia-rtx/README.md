<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# server/nvidia-rtx/ — in-process models on an RTX workstation (development)

The **development** environment: a GeForce/RTX (Turing/Ampere/Ada, sm_75+) on which to
run the in-process cascade to test `aiasm` without the V100. The **weights and scripts
are the same** as in [`../nvidia-volta/`](../nvidia-volta/): the only difference is
that on newer cards the torch build constraints are less strict.

> **Not the reference environment.** The tested profile is the V100
> ([`../nvidia-volta/`](../nvidia-volta/)); here it is replicated for development
> convenience. Symmetrically, running the three agents locally on RTX (with the
> *external* language models) is covered by the host app's own server tooling.

## Differences from the V100

| aspect | V100 (sm_70) | RTX (sm_75+) |
|---|---|---|
| torch build | `torch==2.6.0+cu126` (required: sm_70 kernels) | `torch==2.6.0+cu126` is fine; you can use a more recent build **consistent with the driver** |
| bf16 | absent | present (not required by the cascade) |
| `flash-attn` | not recommended (`eager`) | usable if installed (the VLM uses `flash_attention_2`) |
| VRAM | 16 GB | typically 8–24 GB: 8 GB is enough at 1 worker/stage |

Otherwise, **same models, same sources, same scripts**: use the ones in
`../nvidia-volta/`, pointing their `VENV` at the app's venv.

## Preparation

The scripts in the subfolders of `../nvidia-volta/` are card-agnostic (they prepare
the weights, they don't choose GPU/CPU). From an RTX workstation:

```bash
cd xai/xaipool-li/tools/install/nvidia-volta
VENV=../../../../../aiasm/.venv ./naive-bayes/prepara.sh
VENV=../../../../../aiasm/.venv ./xlmr-toxicity/prepara.sh
VENV=../../../../../aiasm/.venv ./yolo-nudenet/prepara.sh
VENV=../../../../../aiasm/.venv ./smolvlm/prepara.sh
```

GPU vs CPU is decided by the runtime: on RTX the CUDA probe succeeds and YOLO/VLM use
the GPU. If you want a different torch build, install it **in the app's venv** before
preparing the models — the weights do not change.
