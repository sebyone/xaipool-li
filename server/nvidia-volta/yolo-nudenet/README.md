<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# nvidia-volta/yolo-nudenet/ — `yolo` stage

In-process vision: **YOLO11n** detects people and vehicles (regions to blur in the AI
copy) and **NudeNet** explicit nudity (→ rejection). The blurring is OpenCV.

| field | value |
|---|---|
| stage | `yolo` |
| object detector | **YOLO11n** — `yolo11n.pt` (Ultralytics, latest published) |
| YOLO source | [github.com/ultralytics/assets](https://github.com/ultralytics/assets/releases) (downloaded **by name** by the `ultralytics` package) |
| nudity detector | **NudeNet** — `NudeDetector` (package default) |
| NudeNet source | [github.com/notAI-tech/NudeNet](https://github.com/notAI-tech/NudeNet) (weight downloaded by the package) |
| weight | YOLO11n ~6 MB, NudeNet ~ tens of MB |
| YOLO artifact | `aiasm/data/yolo11n.pt` (`YOLO_PATH` path in aiasm's config) |
| device | **YOLO: GPU** if usable, otherwise CPU · **NudeNet: CPU** |
| `xaipool_li` class | `YoloCV` (`yolo_cv.py`) — classes in `classi.py` (`TARGET_CLASSES`, `NUDITY_CLASSES`) |

## How it is obtained

```bash
# from the host app's venv (default: aiasm's)
VENV=../../../../../aiasm/.venv ./prepara.sh
```

The script downloads `yolo11n.pt` and **moves it into `aiasm/data/`** (the path aiasm
expects in `YOLO_PATH`), then initializes `NudeDetector` once to have its weights
downloaded. Idempotent: if `data/yolo11n.pt` is already there, it does not re-download
(`FORCE=1` to redo it). NudeNet is **optional**: if the package or its weight cannot be
obtained, the script reports it and continues (nudity detection will stay off).

## V100 notes

YOLO tries the GPU at service startup and **falls back to CPU** if CUDA is not usable
(it requires `torch==2.6.0+cu126`, with the sm_70 kernels). NudeNet runs on CPU. The
weights prepared here are the **same** in both cases: the GPU/CPU choice is the
runtime's, not the preparation's.
