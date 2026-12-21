# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

"""Loaders for the local in-process models in the ModelPool.

Each `carica_*` builds the stage's model and puts `n_workers` instances of it in
the pool: `copy()` shares the weights (a single copy in memory/GPU), the pool's
queue acts as the concurrency limiter. The model imports are **lazy** (they pull
in sklearn/torch/transformers/ultralytics only when the stage is actually
loaded): a service that skips a stage does not pay for its dependency.

Only the **local** branch lives here. The VLM also has a remote variant (Qwen3-VL
on vLLM/pool), but that one does not load weights in-process and stays outside
this component: `carica_vlm_locale` only does SmolVLM. Whoever has to choose
between local and remote (ai-asm) does so upstream and calls this for the local
branch.
"""

from __future__ import annotations

import logging
from pathlib import Path

from xaipool_li.pool import ModelPool

log = logging.getLogger(__name__)


def carica_nb(configuration: dict, n_workers: int, pool: ModelPool) -> None:
    """Naive Bayes (sklearn): loads the weights from NB_PATH, or trains from
    NB_DATASET_PATH if they are missing. copy() shares the model (read-only
    prediction)."""
    from xaipool_li.naive_bayes import NaiveBayes

    model_path = configuration.get("NB_PATH")

    if model_path and Path(model_path).is_file():
        log.info("Loading Naive Bayes model from %s", model_path)
        nb_model = NaiveBayes(stored_model_path=model_path)
    else:
        log.warning("No stored Naive Bayes model found. Training a new one.")

        dataset_path = configuration.get("NB_DATASET_PATH")
        if not dataset_path or not Path(dataset_path).is_file():
            raise FileNotFoundError(
                f"Naive Bayes dataset {dataset_path!r} not found. "
                "Run `python download_dataset.py` first."
            )

        nb_model = NaiveBayes()
        nb_model.train(dataset_path)

        if model_path:
            nb_model.save_model(model_path)
            log.info("Saved the trained Naive Bayes model to %s", model_path)

    for _ in range(n_workers):
        pool.add_model("nb", nb_model.copy())

    log.info("Naive Bayes ready with %d workers", n_workers)


def carica_tox(configuration: dict, n_workers: int, pool: ModelPool) -> None:
    """Multilingual toxicity classifier (XLM-R via transformers)."""
    from xaipool_li.toxicity import ToxicityClassifier

    model_name = configuration["TOX_MODEL"]
    log.info("Loading toxicity classifier %s", model_name)

    tox_model = ToxicityClassifier(model_name)

    pool.add_model("tox", tox_model)
    for _ in range(n_workers - 1):
        pool.add_model("tox", tox_model.copy())

    log.info("Toxicity classifier ready with %d workers", n_workers)


def carica_yolo(configuration: dict, n_workers: int, pool: ModelPool) -> None:
    """YOLO (ultralytics) + NudeNet: detection of faces/vehicles and nudity."""
    from xaipool_li.yolo_cv import YoloCV

    model_path = configuration.get("YOLO_PATH")
    if not model_path:
        raise ValueError("No YOLO model path provided in configuration.")

    log.info("Loading YOLO model from %s", model_path)

    yolo_model = YoloCV(model_path, extra_model_paths=configuration.get("YOLO_EXTRA_PATHS"))

    pool.add_model("yolo", yolo_model)
    for _ in range(n_workers - 1):
        pool.add_model("yolo", yolo_model.copy())

    log.info("YOLO ready with %d workers", n_workers)


def carica_vlm_locale(configuration: dict):
    """Builds the **local** VLM (SmolVLM on the process's GPU) and returns it,
    without putting it in the pool: the caller decides how many workers (the
    remote branch, Qwen3-VL on vLLM/pool, is outside this component)."""
    from xaipool_li.vlm import VLM

    model_name = configuration["VLM_MODEL"]
    log.info("Loading local VLM %s", model_name)

    return VLM(
        model_name,
        image_splitting=bool(configuration["VLM_IMAGE_SPLITTING"]),
        image_longest_edge=int(configuration["VLM_LONGEST_EDGE"]) or None,
        safety_check=bool(configuration["VLM_SAFETY_CHECK"]),
    )


# The map of the local text-only/image loaders, by stage name. The VLM is not
# here because its loading (local vs remote) is arbitrated by the caller: use
# `carica_vlm_locale` for the local branch.
CARICATORI = {
    "nb": carica_nb,
    "tox": carica_tox,
    "yolo": carica_yolo,
}
