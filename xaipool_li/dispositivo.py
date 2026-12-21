# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

import logging
from functools import lru_cache

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def cuda_funziona() -> bool:
    """Is CUDA really usable? is_available() returns True even when the torch
    build has no kernels for the GPU (V100, sm_70): so we try an operation.

    torch is an optional extra: on a core-only install it is absent, which is a
    clean "no GPU" — fall back to CPU rather than raising."""
    try:
        import torch
    except ModuleNotFoundError:
        return False

    if not torch.cuda.is_available():
        return False
    try:
        (torch.zeros(1, device="cuda") + 1).cpu()
        return True
    except Exception as error:
        logger.warning(f"CUDA not usable, using CPU: {error}")
        return False


def dispositivo() -> str:
    return "cuda" if cuda_funziona() else "cpu"
