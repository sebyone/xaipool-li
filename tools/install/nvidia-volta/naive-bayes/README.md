<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# nvidia-volta/naive-bayes/ — `nb` stage

The cheap text pre-filter: **TF-IDF + Multinomial Naive Bayes** (scikit-learn). It is
not a weight to download: it is **trained locally** from a dataset, then saved.

| field | value |
|---|---|
| stage | `nb` |
| type | TF-IDF + Multinomial Naive Bayes (`scikit-learn`) |
| data source | real corpora downloaded by the host app's `download_dataset.py` (writes the train/eval CSVs in `aiasm/data/`) |
| artifact | `aiasm/data/nb_model.joblib` (`NB_PATH` path in aiasm's config) |
| device | **always CPU** (even on V100) |
| `xaipool_li` class | `NaiveBayes` (`naive_bayes.py`) |

## How it is obtained

The model **does not exist until you train it**: the first startup of `aiasm` does it
from `NB_DATASET_PATH` if `NB_PATH` is missing, but it is better to prepare it
beforehand.

```bash
# from the host app's venv (default: aiasm's)
VENV=../../../../../aiasm/.venv ./prepara.sh
```

The script downloads the dataset (`download_dataset.py`) and **trains** the Naive
Bayes, saving `data/nb_model.joblib`. It is idempotent: if the artifact is already
there, it does not retrain (pass `FORCE=1` to redo it).

## V100 notes

None: `nb` runs on CPU, independent of CUDA/torch. It is the first filter of the
cascade (~16 ms), ahead of the costly models.
