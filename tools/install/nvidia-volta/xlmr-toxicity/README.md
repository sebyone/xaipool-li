<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# nvidia-volta/xlmr-toxicity/ — `tox` stage

The second opinion on text: **XLM-RoBERTa large** multilingual for toxicity (dialect,
paraphrases that the Naive Bayes misses).

| field | value |
|---|---|
| stage | `tox` |
| model | **`textdetox/xlmr-large-toxicity-classifier`** |
| version | revision `main` (the package does not pin a revision) |
| source | [huggingface.co/textdetox/xlmr-large-toxicity-classifier](https://huggingface.co/textdetox/xlmr-large-toxicity-classifier) |
| weight | ~1.1 GB (fp32 ~2.2 GB on disk); downloaded into the `HF_HOME` cache |
| device | **always CPU** (even on V100) |
| `xaipool_li` class | `ToxicityClassifier` (`toxicity.py`, default `DEFAULT_MODEL`) |

The name is configurable by the app (`TOX_MODEL` in aiasm's config); the code default
is the one above.

## How it is obtained

```bash
# from the host app's venv (default: aiasm's)
VENV=../../../../../aiasm/.venv ./prepara.sh
```

The script **pre-downloads** the tokenizer and weights into the HuggingFace cache, so
the first startup does not pull them on the fly. Idempotent: if they are already in
cache, HuggingFace does not re-download. For a different model: `TOX_MODEL=<repo>
./prepara.sh`.

## V100 notes

`tox` runs **on CPU** by choice (XLM-R large on CPU is fast enough for a pre-filter and
leaves the V100's VRAM to YOLO and the VLM). No CUDA constraint: only the disk space
for the weights matters (`HF_HOME` on a large disk).
