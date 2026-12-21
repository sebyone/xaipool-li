<!--
SPDX-License-Identifier: MPL-2.0
Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
-->

# xaipool-li — reference guide

Usage reference for the `xaipool_li` package. For the big picture see
[`xaipool-li-overview.md`](xaipool-li-overview.md) and the [`../README.md`](../README.md)
(hardware/software prerequisites).

## Import

```python
from xaipool_li import (
    ModelPool, Lease, PoolStats, PoolExhausted,     # concorrenza
    dispositivo, cuda_funziona,                      # device
    TARGET_CLASSES, NUDITY_CLASSES,                  # classi dei rilevatori
    COHERENCE_PROMPT, COHERENCE_PROMPTS,             # prompt del VLM
    RECENSIONE_PROMPT, SAFETY_PROMPT, TESTO_LEGGIBILE_PROMPT,
    carica_nb, carica_tox, carica_yolo, carica_vlm_locale, CARICATORI,
    modelli_disponibili, modello_per, ModelloInfo, MODELLI,          # catalogo (leggero)
    LLMHandler, imposta_osservatore,                                 # LLM client (pigro)
    reset_call_trace, get_call_trace, backend_attivo,
    NaiveBayes, normalize, ToxicityClassifier, YoloCV, VLM, DEVICE,  # modelli (pigri)
)
```

Both the heavy models and the `LLMHandler` client are exposed **lazily** (PEP
562): naming a model symbol pulls torch/transformers/… only on first use, and
naming an `LLMHandler` symbol pulls `aicommons` (the `llm` extra) only on first
use. Importing the package, or taking any light symbol above, loads neither.

## ModelPool

```python
pool = ModelPool()
pool.add_model(name, model)          # aggiunge un'istanza allo stadio `name`
pool.has(name) -> bool               # lo stadio ha almeno un'istanza?
pool.size(name) -> int               # quante istanze
with pool.lease(name, timeout=None) as lease:   # presta un worker; sempre restituito
    risultato = lease.model.<metodo>(...)
pool.stats() -> dict                 # snapshot per stadio (code, attese)
pool.reset_stats()
```

- `lease(name, timeout)`: context manager. If no worker frees up within
  `timeout`, it raises **`PoolExhausted(name, waited)`** (the caller translates it
  into whatever response it prefers, e.g. a "too busy"). On exit the instance
  always goes back into the queue, even on exception.
- `Lease`: carries `lease.model` (the lent instance) and `lease.waited_ms` (the queue
  wait, separate from inference time).
- `PoolStats` / `pool.stats()`: per-stage counters (snapshot via `.snapshot()`).

> The pool's queue **is** the concurrency limiter: N instances per stage =
> at most N requests in inference on that stage at once.

## Device

```python
dispositivo() -> "cuda" | "cpu"      # "cuda" solo se una prova reale riesce
cuda_funziona() -> bool              # la prova reale (non solo is_available())
```

## Loaders

They build the model and put **N instances** into the pool (`copy()` shares the
weights):

```python
carica_nb(configuration: dict, n_workers: int, pool: ModelPool) -> None
carica_tox(configuration: dict, n_workers: int, pool: ModelPool) -> None
carica_yolo(configuration: dict, n_workers: int, pool: ModelPool) -> None
carica_vlm_locale(configuration: dict)      # ritorna il modello; lo stadio lo arbitra il servizio
CARICATORI                                   # mappa nome-stadio -> caricatore
```

`carica_nb/tox/yolo` write directly into the pool. `carica_vlm_locale`
**returns** the model, because the service arbitrates local-vs-remote:
`pool.add_model("vlm", carica_vlm_locale(config))`.

## Typical use

```python
from xaipool_li import ModelPool, carica_nb, carica_tox, carica_yolo, carica_vlm_locale

pool = ModelPool()
carica_nb(config, n_workers, pool)
carica_tox(config, n_workers, pool)
carica_yolo(config, n_workers, pool)
pool.add_model("vlm", carica_vlm_locale(config))     # ramo locale

with pool.lease("tox", timeout=5.0) as lease:
    punteggio = lease.model.score(testo)
```

## Models (lazy)

| symbol | file | role |
|---|---|---|
| `NaiveBayes`, `normalize` | `naive_bayes.py` | text classifier (sklearn/TF-IDF); `normalize` is also used by the rules |
| `ToxicityClassifier` | `toxicity.py` | multilingual toxicity (XLM-R) |
| `YoloCV` | `yolo_cv.py` | detection (YOLO) + nudity (NudeNet) + blurring (OpenCV) |
| `VLM`, `DEVICE` | `vlm.py` | local vision (SmolVLM, `AutoModelForVision2Seq`) |
| `TARGET_CLASSES`, `NUDITY_CLASSES` | `classi.py` | detector labels (lightweight constants) |
| `*_PROMPT`, `COHERENCE_PROMPTS` | `vlm_prompt.py` | VLM prompts (reusable also for an equivalent remote VLM) |

## LLM client (lazy)

`LLMHandler` (`llm.py`) is a **lightweight** constrained-decoding chat client:
standard library plus `aicommons` only, **no torch**. It is exposed lazily, like
the models, so importing `xaipool_li` does not pull in `aicommons` — that package
(the `llm` extra) is needed only to actually use the client.

```python
from xaipool_li import LLMHandler

handler = LLMHandler()                       # backend da LGX_LLM_BACKEND: esterno|aipool|ollama
risposta = handler.chat(messaggi, schema=…)  # decodifica vincolata allo schema
```

It carries an SQLite cache and a finetuning call-trace. The trace helpers are
exposed alongside it: `imposta_osservatore`, `reset_call_trace`,
`get_call_trace`, `backend_attivo`. The `esterno`/`aipool`/`ollama` backends
share the external model's OpenAI/vLLM response shape as the reference (ollama is
translated into it); image calls on the `esterno` backend use a separate vision
client (`PAAI_LLM_VL_*`).

## The models served (versions and sources)

Which weights each stage runs, with the **code default** and the **source**. The
actual model is chosen by the app via the `configuration: dict` (the component does not
read the environment): the values here are the defaults of `toxicity.py`/`vlm.py` and,
where different, what **`aiasm`** sets in its `config.json`.

| stage | model | version | source | device |
|---|---|---|---|---|
| `nb` | TF-IDF + Multinomial Naive Bayes (`scikit-learn`) | trained in place (no weights downloaded) | dataset via `aiasm/tools/download_dataset.py` | always CPU |
| `tox` | XLM-RoBERTa large, multilingual toxicity | `textdetox/xlmr-large-toxicity-classifier` (rev. `main`) | [huggingface.co/textdetox/xlmr-large-toxicity-classifier](https://huggingface.co/textdetox/xlmr-large-toxicity-classifier) | always CPU |
| `yolo` | YOLO11n — people, vehicles | `yolo11n.pt` (Ultralytics, latest published) | [github.com/ultralytics/assets](https://github.com/ultralytics/assets/releases) (downloaded by name by `ultralytics`) | GPU if usable, otherwise CPU |
| `yolo`/nudity | NudeNet — explicit nudity | `NudeDetector` (default of the `nudenet` package) | [github.com/notAI-tech/NudeNet](https://github.com/notAI-tech/NudeNet) | CPU |
| `vlm` local | SmolVLM-Instruct | component default **`HuggingFaceTB/SmolVLM-256M-Instruct`**; `aiasm` configures **`…/SmolVLM-500M-Instruct`** (`VLM_MODEL`) | [256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) · [500M](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) | GPU if usable, otherwise CPU |

The weights are downloaded the first time into the HuggingFace cache (`HF_HOME`). To
**obtain and prepare them for your hardware** (torch/CUDA build prerequisites per
card, one subdirectory per model with its preparation script) see
[`../server/`](../server/) — with the **reference** profile on the Tesla V100
([`../server/nvidia-volta/`](../server/nvidia-volta/)).

### Listing them at runtime (`modelli_disponibili`)

This same table is exposed **as data**, for a health-check or a configuration UI, by
`xaipool_li.modelli_disponibili()` (module `modelli.py`). It is **lightweight**:
importing and calling it does **not** load torch or the weights — consistent with the
package's lazy exposure. It returns a list of serializable dicts (one per stage:
`stadio`, `descrizione`, `modello`, `fonte`, `device`, `dipendenze`,
`nel_pool`, `chiave_config`, `caricabile`, `note`).

```python
from xaipool_li import modelli_disponibili, modello_per

modelli_disponibili()                      # i 4 stadi dichiarati, coi default
modelli_disponibili(config=cfg)            # `modello` riflette VLM_MODEL/TOX_MODEL… se dati
modelli_disponibili(solo_caricabili=True)  # solo quelli le cui dipendenze sono importabili qui
modello_per("tox")                         # la riga (ModelloInfo) di un singolo stadio
```

- `config`: the same `configuration: dict` as the loaders; when a key
  (`VLM_MODEL`, `TOX_MODEL`, …) is set, the `modello` field shows the value
  **configured by the app** instead of the component default.
- `solo_caricabili`: keeps only the stages whose Python dependencies turn out to be
  importable *here and now* (it tries only the `import`, it does not load weights or
  touch the GPU): it is "what would actually start on this machine".
- `caricabile` (field of each item): the same check, for every stage.

Mind the two different "available": `modelli_disponibili` is the **component's
catalog** (what xpool-li *knows how to* serve); the stages **actually loaded into the
pool** in this process are given instead by `ModelPool.stadi_caricati()`.

## Configuration

The loaders receive a `configuration: dict` passed by the application (they do not
read the environment here): it carries the weight/model paths and the parameters of each
stage. `HF_HOME` (the HuggingFace weights cache) should be pointed at a large disk;
set it in the environment of the process that loads the models (a startup via
`screen … bash -c` does not read `.bashrc`, so pass it explicitly).

## Dependencies

The **core** (pool, device, detector classes, VLM prompts, catalog) is **standard
library only**. Each model stage and the LLM client are **optional extras** in
[`../pyproject.toml`](../pyproject.toml) — install only what you use:

```bash
pip install .            # core only (stdlib)
pip install ".[nb]"      # + Naive Bayes
pip install ".[tox]"     # + toxicity (XLM-R)
pip install ".[yolo]"    # + YOLO + NudeNet + OpenCV
pip install ".[vlm]"     # + SmolVLM
pip install ".[llm]"     # + LLMHandler (pulls aicommons from the monorepo)
pip install ".[all]"     # everything
```

The torch-based extras (`tox`/`yolo`/`vlm`) default to a CUDA build of torch
`>=2.6`; for CPU-only or Blackwell GPUs install torch yourself first (see
[`../server/`](../server/)). The `llm` extra pulls `aicommons` from the
`pertineo_agentic` monorepo (it has no standalone repo). The component imports
every stage's dependency **lazily**, so an app that skips a stage pays nothing.
[`../requirements.in`](../requirements.in) pins the same set for an application
that prefers a single flat install over the extras.
