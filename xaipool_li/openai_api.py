# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

"""A real **OpenAI-shaped interface, in-process** — no HTTP.

The OpenAI *protocol* (a `chat.completions.create(model=…, messages=…)` call that
returns `choices[0].message.content` and a `usage` block) is a convenient, familiar
contract. This module offers exactly that shape, but served **inside the process**:
a call leases a worker from the `ModelPool`, runs the model, and returns an
OpenAI-shaped object. There is no socket, no serialization round-trip.

Concurrency is the pool's: every model admits as many simultaneous calls as it has
instances (`n_workers`, i.e. `pool.size(model)`), and the pool's queue is the
limiter — several threads can call `create(...)` on the same or different models at
once, each lease taken and returned around the inference. When a model is saturated
and no worker frees up within `timeout`, the call raises `CapacityError` (the
in-process analogue of a 429), never hangs.

Each model is bridged to the chat semantics by a small **adapter**
(`ADATTATORI`): it reads the request (the last user message, any image parts) and
shapes the model's native output (`tox.score`, `nb.classify`, `yolo.detect`,
`vlm.moderate`, …) into an OpenAI `choice`. The structured result is always placed
in `message.content` as a JSON string (so the response is OpenAI-valid), and also
exposed parsed on `message.parsed` for convenience. The remote `llm` model is a
pass-through to `LLMHandler`.

**Per-action accounting.** Every call carries a `usage` block and `waited_ms` (the
queue wait), and the pool tracks wait/busy time per stage (`pool.stats()`). Token
counts are **honest**: `usage.estimated` is `False` only where a real tokenizer
backs the count (`tox` via its XLM-R tokenizer) — elsewhere (`nb` TF-IDF, `yolo`
has no tokens, the `vlm` estimate) it is `True`. The LLM's *exact* token counts
flow to the metrics observer (`imposta_osservatore`), not into this estimate.

Import stays light: this module is standard library only. Adapters touch torch /
PIL only through the already-loaded model instance at call time, and image decoding
imports PIL lazily — so `import xaipool_li.openai_api` pulls nothing heavy.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from xaipool_li.pool import ModelPool, PoolExhausted


# ---------------------------------------------------------------------------
# Errors (OpenAI-like)
# ---------------------------------------------------------------------------
class OpenAIAPIError(Exception):
    """Base error for the in-process OpenAI-shaped API."""


class ModelNotFound(OpenAIAPIError):
    """No model (pool stage or routed backend) is registered under this name."""

    def __init__(self, model: str, known: list[str]):
        super().__init__(f"model {model!r} not found; known: {', '.join(known) or '(none)'}")
        self.model = model
        self.known = known


class CapacityError(OpenAIAPIError):
    """No worker became free before the timeout — the in-process analogue of a 429.

    Carries `name` (the model) and `waited` (seconds), like `PoolExhausted`."""

    def __init__(self, name: str, waited: float):
        super().__init__(f"model {name!r} is at capacity (no free worker after {waited:.2f}s)")
        self.name = name
        self.waited = waited


# ---------------------------------------------------------------------------
# Response objects (OpenAI-shaped, lightweight)
# ---------------------------------------------------------------------------
@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    # True when the token counts are an estimate (a stage with no real tokenizer),
    # False when they come from a real tokenizer (tox) or the LLM backend. This
    # keeps the `usage` honest: only the LLM and the tokenizer-backed stages report
    # exact token counts.
    estimated: bool = False

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated": self.estimated,
        }


@dataclass
class Message:
    role: str
    content: str                      # always a string (OpenAI-valid), JSON for structured results
    parsed: Any = None                # the structured result already parsed (convenience, not OpenAI)

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class Choice:
    index: int
    message: Message
    finish_reason: str = "stop"

    def to_dict(self) -> dict:
        return {"index": self.index, "message": self.message.to_dict(),
                "finish_reason": self.finish_reason}


@dataclass
class ChatCompletion:
    """The OpenAI chat.completions object, in-process. Access it like the SDK:
    `resp.choices[0].message.content`, `resp.usage.total_tokens`."""

    model: str
    choices: list[Choice]
    usage: Usage
    id: str = ""
    object: str = "chat.completion"
    created: int = 0
    # in-process extras (not in the OpenAI schema): how long the lease waited.
    waited_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "object": self.object,
            "created": self.created,
            "model": self.model,
            "choices": [c.to_dict() for c in self.choices],
            "usage": self.usage.to_dict(),
        }

    # Make it behave like a dict too, for callers that expect the raw shape.
    def __getitem__(self, key):
        return self.to_dict()[key]


# ---------------------------------------------------------------------------
# Message helpers
# ---------------------------------------------------------------------------
def _ultimo_testo_utente(messages: list[dict]) -> str:
    """The text of the last user message. Supports both the plain string content
    and the OpenAI content-parts list (`[{"type":"text","text":...}, ...]`)."""
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [p.get("text", "") for p in content
                     if isinstance(p, dict) and p.get("type") in ("text", "input_text")]
            return "\n".join(t for t in parts if t)
    return ""


def _system_concat(messages: list[dict]) -> str:
    """All system messages joined (for a prompt the adapter may need)."""
    out = []
    for m in messages:
        if m.get("role") == "system":
            c = m.get("content")
            if isinstance(c, str):
                out.append(c)
    return "\n".join(out)


def _estrai_immagine(messages: list[dict]):
    """Return a PIL.Image from the last user message, or None.

    Accepts: a non-OpenAI escape hatch `{"type":"image","image":<PIL.Image>}`; an
    OpenAI `image_url` part whose url is a `data:` base64 URL; or raw bytes under
    `{"type":"input_image","image_bytes":<bytes>}`. PIL is imported lazily, only
    when an image is actually present, so the module stays importable without it."""
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if not isinstance(content, list):
            return None
        for p in content:
            if not isinstance(p, dict):
                continue
            tipo = p.get("type")
            if tipo == "image" and p.get("image") is not None:
                return p["image"]                       # already a PIL.Image (escape hatch)
            if tipo in ("image_url",) and isinstance(p.get("image_url"), dict):
                url = p["image_url"].get("url", "")
                if url.startswith("data:") and "base64," in url:
                    raw = base64.b64decode(url.split("base64,", 1)[1])
                    return _bytes_a_pil(raw)
            if tipo == "input_image" and p.get("image_bytes") is not None:
                return _bytes_a_pil(p["image_bytes"])
        return None
    return None


def _bytes_a_pil(raw: bytes):
    from io import BytesIO
    from PIL import Image                                # lazy: only when an image is passed
    return Image.open(BytesIO(raw)).convert("RGB")


def _conteggio_token_approssimato(testo: str) -> int:
    """A rough token estimate for stages that have no real tokenizer exposed here
    (so `usage` is populated, not left at zero). ~4 chars per token. Marked
    `estimated=True` in the usage, so callers never mistake it for an exact count."""
    return max(1, len(testo) // 4) if testo else 0


def _conteggio_token_reale(model, testo: str) -> int | None:
    """The real token count, if the model exposes a HuggingFace tokenizer
    (`model.tokenizer`). Returns None when there is no tokenizer to use — the
    caller then falls back to the estimate. Never raises."""
    tok = getattr(model, "tokenizer", None)
    if tok is None or not testo:
        return None
    try:
        ids = tok(testo).get("input_ids")
        if ids and isinstance(ids[0], list):      # batched shape [[...]]
            ids = ids[0]
        return len(ids) if ids is not None else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Adapters: model instance + request -> (content_obj, usage)
# ---------------------------------------------------------------------------
# An adapter receives the leased model, the messages, and the extra params, and
# returns (risultato, usage): `risultato` is any JSON-serializable object placed in
# message.content (as JSON) and on message.parsed; `usage` is a Usage.
Adapter = Callable[[Any, list[dict], dict], "tuple[Any, Usage]"]


def _adatta_tox(model, messages: list[dict], extra: dict) -> tuple[Any, Usage]:
    testo = _ultimo_testo_utente(messages)
    score = model.score(testo)
    # tox exposes the XLM-R tokenizer: use it for a real prompt-token count.
    reale = _conteggio_token_reale(model, testo)
    tok = reale if reale is not None else _conteggio_token_approssimato(testo)
    return {"model": "tox", "score": score, "toxic": score >= extra.get("threshold", 0.5)}, \
        Usage(prompt_tokens=tok, completion_tokens=0, total_tokens=tok,
              estimated=reale is None)


def _adatta_nb(model, messages: list[dict], extra: dict) -> tuple[Any, Usage]:
    testo = _ultimo_testo_utente(messages)
    score, worst = model.classify(testo)
    # NB is TF-IDF: there is no token notion, so the count is an estimate.
    tok = _conteggio_token_approssimato(testo)
    return {"model": "nb", "score": score, "worst_segment": worst,
            "toxic": score >= extra.get("threshold", 0.5)}, \
        Usage(prompt_tokens=tok, completion_tokens=0, total_tokens=tok, estimated=True)


def _adatta_yolo(model, messages: list[dict], extra: dict) -> tuple[Any, Usage]:
    image = _estrai_immagine(messages)
    if image is None:
        raise OpenAIAPIError("the 'yolo' model needs an image in the user message "
                             "(content part type 'image'/'image_url'/'input_image').")
    # yolo works on a numpy/cv2 frame; accept a PIL image and hand its array over.
    frame = _pil_a_frame(image)
    detections = model.detect(frame)
    out = [{"label": lbl, "confidence": conf, "box": list(box)}
           for (lbl, conf, box) in detections]
    # A vision detector has no token notion: report the detection count, not tokens.
    return {"model": "yolo", "detections": out, "count": len(out)}, \
        Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0, estimated=True)


def _pil_a_frame(image):
    import numpy as np                                   # lazy
    arr = np.asarray(image)                              # RGB HxWx3
    return arr[:, :, ::-1].copy() if arr.ndim == 3 else arr   # cv2 wants BGR


def _adatta_vlm(model, messages: list[dict], extra: dict) -> tuple[Any, Usage]:
    image = _estrai_immagine(messages)
    if image is None:
        raise OpenAIAPIError("the 'vlm' model needs an image in the user message.")
    prompt = _ultimo_testo_utente(messages) or _system_concat(messages)
    stile = extra.get("stile", "descrittivo")
    verdict = model.moderate(image, prompt, stile=stile)
    # The local VLM does not surface token counts here: estimate the prompt side.
    reale = _conteggio_token_reale(model, prompt)
    tok = reale if reale is not None else _conteggio_token_approssimato(prompt)
    return {"model": "vlm", "verdict": verdict}, \
        Usage(prompt_tokens=tok, completion_tokens=0, total_tokens=tok,
              estimated=reale is None)


# The built-in adapters for the pool stages. A host can extend/override this map.
ADATTATORI: dict[str, Adapter] = {
    "tox": _adatta_tox,
    "nb": _adatta_nb,
    "yolo": _adatta_yolo,
    "vlm": _adatta_vlm,
}


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------
class _Completions:
    def __init__(self, parent: "InProcessAI"):
        self._parent = parent

    def create(self, *, model: str, messages: list[dict],
               response_format: dict | None = None,
               timeout: float | None = None, **extra) -> ChatCompletion:
        return self._parent._create(model, messages, response_format, timeout, extra)


class _Chat:
    def __init__(self, parent: "InProcessAI"):
        self.completions = _Completions(parent)


class InProcessAI:
    """An OpenAI-shaped client served **in-process** from a `ModelPool`.

    >>> client = InProcessAI(pool)
    >>> r = client.chat.completions.create(
    ...     model="tox",
    ...     messages=[{"role": "user", "content": "some text"}],
    ... )
    >>> r.choices[0].message.content      # JSON: {"model":"tox","score":...}
    >>> r.choices[0].message.parsed       # {"model":"tox","score":...} already parsed
    >>> r.usage.total_tokens

    Concurrency: `create` leases a worker for `model` from the pool (so N instances
    = N simultaneous calls allowed on that model) and always returns it. On
    saturation it raises `CapacityError` after `timeout`. Call it from many threads.

    `llm` routes to an injected `LLMHandler` (remote, OpenAI-shaped already):
    pass it as `llm=` or register another router with `registra_modello`.
    """

    def __init__(self, pool: ModelPool, *, llm: Any = None,
                 adattatori: dict[str, Adapter] | None = None,
                 default_timeout: float | None = None):
        self.pool = pool
        self.default_timeout = default_timeout
        # start from the built-ins; a caller may override or add.
        self._adattatori: dict[str, Adapter] = dict(ADATTATORI)
        if adattatori:
            self._adattatori.update(adattatori)
        # routed (non-pool) models, e.g. the remote llm. name -> callable(messages, extra) -> ChatCompletion
        self._router: dict[str, Callable[[list[dict], dict], ChatCompletion]] = {}
        if llm is not None:
            self.registra_llm(llm)
        self.chat = _Chat(self)

    # -- registration ---------------------------------------------------------
    def registra_adattatore(self, model: str, adapter: Adapter) -> None:
        """Register (or override) the adapter for a pool stage."""
        self._adattatori[model] = adapter

    def registra_modello(self, model: str,
                         handler: Callable[[list[dict], dict], ChatCompletion]) -> None:
        """Register a routed (non-pool) model: `handler(messages, extra)` returns a
        ChatCompletion. Used for remote backends reached outside the pool."""
        self._router[model] = handler

    def registra_llm(self, llm: Any, nome: str = "llm") -> None:
        """Route `model="llm"` to an `LLMHandler`-like object (remote, OpenAI-shaped).

        The handler calls `llm.invoke_llm_constrained(prompt, class_response, context)`
        and wraps the result in a ChatCompletion. `response_format` with a JSON schema
        constrains the decoding; otherwise the output is a free string."""
        def _handler(messages: list[dict], extra: dict) -> ChatCompletion:
            prompt = _ultimo_testo_utente(messages)
            context = _system_concat(messages)
            class_response = extra.get("_grammar")        # a pydantic class or grammar str, or ""
            if class_response is None:
                class_response = extra.get("response_schema") or ""
            t0 = time.monotonic_ns()
            risultato = llm.invoke_llm_constrained(prompt, class_response, context)
            _ = time.monotonic_ns() - t0
            content = risultato if isinstance(risultato, str) else json.dumps(risultato, ensure_ascii=False)
            msg = Message(role="assistant", content=content,
                          parsed=risultato if not isinstance(risultato, str) else None)
            # The LLM's EXACT token counts (token_in/token_out) flow to the metrics
            # observer (imposta_osservatore), not back through this return value, so
            # the usage here is a prompt-side estimate, marked as such. Wire
            # imposta_osservatore for exact per-call LLM token accounting.
            tok = _conteggio_token_approssimato(prompt)
            return ChatCompletion(
                model=getattr(llm, "llm_model", nome),
                choices=[Choice(index=0, message=msg)],
                usage=Usage(prompt_tokens=tok, total_tokens=tok, estimated=True),
                created=int(time.time()),
            )
        self._router[nome] = _handler

    def modelli(self) -> list[str]:
        """Every model this client can serve: the pool stages that have an adapter
        and are loaded, plus the routed models."""
        pool_models = [m for m in self._adattatori if self.pool.has(m)]
        return sorted(set(pool_models) | set(self._router))

    def istanze(self, model: str) -> int:
        """How many simultaneous calls `model` admits (pool instances; routed
        models report 0 here — their concurrency is the remote host's)."""
        return self.pool.size(model)

    # -- the call -------------------------------------------------------------
    def _create(self, model: str, messages: list[dict],
                response_format: dict | None, timeout: float | None,
                extra: dict) -> ChatCompletion:
        if timeout is None:
            timeout = self.default_timeout
        # carry response_format through to the adapters/router under a private key.
        if response_format is not None:
            extra = {**extra, "response_format": response_format}

        # routed (non-pool) model: no lease, the remote host handles concurrency.
        if model in self._router:
            return self._router[model](messages, extra)

        adapter = self._adattatori.get(model)
        if adapter is None or not self.pool.has(model):
            raise ModelNotFound(model, self.modelli())

        try:
            with self.pool.lease(model, timeout=timeout) as lease:
                risultato, usage = adapter(lease.model, messages, extra)
                waited_ms = lease.waited_ms
        except PoolExhausted as e:
            raise CapacityError(e.name, e.waited) from None

        content = risultato if isinstance(risultato, str) else json.dumps(risultato, ensure_ascii=False)
        msg = Message(role="assistant", content=content,
                      parsed=None if isinstance(risultato, str) else risultato)
        return ChatCompletion(
            model=model,
            choices=[Choice(index=0, message=msg)],
            usage=usage,
            created=int(time.time()),
            waited_ms=waited_ms,
        )
