# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

"""Chat-model client for constrained decoding (the LGX client of ai-ask).

Moved here from `ai-ask/src/core/llm_handler.py` to remove the duplicate. It lives
in **xpool-li** (the home of the model clients) and is **lightweight: standard
library only** — no torch, and **no `aicommons`**. Importing `xaipool_li` does not
pull it in (it is exposed lazily, like the heavy models); and this module in turn
imports `ollama` only on the ollama branch. So a host can import `xaipool_li`
without inheriting torch or aicommons.

Three backends, all speaking HTTP in the **external model's response shape
(OpenAI/vLLM) as the reference**: `esterno` (a remote vLLM/OpenAI text model,
PAAI_LLM_CHAT_*), `aipool` (an asynchronous AI-pool gateway) and `ollama` (local).
aipool already answers in OpenAI shape; ollama is aligned (`_ollama_a_openai`). A
single extractor brings all three to `(text, token_in, token_out, duration_ns)`.

**The clients are injected, not imported here.** Building the `esterno`/`aipool`
clients is the one thing that used to tie this module to the host's `aicommons`.
To keep xaipool-li standalone, the host registers a factory with
`imposta_provider_llm(factory)` (parallel to `imposta_osservatore`); in the
`pertineo_agentic` monorepo that factory wraps `aicommons.modelli`/`aicommons.aipool`,
the sole home of that code. Without a provider the `esterno`/`aipool` backends raise
a clear error, while `ollama` works unconfigured. The `llm` extra is therefore
**empty** (kept so `pip install "xpool-li[llm]"` resolves).

Metrics (tokens, duration) do not belong to this package: they are injected with
`imposta_osservatore(fn)`; the host wires its `Statistics` here. Default: no-op.
"""

from __future__ import annotations

import contextvars
import logging
import sqlite3
import os
import time

import base64
import json

from typing import Any, Callable


# -- LLM provider (injectable) ------------------------------------------------
# The `esterno` and `aipool` backends need a chat client (an external vLLM/OpenAI
# model, or the async AI pool). Building those clients is the ONE thing that used
# to tie this package to the host's `aicommons`. To keep xaipool-li standalone
# (stdlib-only, importable without aicommons), the host injects a FACTORY that
# builds them; without it, those two backends raise a clear error, while `ollama`
# keeps working with no injection.
#
# The factory signature is: (kind: str, **kw) -> client, where `kind` is one of:
#   * "esterno"     -> a chat client for the text model (prefix PAAI_LLM_CHAT),
#                      or None if its URL is not configured;
#   * "esterno_vl"  -> a chat client for the vision model (prefix PAAI_LLM_VL),
#                      or None if not configured;
#   * "aipool"      -> an AI-pool client, built with kw `url` and `timeout`.
# The returned client must expose the small interface LLMHandler uses: `.chat(...)`
# and `.modello` (external), or `.chat(model, messages, **params)` and `.status()`
# (aipool). In the monorepo the factory wraps aicommons (modelli/aipool); that is
# where the sole copy of that code lives — no duplication here.
_provider_llm: "Callable[..., Any] | None" = None


def imposta_provider_llm(factory: "Callable[..., Any] | None") -> None:
    """Register (or remove, with None) the factory that builds the LLM clients for
    the `esterno`/`aipool` backends. It keeps the package pure: the model clients
    (and their dependency on the host's aicommons) belong to the app."""
    global _provider_llm
    _provider_llm = factory


def _costruisci_client(kind: str, **kw):
    """Build a backend client via the injected factory, or fail with a message that
    says how to inject it. `ollama` does not go through here."""
    if _provider_llm is None:
        raise RuntimeError(
            f"LLM backend needs a client for {kind!r} but no provider is injected. "
            "Call xaipool_li.imposta_provider_llm(factory) at startup (the monorepo "
            "wires one over aicommons in aiask's llm_handler facade), or use the "
            "'ollama' backend, which needs no provider.")
    return _provider_llm(kind, **kw)


# -- metrics observer (injectable) -------------------------------------------
# ai-ask wires its Statistics here; without injection it is a no-op. Signature:
# (token_in: int, token_out: int, durata_ns: int) -> None.
_osservatore: Callable[[int, int, int], None] | None = None


def imposta_osservatore(fn: Callable[[int, int, int], None] | None) -> None:
    """Register (or remove, with None) the callback that receives the metrics of
    every LLM call. It keeps the package pure: the statistics belong to the app."""
    global _osservatore
    _osservatore = fn


def _osserva(token_in: int, token_out: int, durata_ns: int) -> None:
    if _osservatore is not None:
        _osservatore(token_in, token_out, durata_ns)


# -- per-context trace (for the turn finetuning log) -------------------------
# Messages and raw response before parsing, for the turns without an answer.
_call_trace: contextvars.ContextVar[list[dict]] = contextvars.ContextVar("lgx_call_trace")


def _traccia() -> list[dict]:
    try:
        return _call_trace.get()
    except LookupError:
        traccia: list[dict] = []
        _call_trace.set(traccia)
        return traccia


def reset_call_trace() -> None:
    _call_trace.set([])


def get_call_trace() -> list[dict]:
    return list(_traccia())


def backend_attivo() -> str:
    """The backend `LLMHandler` would use now, with the same rule as the
    constructor: `LGX_LLM_BACKEND` if set, otherwise `esterno` when
    `PAAI_LLM_CHAT_URL` is configured, otherwise `aipool`. Pure: for `/health`,
    without building the client. It does not validate the value (the constructor
    does)."""
    backend = (os.getenv("LGX_LLM_BACKEND") or "").strip().lower()
    if backend:
        return backend
    return "esterno" if (os.getenv("PAAI_LLM_CHAT_URL") or "").strip() else "aipool"


def _response_format(grammar) -> dict | None:
    """Ollama's grammar (`format=`) translated into OpenAI/vLLM's
    `response_format`: a JSON schema becomes constrained decoding, "" no
    constraint."""
    if grammar is None or grammar == "":
        return None
    if isinstance(grammar, str):
        if grammar.strip() == "json":
            return {"type": "json_object"}
        grammar = json.loads(grammar)
    return {
        "type": "json_schema",
        "json_schema": {"name": str(grammar.get("title") or "risposta"), "schema": grammar},
    }


# -- canonical response shape ------------------------------------------------
# The external model (vLLM/OpenAI, via aicommons.modelli) already answers in
# OpenAI shape: it is the reference. aipool answers in the same shape; ollama does
# not, and is translated here. A single extractor brings all three to
# (text, in, out, duration_ns).

def _estrai_openai(risposta: dict, durata_ns: int) -> tuple[str, int, int, int]:
    """From an OpenAI response (choices/usage) to the tuple used by the class.
    It is the external model's shape, used directly without repackaging it."""
    usage = risposta.get("usage") or {}
    scelte = risposta.get("choices") or [{}]
    contenuto = (scelte[0].get("message") or {}).get("content") or ""
    return (contenuto,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            durata_ns)


def _ollama_a_openai(risposta: dict) -> dict:
    """Ollama's response (message/prompt_eval_count/eval_count) rewritten into
    the canonical OpenAI shape, so it goes through the same extractor."""
    messaggio = risposta.get("message") or {}
    return {
        "choices": [{"message": {"role": messaggio.get("role") or "assistant",
                                 "content": messaggio.get("content") or ""}}],
        "usage": {"prompt_tokens": risposta.get("prompt_eval_count") or 0,
                  "completion_tokens": risposta.get("eval_count") or 0},
    }


def _image_mime(b64: str) -> str:
    head = base64.b64decode(b64[:16] + "=" * (-len(b64[:16]) % 4))
    if head.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if head.startswith(b"GIF8"):
        return "image/gif"
    if head.startswith(b"RIFF"):
        return "image/webp"
    return "image/png"


def _to_openai_message(message: dict) -> dict:
    """Message in Ollama format ({"images": [b64]}) -> OpenAI multimodal."""
    images = message.get("images")
    if not images:
        return {"role": message["role"], "content": message["content"]}
    parts = [{"type": "text", "text": message["content"]}]
    for b64 in images:
        parts.append({"type": "image_url",
                      "image_url": {"url": f"data:{_image_mime(b64)};base64,{b64}"}})
    return {"role": message["role"], "content": parts}


class LLMHandler:

    def __init__(self, llm_model: str, system_prompt: str) -> None:

        assert system_prompt is not None, "The system prompt must not be None."
        assert system_prompt != "", "The system prompt must not be empty."

        self.llm_model = llm_model
        self.system_prompt = system_prompt

        # The SQLite prompt cache (default: the working directory).
        cache_db = os.getenv("LGX_CACHE_DB_FILE") or "cached_prompt.db"
        if os.path.dirname(cache_db):
            os.makedirs(os.path.dirname(cache_db), exist_ok=True)
        # check_same_thread=False: the instance is born in a request thread and
        # serves the others (the cursor is used only by the image branch).
        self.conn = sqlite3.connect(cache_db, check_same_thread=False)
        self.cursor = self.conn.cursor()

        # Overall timeout, queue and vLLM cold start included: the pool asks for
        # at least 15 minutes. LGX_OLLAMA_TIMEOUT is read for existing .env files.
        timeout = float(os.getenv("LGX_LLM_TIMEOUT") or os.getenv("LGX_OLLAMA_TIMEOUT") or 60.0 * 15)

        # Model backend: "esterno" (external AI model vLLM/OpenAI via
        # aicommons.modelli, PAAI_LLM_CHAT_*, reference response shape), "aipool"
        # (asynchronous gateway on the A100 server) or "ollama" (local, for
        # development). Without an explicit choice: "esterno" if PAAI_LLM_CHAT_URL
        # is configured, otherwise "aipool".
        self.backend = backend_attivo()
        # Image calls go to a model that accepts them: on the pool the text LLMs
        # (qwen, mistral_nemo) do not read them.
        self.vision_model = os.getenv("LGX_LLM_VISION_MODEL") or "smallvlm"
        max_tokens = os.getenv("LGX_LLM_MAX_TOKENS") or ""
        self.max_tokens = int(max_tokens) if max_tokens.strip() else None

        self.__llm_client = None
        self.__vl_client = None     # backend esterno: client separato per le immagini
        self.__llm = None

        skip = (os.getenv("LGX_SKIP_LLM") or os.getenv("LGX_SKIP_OLLAMA") or "false").lower()
        if skip in ("1", "true", "yes", "on"):
            pass
        elif self.backend == "esterno":
            # External AI model (vLLM/OpenAI). The injected provider builds the
            # client from PAAI_LLM_CHAT_* (URL, MODEL, TRANSPORT, key, timeout);
            # None if the URL is not configured.
            cliente = _costruisci_client("esterno")
            assert cliente is not None, "PAAI_LLM_CHAT_URL must be set when LGX_LLM_BACKEND=esterno."
            self.__llm_client = cliente
            self.__llm = self.__chat_esterno
            logging.info("External model %s via injected provider (PAAI_LLM_CHAT_*)",
                         cliente.modello)
            # Image guard: the external text model does not read images. A second
            # chat client on the VISION model (PAAI_LLM_VL_*), which accepts the
            # same multimodal messages and the constrained schema. Built only if
            # configured; otherwise an image call will say so.
            self.__vl_client = _costruisci_client("esterno_vl")
            if self.__vl_client is not None:
                logging.info("External vision model %s (PAAI_LLM_VL_*)",
                             self.__vl_client.modello)
        elif self.backend == "aipool":
            aipool_url = os.getenv("LGX_AIPOOL_URL", "")
            assert aipool_url != "", "LGX_AIPOOL_URL must be set when LGX_LLM_BACKEND=aipool."
            self.__llm_client = _costruisci_client("aipool", url=aipool_url, timeout=timeout)
            self.__llm = self.__chat_aipool
            try:
                stato = self.__llm_client.status()
                logging.info("AI pool %s reachable, queues: %s", aipool_url, stato.get("queues"))
            except Exception as e:
                # Does not block startup: the pool may come back up after us.
                logging.warning("AI pool %s not reachable at startup: %s", aipool_url, e)
        elif self.backend == "ollama":
            import ollama

            ollama_url = os.getenv("LGX_OLLAMA_URL", "http://localhost:11434/")
            ollama_api = os.getenv("LGX_OLLAMA_KEY", "")
            assert ollama_url != "", "OLLAMA_URL environment variable must be set. Use LGX_OLLAMA_URL to set it."

            headers = {'Authorization': f'Bearer {ollama_api}'} if ollama_api else None
            if not ollama_api:
                logging.warning("Warning: OLLAMA_KEY environment variable is not set. Use LGX_OLLAMA_KEY to set it for authentication.")
            self.__llm_client = ollama.Client(host=ollama_url, timeout=timeout, headers=headers)
            self.__llm = self.__chat_ollama

            response = self.__llm_client.ps()
            for model in response.models:
                logging.info("Ollama model loaded: %s (size %s, vram %s)",
                             model.model, model.size, model.size_vram)
        else:
            raise ValueError(f"invalid LGX_LLM_BACKEND: {self.backend!r} (esterno | aipool | ollama)")

        # create the table if it does not exist
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS prompt_cache (
                prompt TEXT,
                llm_model TEXT,
                configuration TEXT,
                response TEXT,
                token_in INTEGER,
                token_out INTEGER,
                extraction_time INTEGER,
                PRIMARY KEY (prompt, llm_model, configuration)
            )
        ''')

    def __del__(self):
        self.conn.close()

    # -- backend ---------------------------------------------------------------
    # The external model (OpenAI/vLLM) is the reference: it already answers in the
    # canonical shape, used directly (`_estrai_openai`). aipool answers in the
    # same shape; ollama is aligned by translating its response into OpenAI shape
    # (`_ollama_a_openai`). All three therefore go through the same extractor and
    # return (text, token_in, token_out, duration_ns).

    def __chat_esterno(self, messages: list, grammar, configuration: dict, image: bool = False):
        # aicommons.modelli.ClientChat.chat wants the raw JSON schema in `schema`
        # (it wraps it in response_format itself); json_object and no constraint -> None.
        schema = None
        rf = _response_format(grammar)
        if rf and rf.get("type") == "json_schema":
            schema = rf["json_schema"]["schema"]

        extra = dict(configuration)
        if self.max_tokens:
            extra["max_tokens"] = self.max_tokens

        # Image guard: the text model does not read them. With an image the VISION
        # model's client (PAAI_LLM_VL_*) is used; if it is not configured, it is
        # an explicit configuration error, not a wasted call to the text model.
        cliente = self.__llm_client
        if image:
            if self.__vl_client is None:
                raise RuntimeError(
                    "Image call on the external backend without a vision model: "
                    "configure PAAI_LLM_VL_URL / PAAI_LLM_VL_MODEL.")
            cliente = self.__vl_client

        t0 = time.monotonic_ns()
        risposta = cliente.chat(
            [_to_openai_message(m) for m in messages], schema=schema, **extra)
        elapsed = time.monotonic_ns() - t0
        return _estrai_openai(risposta, elapsed)

    def __chat_ollama(self, messages: list, grammar, configuration: dict, image: bool = False):
        t0 = time.monotonic_ns()
        _ret = self.__llm_client.chat(
            model=self.llm_model,
            messages=messages,
            stream=False,
            options=configuration,
            format=grammar,
        )
        elapsed = time.monotonic_ns() - t0
        # Ollama's true duration (`total_duration`) is more precise than the wall
        # clock: use that, falling back to the external measure if absent.
        durata = _ret.get("total_duration") or elapsed
        return _estrai_openai(_ollama_a_openai(_ret), durata)

    def __chat_aipool(self, messages: list, grammar, configuration: dict, image: bool = False):
        params = dict(configuration)
        if self.max_tokens:
            params["max_tokens"] = self.max_tokens
        response_format = _response_format(grammar)
        if response_format:
            params["response_format"] = response_format

        model = self.vision_model if image else self.llm_model
        t0 = time.monotonic_ns()
        result = self.__llm_client.chat(model, [_to_openai_message(m) for m in messages], **params)
        elapsed = time.monotonic_ns() - t0
        return _estrai_openai(result, elapsed)

    def __to_llm_dict__(self, role: str, text: str) -> dict:
        return {"role": role, "content": text}

    def __to__llm_dict_image__(self, role: str, text: str, image_input: str | bytes) -> dict:
        if not os.path.exists(image_input): # Assuming image_path is a base64 string if the file does not exist
            return {
                "role": role,
                "content": text,
                "images": [image_input]  # base64 string, not a path
            }

        with open(image_input, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")
        return {
            "role": role,
            "content": text,
            "images": [image_data]  # base64 string, not a path
        }

    def invoke_llm_constrained(self, prompt: str, class_response: any, context: any) -> dict | str:
        configuration = {'temperature': 0, "top_p": 0.1}
        grammar = class_response

        # if it's not a user defined grammar, convert the passed class to a grammar
        if type(class_response) != str:
            grammar = class_response.model_json_schema(mode='serialization')

        if (context != ""):
            _messages = [
                self.__to_llm_dict__("system", f"{self.system_prompt}\n{context}"),
                self.__to_llm_dict__("user", f"{prompt}"),
            ]
        else:
            _messages = [
                self.__to_llm_dict__("system", f"{self.system_prompt}"),
                self.__to_llm_dict__("user", f"{prompt}"),
            ]

        if self.__llm is None:
            logging.info("LLM calls are skipped. Returning empty string.")
            return ""

        _ret, token_in, token_out, extraction_time = self.__llm(_messages, grammar, configuration)

        # The trace before parsing (see reset/get_call_trace).
        trace = {
            "model": self.llm_model,
            "messages": _messages,
            "raw_response": _ret,
            "parse_ok": None,
        }
        _traccia().append(trace)

        try:
            _osserva(token_in, token_out, extraction_time)

            print("LLM Response: ", _ret)

            if type(class_response) != str:
                parsed = class_response.model_validate_json(_ret)
                trace["parse_ok"] = True
                return parsed

            trace["parse_ok"] = True
            return _ret
        except Exception:
            trace["parse_ok"] = False
            logging.error("Error during inference", exc_info=True)
            return None

    def invoke_llm_constrained_image(self, prompt: str, class_response: any, context: any, image_path: str|bytes) -> dict | str:
        configuration = {'temperature': 0, "top_p": 0.1}
        grammar = class_response

        # if it's not a user defined grammar, convert the passed class to a grammar
        if type(class_response) != str:
            grammar = class_response.model_json_schema(mode='serialization')

        if (context != ""):
            _messages = [
                self.__to_llm_dict__("system", f"{self.system_prompt}\n{context}"),
                self.__to__llm_dict_image__("user", f"{prompt}", image_path),
            ]
        else:
            _messages = [
                self.__to_llm_dict__("system", f"{self.system_prompt}"),
                self.__to__llm_dict_image__("user", f"{prompt}", image_path),
            ]

        self.cursor.execute('SELECT response, token_in, token_out, extraction_time FROM prompt_cache WHERE prompt = ? and llm_model = ? and configuration = ?', (str(_messages), self.llm_model, str(configuration)))
        row = self.cursor.fetchone()

        if row:
            _osserva(row[1], row[2], row[3])
            try:
                return class_response.model_validate_json(row[0])
            except Exception as e:
                logging.error(e)
                return ""

        if self.__llm is None:
            logging.info("LLM calls are skipped. Returning empty string.")
            return ""

        _ret, token_in, token_out, extraction_time = self.__llm(_messages, grammar, configuration, image=True)

        try:
            self.cursor.execute('INSERT INTO prompt_cache (prompt, llm_model, configuration, response, token_in, token_out, extraction_time) VALUES (?, ?, ?, ?, ?, ?, ?)', (str(_messages), self.llm_model, str(configuration), _ret, token_in, token_out, extraction_time ))
            self.conn.commit()

            if type(class_response) != str:
                return class_response.model_validate_json(_ret)

            return _ret
        except Exception:
            logging.error("Error during inference", exc_info=True)
            return None
