"""Ollama client for structured answers.

Ollama constrains decoding to a JSON schema passed as ``format``. Some Ollama versions ignore ``format`` when
thinking is switched off (ollama/ollama issue 14645), so every reply is validated and, if it does not parse,
retried once with plain JSON mode. A reply that still fails is returned with ``parse_ok = False``, never guessed.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import ValidationError

from civilrag.generate.schema import ModelAnswer


@dataclass
class LLMReply:
    content: str
    prompt_tokens: int | None
    output_tokens: int | None
    seconds: float


class ChatBackend(Protocol):
    def chat(self, messages: Sequence[dict[str, str]], *, json_schema: dict[str, Any] | None) -> LLMReply: ...


class BackendUnavailable(RuntimeError):
    """The language model server cannot be reached or cannot serve the configured model."""


class OllamaBackend:
    def __init__(
        self,
        model: str,
        *,
        host: str | None = None,
        num_ctx: int = 4096,
        temperature: float = 0.0,
        think: bool | None = False,
        keep_alive: str = "10m",
        max_tokens: int = 768,
        timeout_s: float = 180.0,
    ):
        from ollama import Client  # imported here so tests and retrieval do not need the package

        self.model = model
        # The timeout stops one runaway generation from hanging a whole evaluation run.
        self._client = Client(host=host, timeout=timeout_s) if host else Client(timeout=timeout_s)
        # num_predict caps the output: small models under a JSON grammar sometimes repeat text without end.
        self._options = {"temperature": temperature, "num_ctx": num_ctx, "num_predict": max_tokens}
        self._think = think
        self._keep_alive = keep_alive

    def check_ready(self) -> None:
        """Fail fast, before any question is asked, if Ollama is not running or the model is not pulled."""
        try:
            self._client.show(self.model)
        except ConnectionError as exc:
            raise BackendUnavailable(
                "Ollama is not running. Start the Ollama app (or run `ollama serve`), then try again."
            ) from exc
        except Exception as exc:  # ollama.ResponseError when the model is missing
            raise BackendUnavailable(
                f"Ollama is running but cannot load model {self.model!r}: {exc}. Run `ollama pull {self.model}`."
            ) from exc

    def chat(self, messages: Sequence[dict[str, str]], *, json_schema: dict[str, Any] | None) -> LLMReply:
        started = time.perf_counter()
        response = self._client.chat(
            model=self.model,
            messages=list(messages),
            format=json_schema if json_schema is not None else "json",
            options=self._options,
            think=self._think,
            keep_alive=self._keep_alive,
        )
        return LLMReply(
            content=response.message.content or "",
            prompt_tokens=getattr(response, "prompt_eval_count", None),
            output_tokens=getattr(response, "eval_count", None),
            seconds=time.perf_counter() - started,
        )


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_answer(content: str) -> ModelAnswer | None:
    """Validate a reply against the schema. Tolerates text around the JSON object, nothing else."""
    for candidate in (content, *(_JSON_OBJECT.findall(content) or [])):
        try:
            return ModelAnswer.model_validate(json.loads(candidate))
        except (json.JSONDecodeError, ValidationError, TypeError):
            continue
    return None


def _safe_chat(backend: ChatBackend, messages: Sequence[dict[str, str]], json_schema) -> LLMReply:
    """A failed call (timeout, server error) becomes an unparseable reply instead of an exception."""
    started = time.perf_counter()
    try:
        return backend.chat(messages, json_schema=json_schema)
    except Exception as exc:  # the run must go on; the error text is kept in the reply
        return LLMReply(f"ERROR {type(exc).__name__}: {exc}", None, None, time.perf_counter() - started)


def ask(backend: ChatBackend, messages: Sequence[dict[str, str]]) -> tuple[ModelAnswer | None, LLMReply]:
    """Schema-constrained call, then one retry in plain JSON mode if the reply does not validate.

    A timeout is not retried: it would only double the wait.
    """
    reply = _safe_chat(backend, messages, ModelAnswer.model_json_schema())
    answer = parse_answer(reply.content)
    if answer is None and not reply.content.startswith("ERROR"):
        retry = _safe_chat(backend, messages, None)
        answer = parse_answer(retry.content)
        reply = LLMReply(
            content=retry.content,
            prompt_tokens=retry.prompt_tokens,
            output_tokens=retry.output_tokens,
            seconds=reply.seconds + retry.seconds,
        )
    return answer, reply
