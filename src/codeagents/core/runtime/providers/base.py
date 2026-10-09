"""Provider protocol and the plumbing every adapter shares.

A provider turns a :class:`ModelProfile` + OpenAI-format ``messages`` into the
normalized event stream the agent loop consumes::

    {"type": "delta", "content": str}
    {"type": "thinking", "content": str}
    {"type": "tool_call_start", "index": int, "name": str}
    {"type": "tool_call_delta", "index": int, "delta": str, "name": str}
    {"type": "tool_call", "name": str, "arguments": str}   # JSON string
    {"type": "context_usage", "prompt_tokens": int, "completion_tokens": int,
     "total_tokens": int, "context_window": int}
    {"type": "error", "message": str}
    {"type": "done"}

Errors inside a stream are yielded, never raised; non-streaming calls raise
:class:`RuntimeErrorWithHint`.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from codeagents.core.config import ModelProfile, ProviderConfig
from codeagents.core.schemas import (
    AssistantMessage,
    Chat,
    FunctionSpec,
    InferenceResponse,
    TextContent,
)
from codeagents.observability.runtime_log import RuntimeRequestLogEntry, RuntimeRequestLogger


class RuntimeErrorWithHint(RuntimeError):
    pass


@dataclass(frozen=True)
class ChatResult:
    content: str
    elapsed_seconds: float
    raw: dict[str, Any]


@runtime_checkable
class Provider(Protocol):
    """What the agent needs from an inference endpoint."""

    config: ProviderConfig

    def chat(
        self, *, model: ModelProfile, chat: Chat, reasoning_effort: str | None = None
    ) -> str: ...

    def chat_with_metrics(
        self,
        *,
        model: ModelProfile,
        chat: Chat,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> ChatResult: ...

    def chat_stream(
        self,
        *,
        model: ModelProfile,
        chat: Chat | None = None,
        messages: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        tools: list[FunctionSpec] | None = None,
        tool_schemas: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> Generator[dict[str, Any], None, None]: ...

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]: ...

    def list_models(self) -> list[str]: ...

    def loaded_context_length(self, model_name: str) -> int | None: ...

    def context_window_hint(self, model: ModelProfile) -> int | None: ...

    def health(self) -> dict[str, Any]: ...


# ── shared helpers ──────────────────────────────────────────────────────


def make_opener(config: ProviderConfig) -> urllib.request.OpenerDirector:
    """Local runtimes bypass HTTP(S)_PROXY; cloud APIs honour it (and NO_PROXY)."""
    if config.locality == "local":
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def auth_headers(scheme: str, api_key: str | None) -> dict[str, str]:
    if not api_key or scheme == "none":
        return {}
    if scheme == "api-key":  # Yandex AI Studio: ``Authorization: Api-Key <key>``
        return {"Authorization": f"Api-Key {api_key}"}
    if scheme == "x-api-key":  # Anthropic
        return {"x-api-key": api_key}
    return {"Authorization": f"Bearer {api_key}"}


def resolve_messages(
    chat: Chat | None, messages: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    if messages is not None:
        return messages
    if chat is None:
        raise ValueError("Provide either chat or messages")
    return chat.to_openai_messages()


def resolve_tool_schemas(
    tools: list[FunctionSpec] | None, tool_schemas: list[dict[str, Any]] | None
) -> list[dict[str, Any]] | None:
    if tool_schemas is not None:
        return tool_schemas
    if tools:
        return [t.to_json_schema() for t in tools]
    return None


def emit_tool_calls(
    accumulated: dict[int, dict[str, Any]],
) -> Generator[dict[str, Any], None, None]:
    for _, tc_data in sorted(accumulated.items()):
        yield {
            "type": "tool_call",
            "name": tc_data["name"],
            "arguments": tc_data["arguments"],
        }
    accumulated.clear()


def rechunk_for_animation(text: str, target: int = 16) -> list[str]:
    """Split a chunk into ~target-char pieces on word/punctuation boundaries.

    Used to animate tool-call argument streaming when the upstream runtime
    delivers the whole JSON in one go (e.g. Ollama's harmony parser does this
    for gpt-oss). Keeping the chunk small lets the TUI redraw between pieces.
    """
    if len(text) <= target:
        return [text]
    chunks: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        end = min(i + target, n)
        if end < n:
            # Walk forward to a natural boundary (space, punctuation) within +12 chars.
            limit = min(end + 12, n)
            j = end
            while j < limit and text[j] not in " ,.\n\":}]\t":
                j += 1
            end = j if j < limit else end
        chunks.append(text[i:end])
        i = end
    return chunks


def humanize_runtime_error(code: int, body: str) -> str:
    """Turn a verbose runtime error body into a short, actionable message."""
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        parsed = None
    msg: Any = body
    if isinstance(parsed, dict):
        err = parsed.get("error", body)
        if isinstance(err, dict):
            msg = err.get("message", body)
        elif isinstance(err, str):
            msg = err
    if isinstance(msg, str) and "error parsing tool call" in msg:
        return (
            f"HTTP {code}: model produced invalid JSON in a tool call. "
            "This usually means an unescaped backslash or quote in arguments "
            '(e.g. Windows paths must be \\\\, quotes must be \\"). '
            "Ask the model to retry the tool call with properly escaped JSON."
        )
    short = msg if isinstance(msg, str) else json.dumps(msg)
    if len(short) > 400:
        short = short[:400] + "…"
    return f"HTTP {code}: {short}"


def parse_embedding_response(raw: dict[str, Any]) -> list[list[float]]:
    data = raw.get("data")
    if isinstance(data, list):
        vectors: list[list[float]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            embedding = item.get("embedding")
            if isinstance(embedding, list):
                vectors.append([float(value) for value in embedding])
        return vectors
    embedding = raw.get("embedding")
    if isinstance(embedding, list):
        return [[float(value) for value in embedding]]
    embeddings = raw.get("embeddings")
    if isinstance(embeddings, list):
        return [[float(value) for value in vector] for vector in embeddings if isinstance(vector, list)]
    raise RuntimeErrorWithHint(f"Unexpected embedding response: {raw}")


def tool_arguments_to_json(arguments: Any) -> str:
    """Native APIs hand tool arguments over as objects; the agent wants JSON text."""
    if isinstance(arguments, str):
        return arguments
    if arguments is None:
        return "{}"
    return json.dumps(arguments, ensure_ascii=False)


def tool_arguments_to_object(arguments: Any) -> dict[str, Any]:
    """OpenAI-format JSON-string arguments → object (for native APIs)."""
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str) and arguments.strip():
        try:
            parsed = json.loads(arguments)
        except ValueError:
            return {"_raw": arguments}
        return parsed if isinstance(parsed, dict) else {"_value": parsed}
    return {}


REASONING_KEYS = ("reasoning_content", "reasoning", "thinking")


def pop_reasoning(message: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Return a copy of ``message`` without reasoning keys, plus that text."""
    if not any(k in message for k in REASONING_KEYS):
        return message, ""
    out = dict(message)
    text = ""
    for key in REASONING_KEYS:
        value = out.pop(key, None)
        if isinstance(value, str) and value and not text:
            text = value
    return out, text


def iter_lines(response: Any) -> Generator[str, None, None]:
    """Decoded, stripped lines of a streaming HTTP response."""
    for raw_line in response:
        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="replace")
        else:
            line = str(raw_line)
        yield line.strip()


# ── base class ──────────────────────────────────────────────────────────


class BaseProvider:
    """Shared request/logging plumbing; adapters override the wire format."""

    kind = "base"

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self.opener = make_opener(config)
        self.logger = RuntimeRequestLogger()

    @property
    def id(self) -> str:
        return self.config.id

    @property
    def quirks(self) -> dict[str, Any]:
        return self.config.quirks

    # Requests ──────────────────────────────────────────────────────────

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        headers.update(auth_headers(self.config.auth_scheme, self.config.resolve_api_key()))
        headers.update(self.config.headers)
        return headers

    def _request(
        self, url: str, payload: dict[str, Any] | None = None, *, method: str | None = None
    ) -> urllib.request.Request:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        return urllib.request.Request(
            url,
            data=body,
            headers=self._headers(),
            method=method or ("POST" if payload is not None else "GET"),
        )

    def _get_json(self, url: str, *, timeout: float = 10) -> Any:
        with self.opener.open(self._request(url), timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _log(
        self,
        *,
        model: str,
        payload: dict[str, Any],
        started: float,
        response: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        try:
            self.logger.record(
                RuntimeRequestLogEntry(
                    runtime_url=self.config.base_url,
                    model=model,
                    payload=payload,
                    response=response,
                    error=error,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                )
            )
        except Exception:
            pass

    # Default implementations ───────────────────────────────────────────

    def chat(
        self,
        *,
        model: ModelProfile,
        chat: Chat,
        reasoning_effort: str | None = None,
    ) -> str:
        return self.chat_with_metrics(
            model=model, chat=chat, reasoning_effort=reasoning_effort
        ).content

    def chat_with_metrics(
        self,
        *,
        model: ModelProfile,
        chat: Chat,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> ChatResult:
        """Collect a streamed answer (adapters without a cheaper path use this)."""
        started = time.perf_counter()
        content: list[str] = []
        usage: dict[str, Any] = {}
        error = ""
        for event in self.chat_stream(  # type: ignore[attr-defined]
            model=model,
            chat=chat,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        ):
            etype = event.get("type")
            if etype == "delta":
                content.append(str(event.get("content", "")))
            elif etype == "context_usage":
                usage = {k: v for k, v in event.items() if k != "type"}
            elif etype == "error":
                error = str(event.get("message", ""))
        text = "".join(content)
        if error and not text:
            raise RuntimeErrorWithHint(
                f"Provider '{self.id}' failed for model '{model.name}': {error}"
            )
        raw = {
            "provider": self.id,
            "model": model.name,
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": usage,
        }
        return ChatResult(content=text, elapsed_seconds=time.perf_counter() - started, raw=raw)

    def infer(
        self,
        *,
        model: ModelProfile,
        chat: Chat,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> InferenceResponse:
        result = self.chat_with_metrics(
            model=model,
            chat=chat,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        assistant = AssistantMessage(
            index=len(chat.messages),
            content=[TextContent(text=result.content)],
        )
        return InferenceResponse(
            chat_id=chat.id,
            model=model.name,
            assistant=assistant,
            elapsed_seconds=result.elapsed_seconds,
            raw=result.raw,
        )

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        raise RuntimeErrorWithHint(
            f"Provider '{self.id}' ({self.kind}) does not serve embeddings; "
            "set [runtime].embedding_provider to an Ollama/OpenAI-compatible provider."
        )

    def list_models(self) -> list[str]:
        return []

    def loaded_context_length(self, model_name: str) -> int | None:
        return None

    def context_window_hint(self, model: ModelProfile) -> int | None:
        """Window to assume before the runtime reports one.

        ``quirks.context_window`` wins; cloud providers fall back to the
        profile's ``context_tokens``. Local runtimes return None and keep the
        existing flow (``registry/model_params`` num_ctx, ``/api/ps``, ``/props``).
        """
        override = self.quirks.get("context_window")
        if isinstance(override, int) and override > 0:
            return override
        if self.config.locality == "cloud" and model.context_tokens:
            return int(model.context_tokens)
        return None

    def health(self) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            models = self.list_models()
        except Exception as exc:
            return {
                "ok": False,
                "error": str(exc)[:400],
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        return {
            "ok": True,
            "models": models,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    def _http_error_message(self, exc: urllib.error.HTTPError) -> str:
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        return humanize_runtime_error(exc.code, detail)


__all__ = [
    "BaseProvider",
    "ChatResult",
    "Provider",
    "REASONING_KEYS",
    "RuntimeErrorWithHint",
    "auth_headers",
    "emit_tool_calls",
    "humanize_runtime_error",
    "iter_lines",
    "make_opener",
    "parse_embedding_response",
    "pop_reasoning",
    "rechunk_for_animation",
    "resolve_messages",
    "resolve_tool_schemas",
    "tool_arguments_to_json",
    "tool_arguments_to_object",
]
