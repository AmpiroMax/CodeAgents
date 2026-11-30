"""Provider protocol and the plumbing every adapter shares.

A provider turns a :class:`ModelProfile` + OpenAI-format ``messages`` into the
normalized event stream the agent loop consumes::

    {"type": "delta", "content": str}
    {"type": "thinking", "content": str}
    {"type": "tool_call_start", "index": int, "name": str}
    {"type": "tool_call_delta", "index": int, "delta": str, "name": str}
    {"type": "tool_call", "name": str, "arguments": str}   # JSON string
    {"type": "context_usage", "prompt_tokens": int, "completion_tokens": int,
     "total_tokens": int, "context_window": int,
     "tokens_per_second"?: float, "prompt_tokens_per_second"?: float}
    {"type": "notice", "level": "info" | "warn", "message": str, "progress"?: True}
    {"type": "error", "message": str, "stalled"?: True}
    {"type": "done"}

Errors inside a stream are yielded, never raised; non-streaming calls raise
:class:`RuntimeErrorWithHint`.

Stall watchdog: a streaming request that stays silent — no byte from the
runtime for ``stall_timeout`` seconds once tokens flow, or for that plus a
prompt-size allowance before the first one — is closed (which makes Ollama
cancel the generation) and reported as an ``error`` event with
``"stalled": True``; the agent loop retries once (:func:`stream_timeouts`).
Silence is not always a hang: Ollama sends a tool call only once it is
complete, so a long ``write_file`` is minutes of silence. Providers that can
ask the runtime whether it still computes (a local Ollama, see
:mod:`~codeagents.core.runtime.providers.activity`) read the stream through
:class:`WatchedStream`, which keeps waiting while the answer is yes, up to
the provider's ``timeout`` (10 min when the busy runner could not be told to
be this model's), and streams a ``progress`` notice every minute meanwhile.

Audio: messages may carry ``input_audio`` *reference* parts (see
:mod:`codeagents.core.audio`). Every adapter passes its messages through
:meth:`BaseProvider._prepare_audio`, which turns them into base64 WAV parts
for models that can listen (:meth:`BaseProvider.audio_caps`) and into text
placeholders for the rest.
"""

from __future__ import annotations

import http.client
import json
import os
import queue
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

from codeagents.core.audio import (
    AudioCaps,
    AudioReport,
    has_audio_refs,
    materialize_audio,
    redact_audio_payload,
    resolve_audio_caps,
)
from codeagents.core.config import ModelProfile, ProviderConfig, provider_reasoning_values
from codeagents.core.cancellation import run_cancelled as stream_cancelled
from codeagents.core.runtime.model_usage import model_identity
from codeagents.core.runtime.providers.activity import local_ollama_probe
from codeagents.core.runtime.reasoning import ReasoningOptions, map_think_level
from codeagents.core.schemas import (
    AssistantMessage,
    Chat,
    FunctionSpec,
    InferenceResponse,
    TextContent,
)
from codeagents.observability.inference_progress import publish_inference_progress
from codeagents.observability.prompt_metrics import prompt_prepared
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

    def audio_caps(self, model: ModelProfile) -> AudioCaps: ...


# ── shared helpers ──────────────────────────────────────────────────────


class TrackedHTTPHandler(urllib.request.HTTPHandler):
    """Records each request's connection on the request (``_connection``) so
    a watchdog on another thread can shut its socket down while the request
    still waits for the response headers (see :class:`WatchedStream`)."""

    def http_open(self, req: urllib.request.Request) -> Any:
        def connection(host: str, **kwargs: Any) -> http.client.HTTPConnection:
            conn = http.client.HTTPConnection(host, **kwargs)
            try:
                req._connection = conn  # type: ignore[attr-defined]
            except AttributeError:
                pass
            return conn

        return self.do_open(connection, req)


def make_opener(config: ProviderConfig) -> urllib.request.OpenerDirector:
    """Local runtimes bypass HTTP(S)_PROXY; cloud APIs honour it (and NO_PROXY)."""
    if config.locality == "local":
        return urllib.request.build_opener(urllib.request.ProxyHandler({}), TrackedHTTPHandler())
    return urllib.request.build_opener(TrackedHTTPHandler())


def auth_headers(scheme: str, api_key: str | None) -> dict[str, str]:
    if not api_key or scheme == "none":
        return {}
    if scheme == "api-key":  # Yandex AI Studio: ``Authorization: Api-Key <key>``
        return {"Authorization": f"Api-Key {api_key}"}
    if scheme == "x-api-key":  # Anthropic
        return {"x-api-key": api_key}
    return {"Authorization": f"Bearer {api_key}"}


def single_system_prompt(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Local Jinja templates commonly accept exactly one leading system message."""
    if not any(m.get("role") == "system" for m in messages[1:]):
        return messages
    parts = [m["content"] for m in messages if m.get("role") == "system"]
    if all(isinstance(part, str) for part in parts):
        content = "\n\n".join(parts)
    else:
        content = []
        for part in parts:
            content.extend(part if isinstance(part, list) else [{"type": "text", "text": part}])
    return [{"role": "system", "content": content}, *(m for m in messages if m.get("role") != "system")]


def resolve_messages(
    chat: Chat | None, messages: list[dict[str, Any]] | None, *, reasoning_model: str | None = None,
) -> list[dict[str, Any]]:
    if messages is not None:
        return messages
    if chat is None:
        raise ValueError("Provide either chat or messages")
    return chat.to_openai_messages(reasoning_model=reasoning_model)


def resolve_tool_schemas(
    tools: list[FunctionSpec] | None, tool_schemas: list[dict[str, Any]] | None
) -> list[dict[str, Any]] | None:
    if tool_schemas is not None:
        return tool_schemas
    if tools:
        return [t.to_json_schema() for t in tools]
    return None


# Sent as an ``error`` event when a reply stopped at the per-turn output cap,
# so the agent loop can tell the model why instead of silently accepting a
# truncated turn.
OUTPUT_LIMIT_MESSAGE = (
    "Your previous reply hit the per-turn output limit and was cut off. Keep "
    "reasoning short, and write large files in several smaller edits."
)
OUTPUT_CONTEXT_MESSAGE = "The model filled its context window while generating the reply."


def output_limit_event(prompt: int, completion: int, window: int) -> dict[str, str]:
    """Disambiguate a provider's length stop when usage reaches the context boundary."""
    if prompt > 0 and completion > 0 and window > 0 and prompt + completion >= window:
        return {"type": "error", "code": "output_context_exhausted", "message": OUTPUT_CONTEXT_MESSAGE}
    return {"type": "error", "code": "output_limit", "message": OUTPUT_LIMIT_MESSAGE}


def tool_call_delta(index: int, name: str, delta: str) -> dict[str, Any]:
    return {"type": "tool_call_delta", "index": index, "delta": delta, "name": name}


def image_reference(part: dict[str, Any]) -> Any:
    ref = part.get("image_url")
    return ref.get("url") if isinstance(ref, dict) else ref


def collect_tool_call_deltas(
    chunks: list[dict[str, Any]], accumulated: dict[int, dict[str, Any]],
) -> Generator[dict[str, Any], None, None]:
    for tc in chunks:
        i = tc.get("index", 0)
        fn = tc.get("function") or {}
        is_new = i not in accumulated
        if is_new:
            accumulated[i] = {"name": "", "arguments": []}
        tool = accumulated[i]
        if fn.get("name"):
            tool["name"] = fn["name"]
        arg_chunk = fn.get("arguments", "") or ""
        if not isinstance(arg_chunk, str):
            arg_chunk = json.dumps(arg_chunk, ensure_ascii=False)
        if arg_chunk:
            if isinstance(tool["arguments"], str):
                tool["arguments"] = [tool["arguments"]]
            tool["arguments"].append(arg_chunk)
        if is_new:
            yield {"type": "tool_call_start", "index": i, "name": tool["name"]}
        if arg_chunk:
            yield tool_call_delta(i, tool["name"], arg_chunk)


def emit_tool_calls(
    accumulated: dict[int, dict[str, Any]],
) -> Generator[dict[str, Any], None, None]:
    for _, tc_data in sorted(accumulated.items()):
        args = tc_data["arguments"]
        yield {
            "type": "tool_call",
            "name": tc_data["name"],
            "arguments": "".join(args) if isinstance(args, list) else args,
        }
    accumulated.clear()


def rechunk_for_animation(text: str, target: int = 16) -> list[str]:
    """Split a chunk into ~target-char pieces on word/punctuation boundaries.

    Used to animate tool-call argument streaming when the upstream runtime
    delivers the whole JSON in one go (e.g. Ollama's harmony parser does this
    for gpt-oss). Keeping the chunk small lets the client redraw between pieces.
    """
    # A complete file can arrive in one provider event. Every synthetic
    # delta is also serialized, persisted and delivered to every client.
    max_pieces = 16
    target = max(target, (len(text) + max_pieces - 1) // max_pieces, 1)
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


def openai_model_ids(raw: Any) -> list[str]:
    rows = raw.get("data", []) if isinstance(raw, dict) else []
    return sorted(row["id"] for row in rows if isinstance(row, dict) and row.get("id"))


def embedding_vectors(raw: dict[str, Any], input_count: int) -> list[list[float]]:
    vectors = parse_embedding_response(raw)
    if len(vectors) != input_count:
        raise RuntimeErrorWithHint(
            f"Embedding runtime returned {len(vectors)} vectors for {input_count} inputs."
        )
    return vectors


def llama_context_size(props: Any) -> Any:
    if not isinstance(props, dict):
        return None
    settings = props.get("default_generation_settings")
    return (settings.get("n_ctx") if isinstance(settings, dict) else None) or props.get("n_ctx")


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


def reasoning_text(message: dict[str, Any]) -> str:
    for key in REASONING_KEYS:
        value = message.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def pop_reasoning(message: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Remove the provider-specific fields without changing the stored message."""
    if message.keys().isdisjoint(REASONING_KEYS):
        return message, ""
    return {k: v for k, v in message.items() if k not in REASONING_KEYS}, reasoning_text(message)


_decode_stream_frame = json.JSONDecoder().decode


def stream_chunks(
    lines: Iterable[str | dict[str, Any]], *, wire: Literal["ndjson", "compatible", "sse"] = "ndjson"
) -> Generator[tuple[bool, dict[str, Any]], None, None]:
    """Yield (is_progress, payload) for local progress and provider data frames."""
    decode = _decode_stream_frame
    event = ""
    sse = wire != "ndjson"
    named = wire == "sse"
    for line in lines:
        if not named and isinstance(line, dict):
            yield True, line
            continue
        if not line:
            continue
        if sse:
            if line.startswith("data:"):
                line = line[5:].strip()
                if line == "[DONE]":
                    continue
            elif named:
                if line.startswith("event:"):
                    event = line[6:].strip()
                continue
        try:
            chunk = decode(line) if isinstance(line, str) else json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(chunk, dict):
            if named and not chunk.get("type"):
                chunk["type"] = event
            yield False, chunk


def _response_lines(
    response: Any, idle_timeout: float | None, abort: threading.Event | None = None
) -> Generator[Any, None, None]:
    for line in response:
        if abort is not None and abort.is_set():
            return
        if idle_timeout is not None:
            set_read_timeout(response, idle_timeout)
            idle_timeout = None
        yield line


def _decode_line(line: Any) -> str:
    return (line.decode("utf-8", errors="replace") if isinstance(line, bytes) else str(line)).strip()


def iter_lines(response: Any, *, idle_timeout: float | None = None) -> Generator[str, None, None]:
    """Decode lines, switching to the idle timeout after the first arrives."""
    yield from map(_decode_line, _response_lines(response, idle_timeout))


# ── stall watchdog ──────────────────────────────────────────────────────

STALL_TIMEOUT_ENV = "CODEAGENTS_STALL_TIMEOUT"
# Prefill speed assumed (tokens/s, a throttled worst case) while waiting for
# the first byte: the runtime sends nothing until the prompt is processed.
PREFILL_FLOOR_TOKENS_PER_SECOND = 100.0
# Request-body bytes per prompt token, roughly (JSON-escaped text).
_BODY_BYTES_PER_TOKEN = 4.0


@dataclass(frozen=True)
class StreamTimeouts:
    """Socket read timeouts of one streaming request, in seconds."""

    first_byte: float
    idle: float | None  # None: watchdog off, ``first_byte`` applies throughout


def stall_timeout_seconds(config: ProviderConfig) -> float:
    """``stall_timeout`` of the provider; ``CODEAGENTS_STALL_TIMEOUT`` wins."""
    raw = os.environ.get(STALL_TIMEOUT_ENV, "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return float(config.stall_timeout or 0)


def stream_timeouts(config: ProviderConfig, body: bytes | None = None) -> StreamTimeouts:
    """Timeouts for a streaming request whose JSON body is ``body``.

    ``idle`` is the stall timeout; before the first byte it is extended by
    the time a slow machine needs to prefill the prompt. ``config.timeout``
    stays the upper bound for both.
    """
    total = float(config.timeout or 0)
    idle = stall_timeout_seconds(config)
    if idle <= 0:
        return StreamTimeouts(first_byte=total, idle=None)
    prompt_tokens = len(body or b"") / _BODY_BYTES_PER_TOKEN
    first = idle + prompt_tokens / PREFILL_FLOOR_TOKENS_PER_SECOND
    if total > 0:
        first, idle = min(first, total), min(idle, total)
    return StreamTimeouts(first_byte=first, idle=idle)


def set_read_timeout(response: Any, seconds: float | None) -> None:
    """Best effort: change the read timeout of an open urllib response."""
    try:
        sock = response.fp.raw._sock
    except AttributeError:
        return
    try:
        sock.settimeout(seconds)
    except OSError:
        pass


class StreamSilent(TimeoutError):
    """A watched stream stayed silent past its limit and the runtime did not
    look busy (or the silence outlasted ``hard_limit``, or the busy probe's
    own lower ``limit``: then ``capped`` is that limit)."""

    def __init__(
        self, seconds: float, *, before_first_token: bool, capped: float | None = None
    ) -> None:
        where = "before the first token" if before_first_token else "mid-reply"
        super().__init__(f"no output for {seconds:.0f}s ({where})")
        self.seconds = seconds
        self.before_first_token = before_first_token
        self.capped = capped


# Item kinds the reader thread of a WatchedStream hands over, and the one
# the watching side makes itself (a progress notice during a busy silence).
_OPENED, _LINE, _FAILED, _ENDED, _PROGRESS = "opened", "line", "failed", "ended", "progress"
# Seconds between progress notices while a busy runtime keeps a silent
# request alive.
PROGRESS_EVERY = 60.0


@dataclass
class _Silence:
    """The pause a WatchedStream is in: when it began, at how many seconds
    of it to look again, and whether ``busy()`` has stretched it."""

    started: float
    next_check: float
    extended: bool = False


_CANCEL_POLL_SECONDS = 0.05


class WatchedStream:
    """Open and read a streaming HTTP response on a worker thread while the
    caller watches for silence.

    A socket timeout cannot do this: a urllib response that timed out once
    cannot be read again, so a pause had to end the request. Here a pause
    longer than the limit (``timeouts.first_byte`` until the first line,
    ``timeouts.idle`` after it) asks ``busy()`` whether the runtime is still
    computing — True keeps waiting (asking again every ``busy_interval``
    seconds), False or None ends the stream with :class:`StreamSilent`, as
    does a silence of ``hard_limit`` seconds. Without ``busy`` this is the
    plain stall watchdog.

    A probe may vouch for a shorter silence than ``hard_limit``: a ``limit``
    attribute (seconds; None or absent: no limit of its own), read after
    each True. :class:`~codeagents.core.runtime.providers.activity.OllamaActivity`
    sets one when it could not tell the requested model's runner from the
    others. A stream that ends there has ``capped`` set to that limit.

    While ``busy()`` keeps a silent stream alive, ``opening()`` and
    ``lines()`` also yield a progress notice (:func:`silent_progress_notice`)
    at most every ``progress_every`` seconds (None: never); they stop when
    bytes arrive.

    ``open()`` returns the response (raising what ``opener.open`` raised),
    ``opening()`` does the same as a generator of progress notices,
    ``lines()`` yields its decoded, stripped lines, ``close()`` shuts the
    connection down (Ollama then cancels the generation).
    """

    def __init__(
        self,
        opener: Any,
        request: urllib.request.Request,
        timeouts: StreamTimeouts,
        *,
        busy: Callable[[], bool | None] | None = None,
        hard_limit: float | None = None,
        busy_interval: float = 15.0,
        tick: float = 1.0,
        progress_every: float | None = None,
    ) -> None:
        self.should_stop = stream_cancelled.get()
        self.timeouts = timeouts
        self.busy = busy
        limits = [timeouts.first_byte, timeouts.idle or 0.0]
        self.hard_limit = max(hard_limit or 0.0, *limits)
        self.busy_interval = busy_interval
        # A silent socket produces no queue item to wake the cancellation check.
        self.tick = min(tick, _CANCEL_POLL_SECONDS) if self.should_stop is not None else tick
        self.progress_every = progress_every
        self.response: Any = None
        self.received = False
        self.silent_for = 0.0
        # Longest silence that outlasted the limit because busy() said so.
        self.waited_busy = 0.0
        # The probe's own limit that ended the stream, if one did.
        self.capped: float | None = None
        self._silence: _Silence | None = None
        self._last_progress: float | None = None
        self._request = request
        self._queue: queue.Queue = queue.Queue()
        self._abort = threading.Event()
        if busy is None:
            # Nobody to ask: the socket times out exactly as before
            # (first_byte, then idle once a line arrived), which also closes
            # an HTTPS request that is still waiting for its headers.
            socket_timeout = timeouts.first_byte or None
            self._idle_socket_timeout = timeouts.idle
        else:
            # The caller decides; the socket timeout is only a safety net.
            socket_timeout = self.hard_limit + 60 if self.hard_limit > 0 else None
            self._idle_socket_timeout = None
        self._thread = threading.Thread(
            target=self._pump, args=(opener, socket_timeout), name="stream-pump", daemon=True
        )
        self._thread.start()

    # Worker ────────────────────────────────────────────────────────────

    def _pump(self, opener: Any, socket_timeout: float | None) -> None:
        try:
            response = opener.open(self._request, timeout=socket_timeout)
        except BaseException as exc:  # handed to the caller
            self._queue.put((_FAILED, exc))
            return
        self.response = response
        if self._abort.is_set():
            self._shutdown()
            return
        self._queue.put((_OPENED, response))
        try:
            for raw in _response_lines(response, self._idle_socket_timeout, self._abort):
                self._queue.put((_LINE, raw))
        except BaseException as exc:
            if not self._abort.is_set():
                self._queue.put((_FAILED, exc))
            return
        if not self._abort.is_set():
            self._queue.put((_ENDED, None))

    # Caller ────────────────────────────────────────────────────────────

    def _next(self) -> tuple[str, Any]:
        limit = self.timeouts.first_byte
        if self.received and self.timeouts.idle is not None:
            limit = self.timeouts.idle
        if self._silence is None:
            self._silence = _Silence(started=time.monotonic(), next_check=limit)
        quiet = self._silence
        while True:
            if self.should_stop is not None and self.should_stop():
                raise CancelledError()
            silent = time.monotonic() - quiet.started
            wait = self.tick if limit <= 0 else max(0.01, min(self.tick, quiet.next_check - silent))
            try:
                item = self._queue.get(timeout=wait)
            except queue.Empty:
                pass
            else:
                if quiet.extended:
                    self.waited_busy = max(self.waited_busy, time.monotonic() - quiet.started)
                self._silence = None
                return item
            silent = time.monotonic() - quiet.started
            if limit <= 0 or silent < quiet.next_check:
                continue
            if silent < self.hard_limit and self.busy is not None and self.busy():
                cap = self._busy_cap()
                if silent < cap:
                    quiet.extended = True
                    quiet.next_check = min(silent + self.busy_interval, cap)
                    if self._progress_due():
                        return _PROGRESS, silent_progress_notice(
                            silent,
                            before_first_token=not self.received,
                            cap=cap if cap < self.hard_limit else None,
                        )
                    continue
                if cap < self.hard_limit:
                    self.capped = cap
            self.silent_for = silent
            raise StreamSilent(silent, before_first_token=not self.received, capped=self.capped)

    def _busy_cap(self) -> float:
        """The longest silence the probe's last True covers."""
        own = getattr(self.busy, "limit", None)
        if isinstance(own, (int, float)) and own > 0:
            return min(self.hard_limit, float(own))
        return self.hard_limit

    def _progress_due(self) -> bool:
        if self.progress_every is None:
            return False
        now = time.monotonic()
        if self._last_progress is not None and now - self._last_progress < self.progress_every:
            return False
        self._last_progress = now
        return True

    def open(self) -> Any:
        while True:
            kind, value = self._next()
            if kind == _FAILED:
                raise value
            if kind != _PROGRESS:
                return value

    def opening(self) -> Generator[dict[str, Any], None, Any]:
        """:meth:`open` that yields progress notices while it waits; its
        return value is the response."""
        while True:
            kind, value = self._next()
            if kind == _PROGRESS:
                yield value
                continue
            if kind == _FAILED:
                raise value
            return value

    def lines(self) -> Generator[str | dict[str, Any], None, None]:
        """The response's lines (str) and, during a busy silence, progress
        notices (event dicts)."""
        while True:
            kind, value = self._next()
            if kind == _ENDED:
                return
            if kind == _FAILED:
                raise value
            if kind == _PROGRESS:
                yield value
                continue
            if kind != _LINE:
                continue
            self.received = True
            yield _decode_line(value)

    def stall(self, *, parsed_event: bool | None = None) -> dict[str, Any]:
        # Anthropic measures the phase by parsed events and reports the configured limit.
        received = self.received if parsed_event is None else parsed_event
        limit = (self.timeouts.idle if received else None) or self.timeouts.first_byte
        if parsed_event is not None:
            return stall_event(limit, before_first_token=not received)
        return stall_event(self.silent_for or limit, before_first_token=not received, capped=self.capped)

    def close(self) -> None:
        self._abort.set()
        self._shutdown()

    def _shutdown(self) -> None:
        """Shut the socket down first: that wakes the worker's blocked read
        (closing the response would wait for the reader's lock)."""
        sock = None
        if self.response is not None:
            try:
                sock = self.response.fp.raw._sock
            except AttributeError:
                sock = None
        if sock is None:
            conn = getattr(self._request, "_connection", None)
            sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self.response is not None:
            try:
                self.response.close()
            except Exception:
                pass


def _minutes(seconds: float) -> str:
    """``150`` → ``"2:30"``, ``3725`` → ``"1:02:05"``."""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def silent_progress_notice(
    seconds: float, *, before_first_token: bool, cap: float | None = None
) -> dict[str, Any]:
    """The notice a provider streams while a busy runtime keeps a silent
    request alive (Ollama sends a tool call only once it is complete), so
    the user can tell a long write from a hang. ``cap``: the silence it will
    wait out at most, when lower than the provider's timeout. ``progress``
    marks it as periodic: the agent loop relays each one (no dedup)."""
    if before_first_token:
        what = "Модель работает без вывода — вероятно, пишет большой вызов инструмента"
    else:
        what = "Модель пишет большой вызов инструмента"
    message = f"{what}… {_minutes(seconds)}"
    if cap is not None:
        message += f" (процесс этой модели не опознан, ждём не дольше {_minutes(cap)})"
    return {"type": "notice", "level": "info", "message": message, "progress": True}


def busy_wait_notice(stream: WatchedStream) -> dict[str, Any]:
    """Info notice after a silence the watchdog let pass because the runtime
    was busy (a tool call that Ollama sends only once it is complete)."""
    return {
        "type": "notice",
        "level": "info",
        "message": (
            f"The model worked without streaming for {stream.waited_busy:.0f}s "
            "(a long tool call is sent only when complete); the runtime was busy, so it was not a stall."
        ),
    }


def stall_event(
    seconds: float, *, before_first_token: bool, capped: float | None = None
) -> dict[str, Any]:
    """The ``error`` event a provider yields when its stream went silent;
    ``capped``: the shorter limit a busy runtime got because its CPU time
    could not be pinned to this model's runner."""
    where = "before the first token" if before_first_token else "mid-reply"
    message = f"Model stalled: no output for {seconds:.0f}s ({where}); request cancelled."
    if capped is not None:
        message += (
            " Ollama was busy, but its runner for this model could not be told apart from "
            f"other models' runners, so the wait was capped at {_minutes(capped)} "
            "instead of the provider timeout."
        )
    return {"type": "error", "stalled": True, "message": message}


def runtime_usage(
    prompt: int, completion: int, total: int, allocated: int | None, window: int
) -> dict[str, Any]:
    return {
        "type": "context_usage", "prompt_tokens": prompt, "completion_tokens": completion,
        "total_tokens": total, "runtime_context_window": allocated, "context_window": window,
    }


def per_second(count: Any, seconds: Any) -> float | None:
    """``count / seconds`` rounded for events; None when either is unusable."""
    try:
        count, seconds = float(count), float(seconds)
    except (TypeError, ValueError):
        return None
    if count <= 0 or seconds <= 0:
        return None
    return round(count / seconds, 2)


# ── base class ──────────────────────────────────────────────────────────


class BaseProvider:
    """Shared request/logging plumbing; adapters override the wire format."""

    kind = "base"

    # How long an audio capability answer is trusted (seconds).
    AUDIO_CAPS_TTL = 300.0
    AUDIO_CAPS_RETRY_TTL = 30.0  # runtime could not tell (unreachable, …)

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self.opener = make_opener(config)
        self.logger = RuntimeRequestLogger()
        self._audio_cache: dict[tuple[str, tuple[str, ...]], tuple[float, AudioCaps]] = {}
        self._audio_lock = threading.Lock()
        self._show_cache: dict[str, tuple[float, dict[str, Any] | None]] = {}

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

    def _activity_probe(self, model_name: str) -> Callable[[], bool | None] | None:
        """``busy()`` for :class:`WatchedStream`: is the runtime still
        computing this request? None: cannot tell (silence = stall)."""
        return None

    def _ollama_activity_probe(self, root: str, model_name: str) -> Callable[[], bool | None] | None:
        if self.quirks.get("activity_probe") is False:
            return None
        return local_ollama_probe(root, model_name, show=lambda: self._ollama_show(root, model_name))

    def _open_stream(
        self, url: str, payload: dict[str, Any], *, activity_model: str | None = None,
    ) -> Generator[dict[str, Any], None, tuple[WatchedStream, float] | None]:
        """Open a stream, leaving HTTP status handling to the wire adapter."""
        if publish_inference_progress.get():
            yield prompt_prepared(payload, self.config.base_url)
        request = self._request(url, payload)
        timeouts = stream_timeouts(self.config, request.data)
        started = time.perf_counter()
        watched = activity_model is not None
        stream = WatchedStream(
            self.opener, request, timeouts,
            busy=self._activity_probe(activity_model) if activity_model is not None else None,
            hard_limit=float(self.config.timeout or 0) if watched else None,
            progress_every=PROGRESS_EVERY if watched else None,
        )
        try:
            yield from stream.opening()
        except BaseException as exc:
            stream.close()
            if isinstance(exc, urllib.error.HTTPError):
                raise
            if isinstance(exc, urllib.error.URLError):
                if isinstance(exc.reason, TimeoutError) and timeouts.idle is not None:
                    yield stall_event(timeouts.first_byte, before_first_token=True)
                else:
                    subject = f"Runtime unavailable ({self.id})" if watched else f"Provider '{self.id}' unavailable"
                    yield {"type": "error", "message": f"{subject}: {exc}"}
            elif isinstance(exc, TimeoutError):
                yield stream.stall(parsed_event=None if watched else False)
            else:
                raise
        else:
            return stream, started
        return None

    def _read_json(self, request: urllib.request.Request, *, timeout: float) -> Any:
        with self.opener.open(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _get_json(self, url: str, *, timeout: float = 10) -> Any:
        return self._read_json(self._request(url), timeout=timeout)

    def _structured_reply(
        self,
        url: Callable[[], str],
        model: ModelProfile,
        payload: dict[str, Any],
        *,
        extract: Callable[[Any], Any] | None = None,
    ) -> Any:
        """POST a constrained completion and record the adapter's reply or failure."""
        started = time.perf_counter()
        try:
            request = self._request(url(), payload)
            raw = self._read_json(request, timeout=float(self.quirks.get("request_timeout", 120)))
            result = extract(raw) if extract is not None else raw
        except Exception as exc:
            self._log(model=model.name, payload=payload, started=started, error=str(exc))
            return None
        self._log(model=model.name, payload=payload, started=started, response=raw)
        return result

    def _ollama_models(
        self, root: str, endpoint: str, *, timeout: float,
    ) -> list[dict[str, Any]] | None:
        raw = self._get_json(f"{root}/api/{endpoint}", timeout=timeout)
        models = raw.get("models") if isinstance(raw, dict) else None
        return [row for row in models if isinstance(row, dict)] if isinstance(models, list) else None

    def _ollama_loaded_context(self, root: str, model_name: str) -> int | None:
        try:
            models = self._ollama_models(root, "ps", timeout=2)
        except Exception:
            return None
        key = model_identity("ollama", model_name)
        for item in models or []:
            name = item.get("name") or item.get("model")
            if isinstance(name, str) and model_identity("ollama", name) == key:
                n = item.get("context_length")
                return int(n) if isinstance(n, int) and n > 0 else None
        return None

    def _log_stream(
        self, model: ModelProfile, payload: dict[str, Any], started: float,
        content_length: int, **details: Any,
    ) -> None:
        self._log(
            model=model.name,
            payload={k: v for k, v in payload.items() if k != "stream"},
            started=started,
            response={"streamed": True, "content_length": content_length, **details},
        )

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
                    payload=redact_audio_payload(payload),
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

    def complete_json(
        self,
        *,
        model: ModelProfile,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        max_tokens: int = 2048,
    ) -> str | None:
        """One non-streaming reply constrained to the JSON ``schema``.

        Used only to repair a broken tool call (never on normal turns, where
        constrained decoding suppresses tool calls). None when the provider
        cannot constrain output or the request fails.
        """
        return None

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

    # Audio ─────────────────────────────────────────────────────────────

    def reported_audio(self, model_name: str) -> bool | None:
        """Whether the runtime says ``model_name`` accepts audio; None = can't tell.

        ``quirks.audio_in = true|false`` answers for every model of the
        provider; adapters add runtime probes (Ollama ``/api/show``,
        llama-server ``/props``).
        """
        flag = self.quirks.get("audio_in")
        return flag if isinstance(flag, bool) else None

    def audio_caps(self, model: ModelProfile) -> AudioCaps:
        """Can ``model`` listen, and its per-clip limit (cached).

        Precedence: ``[models.x] caps = ["audio_in"]`` → what the runtime
        reports → the family table in :mod:`codeagents.core.audio` → no.
        """
        declared = tuple(getattr(model, "caps", ()) or ())
        key = (model.name, declared)
        now = time.monotonic()
        with self._audio_lock:
            hit = self._audio_cache.get(key)
            if hit is not None and hit[0] > now:
                return hit[1]
        reported: bool | None = None
        if "audio_in" not in declared:
            try:
                reported = self.reported_audio(model.name)
            except Exception:
                reported = None
        caps = resolve_audio_caps(model.name, declared=declared, reported=reported)
        settled = reported is not None or caps.source == "config"
        ttl = self.AUDIO_CAPS_TTL if settled else self.AUDIO_CAPS_RETRY_TTL
        with self._audio_lock:
            self._audio_cache[key] = (now + ttl, caps)
        return caps

    def supports_audio(self, model: ModelProfile) -> bool:
        return self.audio_caps(model).can_listen

    def supports_vision(self, model: ModelProfile) -> bool:
        if "vision" in model.caps:
            return True
        capabilities = (self._ollama_metadata(model.name) or {}).get("capabilities")
        return isinstance(capabilities, list) and "vision" in capabilities

    def remote_model_host(self, model: ModelProfile) -> str | None:
        """A model that forwards inference through an otherwise local Ollama server."""
        metadata = self._ollama_metadata(model.name)
        if metadata is None:
            return None
        remote = metadata.get("remote_host")
        if isinstance(remote, str) and remote:
            try:
                return urlsplit(remote).hostname or "Ollama Cloud"
            except ValueError:
                return "Ollama Cloud"
        return "Ollama Cloud" if model.name.casefold().endswith((":cloud", "-cloud")) else None

    def _ollama_metadata(self, model_name: str) -> dict[str, Any] | None:
        """None on other backends. An empty dict if Ollama could not report metadata."""
        return None

    def _prepare_audio(
        self, model: ModelProfile, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], AudioReport]:
        """Materialize audio reference parts for ``model`` (no-op without them)."""
        if not has_audio_refs(messages):
            return messages, AudioReport()
        return materialize_audio(messages, self.audio_caps(model))

    def _audio_notice(self, model: ModelProfile, report: AudioReport) -> list[dict[str, Any]]:
        message = report.notice(model.name)
        return [{"type": "notice", "level": "warn", "message": message}] if message else []

    def _ollama_show(self, root: str, model_name: str, *, timeout: float = 5) -> dict[str, Any] | None:
        """Ollama ``POST /api/show`` (reads the manifest only; never loads the
        model). Cached; None when the runtime could not answer."""
        now = time.monotonic()
        with self._audio_lock:
            hit = self._show_cache.get(model_name)
            if hit is not None and hit[0] > now:
                return hit[1]
        raw: Any = None
        try:
            request = self._request(f"{root}/api/show", {"model": model_name})
            raw = self._read_json(request, timeout=timeout)
        except Exception:
            raw = None
        if not isinstance(raw, dict) or raw.get("error"):
            raw = None
        ttl = self.AUDIO_CAPS_TTL if raw is not None else self.AUDIO_CAPS_RETRY_TTL
        with self._audio_lock:
            self._show_cache[model_name] = (now + ttl, raw)
        return raw

    def _ollama_reports_audio(self, root: str, model_name: str) -> bool | None:
        """Ollama ``/api/show`` → ``"audio" in capabilities``."""
        raw = self._ollama_show(root, model_name)
        if raw is None:
            return None
        capabilities = raw.get("capabilities")
        if isinstance(capabilities, list):
            return "audio" in capabilities
        # Builds that predate capability reporting predate audio input too.
        return False

    def reasoning_options(self, model: ModelProfile) -> ReasoningOptions:
        return ReasoningOptions(self._configured_reasoning_values(model) or ())

    def _configured_reasoning_values(self, model: ModelProfile) -> tuple[bool | str, ...] | None:
        if model.reasoning_values is not None:
            return model.reasoning_values
        return provider_reasoning_values(self.config, model.name)

    def _ollama_reasoning_options(self, root: str, model_name: str) -> ReasoningOptions:
        raw = self._ollama_show(root, model_name, timeout=0.5)
        return ReasoningOptions.from_metadata(raw.get("thinking") if raw is not None else None)

    def _llama_server_reports_audio(self, root: str) -> bool | None:
        """llama-server ``GET /props`` → ``modalities.audio``."""
        try:
            raw = self._get_json(f"{root}/props", timeout=3)
        except Exception:
            return None
        modalities = raw.get("modalities") if isinstance(raw, dict) else None
        if isinstance(modalities, dict) and "audio" in modalities:
            return bool(modalities["audio"])
        return None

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
    "StreamTimeouts",
    "auth_headers",
    "map_think_level",
    "emit_tool_calls",
    "humanize_runtime_error",
    "iter_lines",
    "make_opener",
    "parse_embedding_response",
    "per_second",
    "pop_reasoning",
    "rechunk_for_animation",
    "resolve_messages",
    "resolve_tool_schemas",
    "set_read_timeout",
    "stall_event",
    "stall_timeout_seconds",
    "stream_timeouts",
    "tool_arguments_to_json",
    "tool_arguments_to_object",
]
