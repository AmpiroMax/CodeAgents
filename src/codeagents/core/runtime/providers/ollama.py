"""Native Ollama adapter: ``POST /api/chat`` with NDJSON streaming.

Unlike Ollama's ``/v1`` endpoint, the native API honours ``options.num_ctx``,
``keep_alive`` and ``think`` — so the context window the agent budgets for is
the one the runtime really allocates. Opt in with ``kind = "ollama"``.

Provider quirks:

* ``think`` — default thinking switch when the caller passes no reasoning
  effort (``true`` / ``false`` / ``"low"|"medium"|"high"``);
* ``think_levels`` — send effort levels as strings for every model (by
  default only gpt-oss gets strings, others get ``true``);
* ``max_num_ctx`` — cap for ``num_ctx`` from ``registry/model_params``;
* ``options`` — extra Ollama options merged into every request
  (``num_gpu``, ``num_batch``, ...);
* ``send_back_reasoning`` — replay captured thinking as ``message.thinking``;
* ``activity_probe`` — ``false`` turns off the busy check of a local server
  (the stall watchdog then cancels any silence, even a long tool call).

Audio (``input_audio`` parts) travels as base64 WAV in the message's
``images`` array, like images. Capability comes from ``/api/show``; requests
with audio are sent with ``think = false`` (Gemma + audio + thinking,
ollama#16584).
"""

from __future__ import annotations

import json
import time
import urllib.error
from collections.abc import Generator
from typing import Any

from codeagents.core.budget.params import load_params
from codeagents.core.config import ModelProfile
from codeagents.core.runtime.providers.base import (
    OUTPUT_LIMIT_MESSAGE,
    BaseProvider,
    RuntimeErrorWithHint,
    emit_tool_calls,
    humanize_runtime_error,
    map_think_level,
    parse_embedding_response,
    per_second,
    pop_reasoning,
    rechunk_for_animation,
    resolve_messages,
    resolve_tool_schemas,
    stall_event,
    stream_timeouts,
    tool_arguments_to_json,
    tool_arguments_to_object,
    PROGRESS_EVERY,
    WatchedStream,
    busy_wait_notice,
)
from codeagents.core.runtime.providers.activity import local_ollama_probe
from codeagents.core.runtime.providers.tool_quirks import adapt_tool_schemas
from codeagents.core.schemas import Chat, FunctionSpec

_EFFORT_LEVELS = {"low", "medium", "high"}


class OllamaNativeProvider(BaseProvider):
    kind = "ollama"

    @property
    def _root(self) -> str:
        root = self.config.base_url.rstrip("/")
        for suffix in ("/v1", "/api"):
            if root.endswith(suffix):
                root = root[: -len(suffix)]
        return root

    # Payload ───────────────────────────────────────────────────────────

    def _activity_probe(self, model_name: str) -> Any:
        if self.quirks.get("activity_probe") is False:
            return None
        root = self._root
        return local_ollama_probe(
            root, model_name, show=lambda: self._ollama_show(root, model_name)
        )

    def _num_ctx(self, params: Any) -> int:
        num_ctx = int(getattr(params, "num_ctx", 0) or 0)
        cap = self.quirks.get("max_num_ctx")
        if isinstance(cap, int) and cap > 0 and (num_ctx <= 0 or num_ctx > cap):
            num_ctx = cap
        return num_ctx

    def _options(
        self, params: Any, *, temperature: float | None, max_tokens: int | None
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": params.temperature if temperature is None else temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "min_p": params.min_p,
            "repeat_penalty": params.repeat_penalty,
            "repeat_last_n": params.repeat_last_n,
        }
        num_ctx = self._num_ctx(params)
        if num_ctx > 0:
            options["num_ctx"] = num_ctx
        options["num_predict"] = max_tokens if max_tokens is not None else params.output_cap()
        if params.presence_penalty:
            options["presence_penalty"] = params.presence_penalty
        if params.frequency_penalty:
            options["frequency_penalty"] = params.frequency_penalty
        if params.seed:
            options["seed"] = params.seed
        if params.stop:
            options["stop"] = list(params.stop)
        extra = self.quirks.get("options")
        if isinstance(extra, dict):
            options.update(extra)
        return options

    def _think(self, model_name: str, reasoning_effort: str | None) -> bool | str | None:
        effort: Any = reasoning_effort
        if effort is None:
            effort = self.quirks.get("think")
        if effort is None:
            return None  # model default
        if isinstance(effort, bool):
            return effort
        level = str(effort).strip().lower()
        if level in {"none", "off", "false", "0", "disabled"}:
            return False
        if level in _EFFORT_LEVELS | {"minimal", "xhigh"}:
            # What the model reports (Ollama >= 0.40 /api/show thinking.values).
            mapped = map_think_level(level, self._ollama_think_values(self._root, model_name))
            if mapped is not None:
                return mapped
            if level == "minimal":
                level = "low"
            elif level == "xhigh":
                level = "high"
            if self.quirks.get("think_levels") or "gpt-oss" in model_name.lower():
                return level
            return True
        if level in {"true", "on", "1", "enabled"}:
            return True
        return None

    def _convert_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        send_back = bool(self.quirks.get("send_back_reasoning", False))
        names_by_id: dict[str, str] = {}
        out: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role == "assistant":
                message, reasoning = pop_reasoning(message)
                text, images = _split_content(message.get("content"))
                converted: dict[str, Any] = {"role": "assistant", "content": text}
                if send_back and reasoning:
                    converted["thinking"] = reasoning
                calls = []
                for tc in message.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    name = str(fn.get("name", ""))
                    if tc.get("id"):
                        names_by_id[str(tc["id"])] = name
                    calls.append(
                        {
                            "function": {
                                "name": name,
                                "arguments": tool_arguments_to_object(fn.get("arguments")),
                            }
                        }
                    )
                if calls:
                    converted["tool_calls"] = calls
            elif role in {"tool", "function"}:
                text, _ = _split_content(message.get("content"))
                converted = {"role": "tool", "content": text}
                name = names_by_id.get(str(message.get("tool_call_id") or "")) or message.get("name")
                if name:
                    converted["tool_name"] = name
            else:
                text, images = _split_content(message.get("content"))
                converted = {"role": role or "user", "content": text}
                if images:
                    converted["images"] = images
            out.append(converted)
        return out

    def _build_payload(
        self,
        *,
        model: ModelProfile,
        messages: list[dict[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
        reasoning_effort: str | None,
        tool_schemas: list[dict[str, Any]] | None,
        audio_sent: bool = False,
    ) -> dict[str, Any]:
        params = load_params(model.name, default_temperature=model.temperature)
        payload: dict[str, Any] = {
            "model": model.name,
            "messages": self._convert_messages(messages),
            "stream": True,
            "options": self._options(params, temperature=temperature, max_tokens=max_tokens),
        }
        if tool_schemas:
            payload["tools"] = adapt_tool_schemas(model.name, tool_schemas)
        think = self._think(model.name, reasoning_effort)
        if audio_sent:
            think = False  # Gemma + audio + thinking produces garbage (#16584)
        if think is not None:
            payload["think"] = think
        keep_alive = self.config.keep_alive
        if keep_alive is None:
            keep_alive = self.quirks.get("keep_alive")
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        extra = self.quirks.get("extra_body")
        if isinstance(extra, dict):
            payload.update(extra)
        return payload

    # Chat ──────────────────────────────────────────────────────────────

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
    ) -> Generator[dict[str, Any], None, None]:
        messages, audio = self._prepare_audio(model, resolve_messages(chat, messages))
        payload = self._build_payload(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            tool_schemas=resolve_tool_schemas(tools, tool_schemas),
            audio_sent=audio.sent,
        )
        yield from self._audio_notice(model, audio)
        request = self._request(f"{self._root}/api/chat", payload)
        timeouts = stream_timeouts(self.config, request.data)
        started = time.perf_counter()
        # Ollama sends a tool call only once it is complete: ask the local
        # runner whether it still computes before calling silence a stall.
        stream = WatchedStream(
            self.opener,
            request,
            timeouts,
            busy=self._activity_probe(model.name),
            hard_limit=float(self.config.timeout or 0),
            progress_every=PROGRESS_EVERY,
        )
        try:
            # Progress notices while a busy runtime sends nothing yet.
            yield from stream.opening()
        except urllib.error.HTTPError as exc:
            stream.close()
            detail = exc.read().decode("utf-8", errors="replace")
            yield {"type": "error", "message": humanize_runtime_error(exc.code, detail)}
            return
        except urllib.error.URLError as exc:
            stream.close()
            if isinstance(exc.reason, TimeoutError) and timeouts.idle is not None:
                yield stall_event(timeouts.first_byte, before_first_token=True)
            else:
                yield {"type": "error", "message": f"Runtime unavailable ({self.id}): {exc}"}
            return
        except TimeoutError:
            stream.close()
            yield stall_event(
                stream.silent_for or timeouts.first_byte,
                before_first_token=True,
                capped=stream.capped,
            )
            return
        except BaseException:
            # GeneratorExit: the caller stopped reading during a progress
            # notice; end the request too.
            stream.close()
            raise

        content_len = 0
        final: dict[str, Any] | None = None
        accumulated: dict[int, dict[str, Any]] = {}
        try:
            for event in parse_ollama_stream(stream.lines(), accumulated):
                if event.get("type") == "_final":
                    final = event["chunk"]
                    continue
                if event.get("type") == "delta":
                    content_len += len(event.get("content", ""))
                yield event
            if accumulated:
                yield from emit_tool_calls(accumulated)
            if final and final.get("done_reason") == "length":
                yield {"type": "error", "message": OUTPUT_LIMIT_MESSAGE}
        except TimeoutError:
            silent_for = stream.silent_for or (
                timeouts.idle if stream.received and timeouts.idle else timeouts.first_byte
            )
            yield stall_event(
                silent_for, before_first_token=not stream.received, capped=stream.capped
            )
        except OSError as exc:
            yield {"type": "error", "message": f"Runtime stream interrupted: {exc}"}
        finally:
            stream.close()
            self._log(
                model=model.name,
                payload={k: v for k, v in payload.items() if k != "stream"},
                started=started,
                response={"streamed": True, "content_length": content_len},
            )
        if stream.waited_busy >= 1:
            yield busy_wait_notice(stream)

        if final is not None:
            prompt_tokens = int(final.get("prompt_eval_count", 0) or 0)
            completion_tokens = int(final.get("eval_count", 0) or 0)
            usage: dict[str, Any] = {
                "type": "context_usage",
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "context_window": self.loaded_context_length(model.name)
                or int(payload["options"].get("num_ctx", 0) or 0),
            }
            # Durations are in nanoseconds; the decode rate is what drops
            # when the Mac throttles or swaps.
            for key, count, duration in (
                ("tokens_per_second", completion_tokens, final.get("eval_duration")),
                ("prompt_tokens_per_second", prompt_tokens, final.get("prompt_eval_duration")),
            ):
                rate = per_second(count, (duration or 0) / 1e9)
                if rate is not None:
                    usage[key] = rate
            yield usage
        yield {"type": "done"}

    def complete_json(
        self,
        *,
        model: ModelProfile,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        max_tokens: int = 2048,
    ) -> str | None:
        """Ollama structured output: ``format`` = the JSON schema."""
        payload = self._build_payload(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
            reasoning_effort=None,
            tool_schemas=None,
        )
        payload["stream"] = False
        payload["format"] = schema
        started = time.perf_counter()
        try:
            request = self._request(f"{self._root}/api/chat", payload)
            timeout = float(self.quirks.get("request_timeout", 120))
            with self.opener.open(request, timeout=timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            self._log(model=model.name, payload=payload, started=started, error=str(exc))
            return None
        self._log(model=model.name, payload=payload, started=started, response=raw)
        content = (raw.get("message") or {}).get("content") if isinstance(raw, dict) else None
        return content if isinstance(content, str) and content.strip() else None

    # Embeddings / discovery ────────────────────────────────────────────

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        # The provider's own embedding model wins: callers pass
        # [runtime].embedding_model, which may name another runtime's model.
        selected = self.config.embedding_model or model
        if not selected:
            raise RuntimeErrorWithHint(
                f"No embedding model configured for provider '{self.id}'."
            )
        payload: dict[str, Any] = {"model": selected, "input": texts}
        started = time.perf_counter()
        try:
            with self.opener.open(self._request(f"{self._root}/api/embed", payload), timeout=120) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            message = self._http_error_message(exc)
            self._log(model=selected, payload={**payload, "input": f"{len(texts)} texts"},
                      started=started, error=message)
            raise RuntimeErrorWithHint(f"Embedding failed on '{self.id}': {message}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeErrorWithHint(
                f"Embedding runtime is unavailable at {self.config.base_url}."
            ) from exc
        vectors = parse_embedding_response(raw)
        if len(vectors) != len(texts):
            raise RuntimeErrorWithHint(
                f"Embedding runtime returned {len(vectors)} vectors for {len(texts)} inputs."
            )
        return vectors

    def list_models(self) -> list[str]:
        try:
            raw = self._get_json(f"{self._root}/api/tags", timeout=10)
        except urllib.error.HTTPError as exc:
            raise RuntimeErrorWithHint(
                f"Ollama returned {self._http_error_message(exc)} at {self.config.base_url}"
            ) from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise RuntimeErrorWithHint(f"Ollama is unavailable at {self.config.base_url}.") from exc
        models = raw.get("models", []) if isinstance(raw, dict) else []
        names = [m.get("name") or m.get("model") for m in models if isinstance(m, dict)]
        return sorted(n for n in names if n)

    def loaded_context_length(self, model_name: str) -> int | None:
        try:
            raw = self._get_json(f"{self._root}/api/ps", timeout=2)
        except Exception:
            return None
        for item in raw.get("models", []) if isinstance(raw, dict) else []:
            if item.get("name") == model_name or item.get("model") == model_name:
                n = item.get("context_length")
                return int(n) if isinstance(n, int) and n > 0 else None
        return None

    def reported_audio(self, model_name: str) -> bool | None:
        flag = super().reported_audio(model_name)
        if flag is not None:
            return flag
        return self._ollama_reports_audio(self._root, model_name)

    def context_window_hint(self, model: ModelProfile) -> int | None:
        override = self.quirks.get("context_window")
        if isinstance(override, int) and override > 0:
            return override
        if isinstance(self.quirks.get("max_num_ctx"), int):
            # The budget reads num_ctx from the params file; tell it the cap.
            params = load_params(model.name, default_temperature=model.temperature)
            return self._num_ctx(params) or None
        # Otherwise the params file's num_ctx is exactly what we send.
        return None


def parse_ollama_stream(
    lines: Any, accumulated: dict[int, dict[str, Any]]
) -> Generator[dict[str, Any], None, None]:
    """NDJSON chunks of ``/api/chat`` → normalized events.

    Tool calls arrive whole (arguments as an object); they are announced
    immediately and collected into ``accumulated`` for the caller to flush.
    The final ``done`` chunk is surfaced as ``{"type": "_final", "chunk": ...}``.
    Events among the lines (a :class:`WatchedStream`'s progress notices)
    pass through.
    """
    next_index = len(accumulated)
    for line in lines:
        if isinstance(line, dict):
            yield line
            continue
        if not line:
            continue
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        if chunk.get("error"):
            err = chunk["error"]
            yield {"type": "error", "message": str(err.get("message", err) if isinstance(err, dict) else err)}
            continue
        message = chunk.get("message") or {}
        thinking = message.get("thinking") or ""
        if isinstance(thinking, str) and thinking:
            yield {"type": "thinking", "content": thinking}
        content = message.get("content") or ""
        if isinstance(content, str) and content:
            yield {"type": "delta", "content": content}
        for tc in message.get("tool_calls") or []:
            fn = (tc or {}).get("function") or {}
            name = str(fn.get("name", ""))
            arguments = tool_arguments_to_json(fn.get("arguments"))
            index = next_index
            next_index += 1
            accumulated[index] = {"name": name, "arguments": arguments}
            yield {"type": "tool_call_start", "index": index, "name": name}
            for sub in rechunk_for_animation(arguments):
                yield {"type": "tool_call_delta", "index": index, "delta": sub, "name": name}
        if chunk.get("done"):
            yield {"type": "_final", "chunk": chunk}


def _split_content(content: Any) -> tuple[str, list[str]]:
    """OpenAI content (str or parts) → (text, base64 images/audio) for Ollama."""
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    texts: list[str] = []
    images: list[str] = []
    for part in content if isinstance(content, list) else [content]:
        if isinstance(part, str):
            texts.append(part)
            continue
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
        elif part.get("type") == "image_url":
            ref = part.get("image_url")
            url = ref.get("url") if isinstance(ref, dict) else ref
            if isinstance(url, str) and url.startswith("data:") and "," in url:
                images.append(url.split(",", 1)[1])
            elif isinstance(url, str):
                texts.append(f"[image: {url}]")
        elif part.get("type") == "input_audio":
            # Ollama decodes WAV clips passed in ``images`` (same field).
            data = (part.get("input_audio") or {}).get("data")
            if isinstance(data, str) and data:
                images.append(data)
    return "\n".join(texts), images


__all__ = ["OllamaNativeProvider", "parse_ollama_stream"]
