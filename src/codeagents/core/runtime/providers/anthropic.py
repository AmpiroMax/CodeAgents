"""Anthropic Messages API adapter (``POST /v1/messages``, SSE streaming).

Maps the agent's OpenAI-format history onto Messages: leading ``system``
messages become the top-level ``system`` prompt (later ones — e.g. the
auto-recall block — become user text so the cached prefix stays stable),
``tool_calls`` become ``tool_use`` blocks and ``tool`` messages become
``tool_result`` blocks.

Provider quirks:

* ``anthropic_version`` — header value (default ``2023-06-01``);
* ``max_tokens`` — default output cap when the params file has none (8192);
* ``prompt_cache`` — add ``cache_control`` breakpoints (system, tools, last
  message); on by default only for ``api.anthropic.com``;
* ``thinking`` — ``"off"`` (default), ``"adaptive"`` or ``"enabled"``;
  ``thinking_budget`` sets ``budget_tokens`` for ``"enabled"``. Signed thinking
  blocks are replayed before the matching ``tool_use`` so tool loops work.
* ``context_window`` — window to report (else the profile's context_tokens).

The Messages API has no audio input: recordings are sent as text
placeholders (``[audio attachment: … — this model cannot listen to audio]``).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
from collections import OrderedDict
from collections.abc import Generator
from typing import Any
from urllib.parse import urlparse

from codeagents.observability.inference_progress import publish_inference_progress
from codeagents.observability.prompt_metrics import prompt_prepared
from codeagents.core.audio import AudioCaps
from codeagents.core.budget.params import load_params
from codeagents.core.config import ModelProfile
from codeagents.core.runtime.reasoning import OFF, ON, ReasoningOptions, effort_name
from codeagents.core.runtime.model_usage import track_model_call
from codeagents.core.runtime.providers.base import (
    BaseProvider,
    RuntimeErrorWithHint,
    auth_headers,
    emit_tool_calls,
    humanize_runtime_error,
    WatchedStream,
    pop_reasoning,
    resolve_messages,
    resolve_tool_schemas,
    stall_event,
    stream_timeouts,
    tool_arguments_to_object,
)
from codeagents.core.schemas import Chat, FunctionSpec

ANTHROPIC_VERSION = "2023-06-01"
_EPHEMERAL = {"type": "ephemeral"}
_THINKING_CACHE_MAX = 64


class AnthropicProvider(BaseProvider):
    kind = "anthropic"

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        # Signed thinking blocks by tool-call fingerprint (see module doc).
        self._thinking_cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        self._cache_lock = threading.Lock()

    @property
    def _api_root(self) -> str:
        base = self.config.base_url.rstrip("/")
        return base if base.endswith("/v1") else f"{base}/v1"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": str(self.quirks.get("anthropic_version") or ANTHROPIC_VERSION),
        }
        headers.update(auth_headers(self.config.auth_scheme, self.config.resolve_api_key()))
        headers.update(self.config.headers)
        return headers

    def _prompt_cache_enabled(self) -> bool:
        flag = self.quirks.get("prompt_cache")
        if isinstance(flag, bool):
            return flag
        host = (urlparse(self.config.base_url).hostname or "").lower()
        return host.endswith("anthropic.com")

    # Payload ───────────────────────────────────────────────────────────

    def reasoning_options(self, model: ModelProfile) -> ReasoningOptions:
        extra = self.quirks.get("extra_body") or {}
        if {"thinking", "output_config"}.intersection(extra):
            return ReasoningOptions()
        values = self._configured_reasoning_values(model)
        mode = self._thinking_mode(values)
        if mode not in {"adaptive", "enabled"}:
            return ReasoningOptions()
        if values is None and mode in {"adaptive", "enabled"}:
            values = (False, True)
        if mode != "adaptive":
            values = tuple(v for v in values or () if effort_name(v) in {OFF, ON})
        return ReasoningOptions(values or (), True)

    def _thinking_mode(self, values: tuple[bool | str, ...] | None) -> str:
        configured = self.quirks.get("thinking")
        if configured is not None:
            return str(configured).lower()
        if any(effort_name(v) not in {OFF, ON} for v in values or ()):
            return "adaptive"
        return "enabled" if any(effort_name(v) == ON for v in values or ()) else "off"

    def _thinking(self, mode: str) -> dict[str, Any] | None:
        if mode == "adaptive":
            return {"type": "adaptive"}
        if mode == "enabled":
            budget = self.quirks.get("thinking_budget")
            return {
                "type": "enabled",
                "budget_tokens": int(budget) if isinstance(budget, int) and budget >= 1024 else 8192,
            }
        return None

    def build_payload(
        self,
        *,
        model: ModelProfile,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        tool_schemas: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        params = load_params(model.name, default_temperature=model.temperature)
        messages, _ = self._prepare_audio(model, messages)
        system_text, converted = convert_messages(messages, thinking_lookup=self._lookup_thinking)
        tools = convert_tools(tool_schemas)
        limit = max_tokens
        if limit is None:
            limit = params.num_predict if params.num_predict and params.num_predict > 0 else None
        if limit is None:
            default_limit = self.quirks.get("max_tokens")
            limit = int(default_limit) if isinstance(default_limit, int) else 8192
        payload: dict[str, Any] = {
            "model": model.name,
            "max_tokens": limit,
            "messages": converted,
            "stream": True,
        }
        cache = self._prompt_cache_enabled()
        if system_text:
            block: dict[str, Any] = {"type": "text", "text": system_text}
            if cache:
                block["cache_control"] = dict(_EPHEMERAL)
            payload["system"] = [block]
        if tools:
            if cache:
                tools[-1] = {**tools[-1], "cache_control": dict(_EPHEMERAL)}
            payload["tools"] = tools
        if cache and converted:
            last = converted[-1]["content"]
            if last:
                last[-1] = {**last[-1], "cache_control": dict(_EPHEMERAL)}
        values = self._configured_reasoning_values(model)
        mode = self._thinking_mode(values)
        effort = effort_name(reasoning_effort) if reasoning_effort is not None else None
        if effort == "minimal" and not any(effort_name(v) == effort for v in values or ()):
            effort = OFF  # Legacy callers used minimal to disable extended thinking.
        thinking = self._thinking(mode)
        if thinking is not None and effort == OFF:
            payload["thinking"] = {"type": "disabled"}
        elif thinking is not None:
            payload["thinking"] = thinking
            if mode == "adaptive" and effort not in {None, ON}:
                payload["output_config"] = {"effort": effort}
            budget = thinking.get("budget_tokens")
            if isinstance(budget, int) and payload["max_tokens"] <= budget:
                payload["max_tokens"] = budget + 4096
        if thinking is None or effort == OFF:
            # Recent Claude models reject temperature together with top_p,
            # and thinking requires the default temperature — send only this.
            payload["temperature"] = params.temperature if temperature is None else temperature
        if params.stop:
            payload["stop_sequences"] = list(params.stop)
        extra = self.quirks.get("extra_body")
        if isinstance(extra, dict):
            payload.update(extra)
        return payload

    def audio_caps(self, model: ModelProfile) -> AudioCaps:
        # No audio input in the Messages API, whatever the model profile says.
        return AudioCaps(False, None, "provider")

    # Thinking replay ───────────────────────────────────────────────────

    def _remember_thinking(self, tool_calls: list[dict[str, Any]], blocks: list[dict[str, Any]]) -> None:
        if not tool_calls or not blocks:
            return
        key = _tool_fingerprint(tool_calls)
        with self._cache_lock:
            self._thinking_cache[key] = blocks
            self._thinking_cache.move_to_end(key)
            while len(self._thinking_cache) > _THINKING_CACHE_MAX:
                self._thinking_cache.popitem(last=False)

    def _lookup_thinking(self, tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not tool_calls:
            return []
        with self._cache_lock:
            return list(self._thinking_cache.get(_tool_fingerprint(tool_calls), []))

    # Chat ──────────────────────────────────────────────────────────────

    @track_model_call(stream=True)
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
        payload = self.build_payload(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            tool_schemas=resolve_tool_schemas(tools, tool_schemas),
        )
        yield from self._audio_notice(model, audio)
        if publish_inference_progress.get():
            yield prompt_prepared(payload, self.config.base_url)
        request = self._request(f"{self._api_root}/messages", payload)
        timeouts = stream_timeouts(self.config, request.data)
        started = time.perf_counter()
        stream = WatchedStream(self.opener, request, timeouts)
        try:
            stream.open()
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
                yield {"type": "error", "message": f"Provider '{self.id}' unavailable: {exc}"}
            return
        except TimeoutError:
            stream.close()
            yield stall_event(timeouts.first_byte, before_first_token=True)
            return
        except BaseException:
            stream.close()
            raise

        state = AnthropicStreamState()
        content_len = 0
        received = False
        try:
            lines = stream.lines()
            for event in parse_anthropic_stream(lines, state):
                received = True
                if event.get("type") == "delta":
                    content_len += len(event.get("content", ""))
                yield event
            tool_calls = [dict(v) for _, v in sorted(state.tools.items())]
            self._remember_thinking(tool_calls, state.thinking_blocks())
            if state.tools:
                yield from emit_tool_calls(state.tools)
        except TimeoutError:
            silent_for = timeouts.idle if received and timeouts.idle else timeouts.first_byte
            yield stall_event(silent_for, before_first_token=not received)
        except OSError as exc:
            yield {"type": "error", "message": f"Provider stream interrupted: {exc}"}
        finally:
            stream.close()
            self._log(
                model=model.name,
                payload={k: v for k, v in payload.items() if k != "stream"},
                started=started,
                response={
                    "streamed": True,
                    "content_length": content_len,
                    "stop_reason": state.stop_reason,
                },
            )

        if state.usage:
            prompt_tokens = state.prompt_tokens
            completion_tokens = int(state.usage.get("output_tokens", 0) or 0)
            yield {
                "type": "context_usage",
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "context_window": self.context_window_hint(model) or model.context_tokens or 0,
            }
        yield {"type": "done"}

    def list_models(self) -> list[str]:
        try:
            raw = self._get_json(f"{self._api_root}/models", timeout=10)
        except urllib.error.HTTPError as exc:
            raise RuntimeErrorWithHint(
                f"Provider '{self.id}' returned {self._http_error_message(exc)}"
            ) from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise RuntimeErrorWithHint(
                f"Provider '{self.id}' is unreachable at {self.config.base_url}."
            ) from exc
        data = raw.get("data", []) if isinstance(raw, dict) else []
        return sorted(item["id"] for item in data if isinstance(item, dict) and item.get("id"))


# ── wire-format helpers (pure; unit-tested) ─────────────────────────────


class AnthropicStreamState:
    def __init__(self) -> None:
        self.blocks: dict[int, dict[str, Any]] = {}
        self.tools: dict[int, dict[str, Any]] = {}
        self.usage: dict[str, Any] = {}
        self.stop_reason: str | None = None

    @property
    def prompt_tokens(self) -> int:
        u = self.usage
        return sum(
            int(u.get(k, 0) or 0)
            for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )

    def thinking_blocks(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _, block in sorted(self.blocks.items()):
            if block.get("type") == "thinking" and block.get("signature"):
                out.append(
                    {"type": "thinking", "thinking": block.get("thinking", ""),
                     "signature": block["signature"]}
                )
            elif block.get("type") == "redacted_thinking":
                out.append({"type": "redacted_thinking", "data": block.get("data", "")})
        return out


def parse_anthropic_stream(
    lines: Any, state: AnthropicStreamState
) -> Generator[dict[str, Any], None, None]:
    """SSE lines of ``/v1/messages`` → normalized events.

    Tool calls are announced on ``content_block_start`` and streamed through
    ``input_json_delta``; the complete calls stay in ``state.tools`` for the
    caller to flush once the message ends.
    """
    event_name = ""
    for line in lines:
        if not line:
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
            continue
        if not line.startswith("data:"):
            continue
        try:
            data = json.loads(line[5:].strip())
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        etype = data.get("type") or event_name
        if etype == "message_start":
            usage = (data.get("message") or {}).get("usage")
            if isinstance(usage, dict):
                state.usage.update(usage)
        elif etype == "content_block_start":
            index = int(data.get("index", 0))
            block = data.get("content_block") or {}
            btype = block.get("type")
            if btype == "tool_use":
                tool_index = len(state.tools)
                name = str(block.get("name", ""))
                state.blocks[index] = {"type": "tool_use", "tool_index": tool_index}
                initial = block.get("input")
                state.tools[tool_index] = {
                    "name": name,
                    "arguments": json.dumps(initial, ensure_ascii=False) if initial else "",
                }
                yield {"type": "tool_call_start", "index": tool_index, "name": name}
            elif btype == "thinking":
                state.blocks[index] = {
                    "type": "thinking",
                    "thinking": block.get("thinking", ""),
                    "signature": block.get("signature", ""),
                }
                if block.get("thinking"):
                    yield {"type": "thinking", "content": block["thinking"]}
            elif btype == "redacted_thinking":
                state.blocks[index] = {"type": "redacted_thinking", "data": block.get("data", "")}
            else:
                state.blocks[index] = {"type": btype or "text"}
                if btype == "text" and block.get("text"):
                    yield {"type": "delta", "content": block["text"]}
        elif etype == "content_block_delta":
            index = int(data.get("index", 0))
            delta = data.get("delta") or {}
            dtype = delta.get("type")
            block = state.blocks.setdefault(index, {"type": "text"})
            if dtype == "text_delta":
                text = delta.get("text", "")
                if text:
                    yield {"type": "delta", "content": text}
            elif dtype == "thinking_delta":
                text = delta.get("thinking", "")
                block["thinking"] = block.get("thinking", "") + text
                if text:
                    yield {"type": "thinking", "content": text}
            elif dtype == "signature_delta":
                block["signature"] = delta.get("signature", "")
            elif dtype == "input_json_delta" and block.get("type") == "tool_use":
                piece = delta.get("partial_json", "")
                tool = state.tools[block["tool_index"]]
                if piece:
                    # The block may have started with a non-empty ``input``;
                    # deltas then carry the whole object.
                    if tool["arguments"] and not tool.get("_streamed"):
                        tool["arguments"] = ""
                    tool["_streamed"] = True
                    tool["arguments"] += piece
                    yield {
                        "type": "tool_call_delta",
                        "index": block["tool_index"],
                        "delta": piece,
                        "name": tool["name"],
                    }
        elif etype == "message_delta":
            usage = data.get("usage")
            if isinstance(usage, dict):
                state.usage.update({k: v for k, v in usage.items() if v is not None})
            stop = (data.get("delta") or {}).get("stop_reason")
            if stop:
                state.stop_reason = stop
        elif etype == "error":
            err = data.get("error") or {}
            message = err.get("message") if isinstance(err, dict) else str(err)
            yield {"type": "error", "message": f"{err.get('type', 'error') if isinstance(err, dict) else 'error'}: {message}"}
    for tool in state.tools.values():
        tool.pop("_streamed", None)
        if not tool["arguments"].strip():
            tool["arguments"] = "{}"


def convert_tools(tool_schemas: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for schema in tool_schemas or []:
        fn = schema.get("function", schema) if isinstance(schema, dict) else {}
        name = fn.get("name")
        if not name:
            continue
        tool: dict[str, Any] = {
            "name": name,
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        }
        if fn.get("description"):
            tool["description"] = fn["description"]
        tools.append(tool)
    return tools


def convert_messages(
    messages: list[dict[str, Any]],
    *,
    thinking_lookup: Any = None,
) -> tuple[str, list[dict[str, Any]]]:
    """OpenAI-format messages → (system prompt, Anthropic messages)."""
    from codeagents.core.conversation.tool_images import image_part

    system_parts: list[str] = []
    out: list[dict[str, Any]] = []
    seen_conversation = False
    open_ids: list[str] = []  # tool_use ids still waiting for a result
    counter = 0

    def push(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for message in messages:
        role = message.get("role")
        if role == "system":
            text = _text_of(message.get("content"))
            if not text.strip():
                continue
            if not seen_conversation:
                system_parts.append(text)
            else:
                push("user", [{"type": "text", "text": f"<system-note>\n{text}\n</system-note>"}])
            continue
        seen_conversation = True
        if role == "assistant":
            _close_open_tools(out, open_ids)
            message, _ = pop_reasoning(message)
            calls = message.get("tool_calls") or []
            blocks: list[dict[str, Any]] = []
            if calls and thinking_lookup is not None:
                blocks.extend(
                    thinking_lookup(
                        [
                            {
                                "name": (tc.get("function") or {}).get("name", ""),
                                "arguments": (tc.get("function") or {}).get("arguments", ""),
                            }
                            for tc in calls
                        ]
                    )
                )
            text = _text_of(message.get("content"))
            if text.strip():
                blocks.append({"type": "text", "text": text})
            for tc in calls:
                fn = tc.get("function") or {}
                tool_id = _safe_tool_id(tc.get("id")) or f"toolu_{counter:04d}"
                counter += 1
                open_ids.append(tool_id)
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tool_id,
                        "name": str(fn.get("name", "")),
                        "input": tool_arguments_to_object(fn.get("arguments")),
                    }
                )
            push("assistant", blocks)
        elif role in {"tool", "function"}:
            text = _text_of(message.get("content")) or "(empty)"
            tool_id = _safe_tool_id(message.get("tool_call_id"))
            if tool_id in open_ids:
                open_ids.remove(tool_id)
            elif open_ids:
                tool_id = open_ids.pop(0)
            else:
                push("user", [{"type": "text", "text": f"Tool result:\n{text}"}])
                continue
            content = text
            if part := image_part(message):
                content = _content_blocks([{"type": "text", "text": text}, part])
            push("user", [{"type": "tool_result", "tool_use_id": tool_id, "content": content}])
        else:
            _close_open_tools(out, open_ids)
            push("user", _content_blocks(message.get("content")))
    _close_open_tools(out, open_ids)

    if not out or out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [{"type": "text", "text": "(continue)"}]})
    return "\n\n".join(system_parts), out


def _close_open_tools(out: list[dict[str, Any]], open_ids: list[str]) -> None:
    """Every tool_use needs a tool_result right after it; fill in gaps."""
    if not open_ids:
        return
    blocks = [
        {"type": "tool_result", "tool_use_id": tool_id, "content": "(no result recorded)"}
        for tool_id in open_ids
    ]
    open_ids.clear()
    if out and out[-1]["role"] == "user":
        out[-1]["content"][:0] = blocks
    else:
        out.append({"role": "user", "content": blocks})


def _content_blocks(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content.strip() else []
    blocks: list[dict[str, Any]] = []
    for part in content if isinstance(content, list) else [content]:
        if isinstance(part, str):
            if part.strip():
                blocks.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            text = part.get("text") or ""
            if text.strip():
                blocks.append({"type": "text", "text": text})
        elif part.get("type") == "image_url":
            ref = part.get("image_url")
            url = ref.get("url") if isinstance(ref, dict) else ref
            if not isinstance(url, str):
                continue
            if url.startswith("data:") and "," in url:
                header, data = url.split(",", 1)
                media_type = header[5:].split(";", 1)[0] or "image/png"
                blocks.append(
                    {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
                )
            else:
                blocks.append({"type": "image", "source": {"type": "url", "url": url}})
        elif part.get("type") == "input_audio":
            blocks.append(
                {"type": "text", "text": "[audio attachment — this model cannot listen to audio]"}
            )
    return blocks


def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in content if isinstance(content, list) else [content]:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and isinstance(part.get("text"), str):
            parts.append(part["text"])
    return "\n".join(parts)


def _safe_tool_id(raw: Any) -> str:
    """Anthropic tool ids must match ``^[a-zA-Z0-9_-]+$``."""
    if not raw:
        return ""
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(raw))


def _tool_fingerprint(tool_calls: list[dict[str, Any]]) -> str:
    canonical = [
        [str(tc.get("name", "")), tool_arguments_to_object(tc.get("arguments"))]
        for tc in tool_calls
    ]
    blob = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


__all__ = [
    "AnthropicProvider",
    "AnthropicStreamState",
    "convert_messages",
    "convert_tools",
    "parse_anthropic_stream",
]
