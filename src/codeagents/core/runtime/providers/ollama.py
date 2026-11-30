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
import re
import time
import urllib.error
from collections.abc import Generator
from typing import Any

from codeagents.observability.inference_progress import publish_inference_progress
from codeagents.observability.prompt_metrics import prompt_prepared
from codeagents.core.budget.context_overrides import ContextPreferences, context_preferences
from codeagents.core.budget.params import context_window_for, load_params
from codeagents.core.config import ModelProfile, ProviderConfig, REASONING_EFFORTS
from codeagents.core.runtime.model_usage import model_identity, track_model_call
from codeagents.core.runtime.reasoning import (
    OFF, OLLAMA_PREVIOUS_REASONING, ON, ReasoningOptions, ReasoningReplay, effort_name,
)
from codeagents.core.runtime.providers.base import (
    output_limit_event,
    BaseProvider,
    RuntimeErrorWithHint,
    emit_tool_calls,
    humanize_runtime_error,
    map_think_level,
    parse_embedding_response,
    per_second,
    pop_reasoning,
    resolve_messages,
    single_system_prompt,
    resolve_tool_schemas,
    stall_event,
    stream_timeouts,
    tool_arguments_to_json,
    tool_arguments_to_object,
    PROGRESS_EVERY,
    WatchedStream,
    busy_wait_notice,
)
from codeagents.core.runtime.providers.ollama_tool_preview import OllamaToolPreview
from codeagents.core.runtime.providers.activity import local_ollama_probe
from codeagents.core.runtime.providers.tool_quirks import adapt_tool_schemas
from codeagents.core.schemas import Chat, FunctionSpec

_QWEN_TOOL_REASONING = re.compile(r"qwen3[.-]([568])(?!\d)", re.IGNORECASE)


def qwen_reasoning_variant(model_name: str) -> str | None:
    match = _QWEN_TOOL_REASONING.search(model_name)
    return match[1] if match else None


def ollama_reasoning_replay(
    model_name: str, send_back: Any, *, renderer: str = "",
) -> ReasoningReplay:
    if send_back is not None:
        return ReasoningReplay(send_back=bool(send_back))
    if renderer:
        # /api/show reports the effective prompt renderer. The response parser
        # and the model's tag can name different families.
        match = _QWEN_TOOL_REASONING.fullmatch(renderer)
        return ReasoningReplay(qwen_variant=match[1] if match else None)
    return ReasoningReplay(qwen_variant=qwen_reasoning_variant(model_name))


class OllamaNativeProvider(BaseProvider):
    kind = "ollama"

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self._no_sampled_tokens: set[str] = set()

    @property
    def _root(self) -> str:
        root = self.config.base_url.rstrip("/")
        for suffix in ("/v1", "/api"):
            if root.endswith(suffix):
                root = root[: -len(suffix)]
        return root

    def _ollama_metadata(self, model_name: str) -> dict[str, Any]:
        return self._ollama_show(self._root, model_name, timeout=0.5) or {}

    def reasoning_replay(self, model: ModelProfile | str) -> ReasoningReplay:
        name = model if isinstance(model, str) else model.name
        send_back = self.quirks.get("send_back_reasoning")
        renderer = self._ollama_metadata(name).get("renderer") if name and send_back is None else None
        return ollama_reasoning_replay(
            name, send_back, renderer=renderer.strip() if isinstance(renderer, str) else "",
        )

    # Payload ───────────────────────────────────────────────────────────

    def _activity_probe(self, model_name: str) -> Any:
        if self.quirks.get("activity_probe") is False:
            return None
        root = self._root
        return local_ollama_probe(
            root, model_name, show=lambda: self._ollama_show(root, model_name)
        )

    def cap_context_window(self, num_ctx: int) -> int:
        cap = self.quirks.get("max_num_ctx")
        if type(cap) is int and cap > 0 and (num_ctx <= 0 or num_ctx > cap):
            num_ctx = cap
        return num_ctx

    def _context_preferences(self, model: ModelProfile) -> ContextPreferences:
        if self.config.locality == "local" and not model.name.lower().endswith("-cloud"):
            return context_preferences(model.key)
        return ContextPreferences()

    def default_context_window(self, model: ModelProfile) -> int:
        extra = self.quirks.get("extra_body")
        wire_options = extra.get("options") if isinstance(extra, dict) else None
        for options in (wire_options, self.quirks.get("options")):
            n = options.get("num_ctx") if isinstance(options, dict) else None
            if type(n) is int and n > 0:
                return n
        return context_window_for(model.name)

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
        num_ctx = int(getattr(params, "num_ctx", 0) or 0)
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

    def reasoning_options(self, model: ModelProfile) -> ReasoningOptions:
        if "think" in (self.quirks.get("extra_body") or {}):
            return ReasoningOptions()
        options = self._think_options(model.name, self._configured_reasoning_values(model))
        return ReasoningOptions(options.values, self.quirks.get("think", options.default))

    def _think_options(self, model_name: str, configured: tuple[bool | str, ...] | None) -> ReasoningOptions:
        if configured is not None:
            return ReasoningOptions(configured)
        return self._ollama_reasoning_options(self._root, model_name)

    def _think(
        self, model_name: str, reasoning_effort: str | None, *, configured: tuple[bool | str, ...] | None = None
    ) -> bool | str | None:
        effort: Any = reasoning_effort
        if effort is None:
            effort = self.quirks.get("think")
        if effort is None:
            return None  # model default
        if isinstance(effort, bool):
            return effort
        level = effort_name(str(effort))
        if level in (OFF, ON) and configured is None:
            return level == ON
        values = self._think_options(model_name, configured).values
        mapped = map_think_level(level, values)
        if mapped is not None or values or configured is not None:
            return mapped
        if level not in REASONING_EFFORTS:
            return None
        if self.quirks.get("think_levels") or "gpt-oss" in model_name.lower():
            if level == "minimal":
                return "low"
            return level if level in {"low", "medium", "high"} else "high"
        return True

    def _convert_messages(
        self, messages: list[dict[str, Any]], *, model_name: str = "",
    ) -> list[dict[str, Any]]:
        from codeagents.core.conversation.tool_images import images_as_user_content

        prepared = images_as_user_content(messages)
        replay = None
        latest = next((m for m in reversed(prepared) if m.get("role") == "assistant"), None)
        last_user = next((i for i in range(len(prepared) - 1, -1, -1) if prepared[i].get("role") == "user"), -1)
        names_by_id: dict[str, str] = {}
        out: list[dict[str, Any]] = []
        for i, message in enumerate(prepared):
            role = message.get("role")
            if role == "assistant":
                is_latest = message is latest
                message, reasoning = pop_reasoning(message)
                text, images = _split_content(message.get("content"))
                converted: dict[str, Any] = {"role": "assistant", "content": text}
                if reasoning:
                    form = message.get(OLLAMA_PREVIOUS_REASONING)
                    if form not in ("thinking", "partial"):
                        if replay is None:
                            replay = self.reasoning_replay(model_name)
                        qwen = replay.qwen_variant
                        if replay.send_back or (qwen and (i > last_user or (is_latest and qwen == "8"))):
                            form = "thinking"
                        elif qwen and is_latest:
                            form = "partial"
                    if form == "thinking":
                        converted["thinking"] = reasoning
                    elif form == "partial":
                        converted["content"] = f"{text}\n\n[Partial reasoning]\n{reasoning}\n[/Partial reasoning]"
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
            "messages": self._convert_messages(single_system_prompt(messages), model_name=model.name),
            "stream": True,
            "options": self._options(params, temperature=temperature, max_tokens=max_tokens),
        }
        if tool_schemas:
            payload["tools"] = adapt_tool_schemas(model.name, tool_schemas)
        think = self._think(model.name, reasoning_effort, configured=self._configured_reasoning_values(model))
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
        options = payload.get("options")
        preferences = self._context_preferences(model)
        num_ctx = options.get("num_ctx", 0) if isinstance(options, dict) else 0
        if preferences.safe_max_tokens is not None and (type(num_ctx) is not int or num_ctx <= 0):
            num_ctx = self.default_context_window(model)
        num_ctx = preferences.request(num_ctx)
        if type(num_ctx) is int and (capped := self.cap_context_window(num_ctx)) > 0:
            payload["options"] = {**(options if isinstance(options, dict) else {}), "num_ctx": capped}
        if model.draft_num_predict is not None:
            payload["options"] = {**payload["options"], "draft_num_predict": model.draft_num_predict}
        return payload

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
        payload = self._build_payload(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            tool_schemas=resolve_tool_schemas(tools, tool_schemas),
            audio_sent=audio.sent,
        )
        # The native parser buffers calls until complete. Supported local runners
        # can also stream the sampled token bytes while that parser is busy.
        local_tools = payload.get("tools") and self.config.locality == "local" and not model.name.endswith("-cloud")
        preview = bool(local_tools and "logprobs" not in payload and model.name not in self._no_sampled_tokens)
        if preview:
            payload["logprobs"] = True
        yield from self._audio_notice(model, audio)
        yield from self._stream_payload(model, payload, preview=preview)

    def _stream_payload(
        self, model: ModelProfile, payload: dict[str, Any], *, preview: bool,
    ) -> Generator[dict[str, Any], None, None]:
        if publish_inference_progress.get():
            yield prompt_prepared(payload, self.config.base_url)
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
            if preview and exc.code in {400, 422, 500, 501} and "logprob" in detail.lower():
                self._no_sampled_tokens.add(model.name)
                fallback = {k: v for k, v in payload.items() if k != "logprobs"}
                yield from self._stream_payload(model, fallback, preview=False)
                return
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
        emitted_calls = 0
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
            for call in emit_tool_calls(accumulated):
                emitted_calls += 1
                yield call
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
                response={
                    "streamed": True, "content_length": content_len,
                    "received_done": final is not None,
                    "done_reason": final.get("done_reason") if final is not None else None,
                    "emitted_tool_calls": emitted_calls,
                },
            )
        if stream.waited_busy >= 1:
            yield busy_wait_notice(stream)

        if final is not None:
            prompt_tokens = int(final.get("prompt_eval_count", 0) or 0)
            completion_tokens = int(final.get("eval_count", 0) or 0)
            runtime_window = self.loaded_context_length(model.name)
            usage: dict[str, Any] = {
                "type": "context_usage",
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "runtime_context_window": runtime_window,
                "context_window": runtime_window or int(payload["options"].get("num_ctx", 0) or 0),
            }
            cached = final.get("prompt_eval_cached_count")
            evaluated = prompt_tokens
            if type(cached) is int and 0 <= cached <= prompt_tokens:
                evaluated -= cached
                usage.update(cached_prompt_tokens=cached, prompt_processed_tokens=evaluated)
            for field, duration in (
                ("prefill_seconds", final.get("prompt_eval_duration")),
                ("model_load_seconds", final.get("load_duration")),
            ):
                if isinstance(duration, (int, float)) and duration >= 0:
                    usage[field] = duration / 1e9
            # Durations are in nanoseconds; the decode rate is what drops
            # when the Mac throttles or swaps.
            for key, count, duration in (
                ("tokens_per_second", completion_tokens, final.get("eval_duration")),
                ("prompt_tokens_per_second", evaluated, final.get("prompt_eval_duration")),
            ):
                rate = per_second(count, (duration or 0) / 1e9)
                if rate is not None:
                    usage[key] = rate
            if final.get("done_reason") == "length":
                yield output_limit_event(prompt_tokens, completion_tokens, usage["context_window"])
            yield usage
        yield {"type": "done"}

    @track_model_call()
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

    @track_model_call(embedding=True)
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
        key = model_identity("ollama", model_name)
        for item in (raw.get("models") or []) if isinstance(raw, dict) else []:
            name = (item.get("name") or item.get("model")) if isinstance(item, dict) else None
            if isinstance(name, str) and model_identity("ollama", name) == key:
                n = item.get("context_length")
                return int(n) if isinstance(n, int) and n > 0 else None
        return None

    def reported_audio(self, model_name: str) -> bool | None:
        flag = super().reported_audio(model_name)
        if flag is not None:
            return flag
        return self._ollama_reports_audio(self._root, model_name)

    def context_window_hint(self, model: ModelProfile) -> int | None:
        preferences = self._context_preferences(model)
        override = self.quirks.get("context_window")
        if preferences.context_window is None and type(override) is int and override > 0:
            if preferences.safe_max_tokens is None:
                return override
            return min(override, self.cap_context_window(preferences.request(self.default_context_window(model))))
        return self.cap_context_window(preferences.request(self.default_context_window(model))) or None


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
    preview = OllamaToolPreview()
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
        calls = message.get("tool_calls") or []
        if thinking or content:
            # These tokens are already visible. Literal markup in prose or
            # reasoning must never open a tool card.
            if preview.header or preview.name:
                preview = OllamaToolPreview()
        elif not calls and chunk.get("logprobs"):
            yield from preview.feed(chunk["logprobs"], next_index)
        for tc in calls:
            fn = (tc or {}).get("function") or {}
            name = str(fn.get("name", ""))
            arguments = tool_arguments_to_json(fn.get("arguments"))
            index = next_index
            next_index += 1
            accumulated[index] = {"name": name, "arguments": arguments}
            if preview.name != name:
                # Announced from the complete call in this chunk, with no
                # earlier observation of its generation.
                yield {"type": "tool_call_start", "index": index, "name": name, "_whole_tool_call": True}
                yield {"type": "tool_call_delta", "index": index, "delta": arguments, "name": name}
            preview = OllamaToolPreview()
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
