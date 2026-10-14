"""OpenAI-compatible ``/chat/completions`` adapter.

Covers Ollama's ``/v1`` endpoint (the historical default), llama.cpp
``llama-server``, LM Studio, ``mlx_lm.server``, vllm-mlx and cloud APIs such
as OpenRouter, Meta Model API, Groq, DeepSeek, Gemini (OpenAI compat) and
Yandex AI Studio.

Server-specific behaviour is keyed by ``quirks.server``:

* ``"ollama"`` (auto-detected for port 11434) — sends the Ollama ``options``
  block and reads the real context window from ``/api/ps``;
* ``"llama.cpp"`` — sends ``top_k``/``min_p``/``repeat_penalty`` top-level and
  reads the window from ``/props``;
* ``"generic"`` — plain OpenAI fields only.

Audio goes out as ``{"type": "input_audio", "input_audio": {"data": <base64
WAV>, "format": "wav"}}`` parts (accepted by Ollama >= 0.40, llama-server and
mlx-vlm). Whether a model can listen comes from Ollama ``/api/show`` or
llama-server ``/props`` (else the family table); Ollama gets thinking turned
off for requests that carry audio (Gemma + audio + thinking, ollama#16584).
"""

from __future__ import annotations

import json
import time
import urllib.error
from collections.abc import Generator
from typing import Any
from urllib.parse import urlparse

from codeagents.core.budget.params import load_params
from codeagents.core.config import ModelProfile, ProviderConfig, RuntimeConfig
from codeagents.core.runtime.providers.base import (
    OUTPUT_LIMIT_MESSAGE,
    BaseProvider,
    ChatResult,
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
    PROGRESS_EVERY,
    WatchedStream,
    busy_wait_notice,
)
from codeagents.core.runtime.providers.activity import local_ollama_probe
from codeagents.core.runtime.providers.tool_quirks import adapt_tool_schemas
from codeagents.core.schemas import Chat, FunctionSpec


def _detect_server(config: ProviderConfig) -> str:
    server = str(config.quirks.get("server") or "").strip().lower()
    if server in {"ollama", "llama.cpp", "generic"}:
        return server
    if server in {"llamacpp", "llama-server", "llama_cpp"}:
        return "llama.cpp"
    try:
        port = urlparse(config.base_url).port
    except ValueError:
        port = None
    return "ollama" if port == 11434 else "generic"


class OpenAICompatProvider(BaseProvider):
    kind = "openai_compat"

    def __init__(self, config: ProviderConfig | RuntimeConfig) -> None:
        if isinstance(config, RuntimeConfig):
            config = ProviderConfig.from_runtime(config)
        super().__init__(config)
        self.server = _detect_server(config)

    @property
    def is_ollama(self) -> bool:
        return self.server == "ollama"

    @property
    def _base(self) -> str:
        return self.config.base_url.rstrip("/")

    @property
    def _root(self) -> str:
        """Server root without the ``/v1`` suffix (native endpoints live there)."""
        root = self._base
        return root[: -len("/v1")] if root.endswith("/v1") else root

    # Payload ───────────────────────────────────────────────────────────

    def _activity_probe(self, model_name: str) -> Any:
        # Ollama's /v1 also sends a tool call only once it is complete.
        if not self.is_ollama or self.quirks.get("activity_probe") is False:
            return None
        root = self._root
        return local_ollama_probe(
            root, model_name, show=lambda: self._ollama_show(root, model_name)
        )

    def _prepare_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop the agent's captured reasoning unless the provider needs it
        back (DeepSeek thinking + tools, some OpenRouter models)."""
        send_back = bool(self.quirks.get("send_back_reasoning", False))
        field = str(self.quirks.get("reasoning_field") or "reasoning_content")
        out: list[dict[str, Any]] = []
        for message in messages:
            if message.get("role") == "assistant":
                message, reasoning = pop_reasoning(message)
                if send_back and reasoning:
                    message = {**message, field: reasoning}
            out.append(message)
        return out

    def _build_payload(
        self,
        *,
        model: ModelProfile,
        messages: list[dict[str, Any]],
        stream: bool,
        temperature: float | None,
        max_tokens: int | None,
        reasoning_effort: str | None,
        tool_schemas: list[dict[str, Any]] | None,
        audio_sent: bool = False,
    ) -> tuple[dict[str, Any], Any]:
        params = load_params(model.name, default_temperature=model.temperature)
        payload: dict[str, Any] = {
            "model": model.name,
            "messages": self._prepare_messages(messages),
        }
        if stream:
            payload["stream"] = True
            if self.quirks.get("stream_usage", True):
                # Ask for a final usage block so we can surface real
                # prompt/completion token counts to the GUI.
                payload["stream_options"] = {"include_usage": True}
        fragment = params.openai_payload()
        options = fragment.pop("options", {})
        if self.is_ollama:
            fragment["options"] = options
        elif self.server == "llama.cpp":
            for key in ("top_k", "min_p", "repeat_penalty", "repeat_last_n"):
                if key in options:
                    fragment[key] = options[key]
        payload.update(fragment)
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if reasoning_effort and self.quirks.get("supports_reasoning_effort", True):
            # Thinking models accept "none" / "low" / "medium" / "high";
            # non-thinking models ignore it.
            payload["reasoning_effort"] = self._effort_for(model.name, reasoning_effort)
        if audio_sent and self.is_ollama and self.quirks.get("supports_reasoning_effort", True):
            # Gemma + audio + thinking produces garbage on Ollama (#16584).
            payload["reasoning_effort"] = "none"
        if tool_schemas:
            payload["tools"] = adapt_tool_schemas(model.name, tool_schemas) if self.is_ollama else tool_schemas
            choice = self.quirks.get("tool_choice")
            if choice and self.quirks.get("supports_tool_choice", True):
                payload["tool_choice"] = choice
        extra = self.quirks.get("extra_body")
        if isinstance(extra, dict):
            payload.update(extra)
        return payload, params

    def _effort_for(self, model_name: str, effort: str) -> str:
        """On Ollama, a level the model lacks becomes its nearest level
        (Ollama would use the model default instead, see map_think_level)."""
        level = effort.strip().lower()
        if not self.is_ollama or level in {"none", "off"}:
            return effort
        mapped = map_think_level(level, self._ollama_think_values(self._root, model_name))
        return mapped if isinstance(mapped, str) else effort

    # Chat ──────────────────────────────────────────────────────────────

    def chat_with_metrics(
        self,
        *,
        model: ModelProfile,
        chat: Chat,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> ChatResult:
        messages, audio = self._prepare_audio(model, chat.to_openai_messages())
        payload, _ = self._build_payload(
            model=model,
            messages=messages,
            stream=False,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            tool_schemas=None,
            audio_sent=audio.sent,
        )
        request = self._request(f"{self._base}/chat/completions", payload)
        timeout = float(self.quirks.get("request_timeout", 120))

        started = time.perf_counter()
        try:
            with self.opener.open(request, timeout=timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
            elapsed = time.perf_counter() - started
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            self._log(model=model.name, payload=payload, started=started,
                      error=f"HTTP {exc.code}: {detail}")
            raise RuntimeErrorWithHint(
                f"Runtime '{self.id}' returned HTTP {exc.code} for model '{model.name}': {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            self._log(model=model.name, payload=payload, started=started, error=str(exc))
            raise RuntimeErrorWithHint(self._unavailable_hint()) from exc
        self._log(model=model.name, payload=payload, started=started, response=raw)

        try:
            content = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeErrorWithHint(f"Unexpected runtime response: {raw}") from exc
        return ChatResult(content=content or "", elapsed_seconds=elapsed, raw=raw)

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
        """Stream tokens from the LLM as normalized event dicts (see base).

        Pass either `chat` or `messages` (raw OpenAI-format dicts).
        Pass either `tools` (FunctionSpec list) or `tool_schemas` (raw JSON).
        """
        messages, audio = self._prepare_audio(model, resolve_messages(chat, messages))
        resolved_schemas = resolve_tool_schemas(tools, tool_schemas)
        payload, params = self._build_payload(
            model=model,
            messages=messages,
            stream=True,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            tool_schemas=resolved_schemas,
            audio_sent=audio.sent,
        )
        yield from self._audio_notice(model, audio)
        request = self._request(f"{self._base}/chat/completions", payload)
        # Reads keep ticking as long as the runtime emits any byte; silence
        # longer than the stall timeout closes the request (stream_timeouts)
        # unless the runtime says it is still computing (WatchedStream).
        timeouts = stream_timeouts(self.config, request.data)

        started = time.perf_counter()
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

        reasoning_field = self.quirks.get("reasoning_field")
        accumulated_tool_calls: dict[int, dict[str, Any]] = {}
        last_finish: str | None = None
        full_content = ""
        usage_block: dict[str, Any] | None = None
        timings: dict[str, Any] = {}  # llama-server reports generation speed

        try:
            for line in stream.lines():
                if isinstance(line, dict):  # a progress notice of a busy silence
                    yield line
                    continue
                if not line or line == "data: [DONE]":
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if isinstance(chunk.get("error"), (dict, str)):
                    err = chunk["error"]
                    msg = err.get("message", json.dumps(err)) if isinstance(err, dict) else err
                    yield {"type": "error", "message": str(msg)}
                    continue

                # Final chunk in streaming mode carries usage but no choices.
                if isinstance(chunk.get("usage"), dict):
                    usage_block = chunk["usage"]
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]

                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                finish = choice.get("finish_reason")
                if finish:
                    last_finish = finish

                reasoning = ""
                if reasoning_field:
                    reasoning = delta.get(reasoning_field) or ""
                if not reasoning:
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if isinstance(reasoning, str) and reasoning:
                    yield {"type": "thinking", "content": reasoning}

                content = delta.get("content") or ""
                if content:
                    full_content += content
                    yield {"type": "delta", "content": content}

                for tc in delta.get("tool_calls") or []:
                    i = tc.get("index", 0)
                    fn = tc.get("function") or {}
                    is_new = i not in accumulated_tool_calls
                    if is_new:
                        accumulated_tool_calls[i] = {
                            "name": fn.get("name", ""),
                            "arguments": "",
                        }
                    if fn.get("name"):
                        accumulated_tool_calls[i]["name"] = fn["name"]
                    arg_chunk = fn.get("arguments", "") or ""
                    if not isinstance(arg_chunk, str):
                        arg_chunk = json.dumps(arg_chunk, ensure_ascii=False)
                    accumulated_tool_calls[i]["arguments"] += arg_chunk

                    if is_new:
                        yield {
                            "type": "tool_call_start",
                            "index": i,
                            "name": accumulated_tool_calls[i]["name"],
                        }
                    if arg_chunk:
                        # Some runtimes (Ollama harmony parser for gpt-oss) hand us
                        # the entire tool-call arguments in one chunk after the model
                        # finishes generating. Re-chunk into smaller pieces so the
                        # client sees a typing animation instead of a sudden blob.
                        nm = accumulated_tool_calls[i]["name"]
                        for sub in rechunk_for_animation(arg_chunk):
                            yield {
                                "type": "tool_call_delta",
                                "index": i,
                                "delta": sub,
                                "name": nm,
                            }

                # Some runtimes finish a tool-calling turn with "stop" instead
                # of "tool_calls"; flush on any finish reason.
                if finish and accumulated_tool_calls:
                    yield from emit_tool_calls(accumulated_tool_calls)
            # ...and on streams that end without any finish_reason at all.
            if accumulated_tool_calls:
                yield from emit_tool_calls(accumulated_tool_calls)
            if last_finish == "length":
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
                response={"streamed": True, "content_length": len(full_content)},
            )
        if stream.waited_busy >= 1:
            yield busy_wait_notice(stream)

        if usage_block is not None:
            usage_event: dict[str, Any] = {
                "type": "context_usage",
                "prompt_tokens": int(usage_block.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage_block.get("completion_tokens", 0) or 0),
                "total_tokens": int(usage_block.get("total_tokens", 0) or 0),
                "context_window": self.loaded_context_length(model.name)
                or self.context_window_hint(model)
                or int(getattr(params, "num_ctx", 0) or 0),
            }
            for key, timing in (
                ("tokens_per_second", "predicted_per_second"),
                ("prompt_tokens_per_second", "prompt_per_second"),
            ):
                rate = per_second(timings.get(timing), 1)
                if rate is not None:
                    usage_event[key] = rate
            yield usage_event

        yield {"type": "done"}

    def complete_json(
        self,
        *,
        model: ModelProfile,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        max_tokens: int = 2048,
    ) -> str | None:
        """``response_format`` json_schema (Ollama /v1, llama-server, OpenAI);
        ``quirks.supports_json_schema = false`` turns it off."""
        if not self.quirks.get("supports_json_schema", True):
            return None
        payload, _ = self._build_payload(
            model=model,
            messages=messages,
            stream=False,
            temperature=0.0,
            max_tokens=max_tokens,
            reasoning_effort=None,
            tool_schemas=None,
        )
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "tool_arguments", "schema": schema, "strict": False},
        }
        started = time.perf_counter()
        try:
            request = self._request(f"{self._base}/chat/completions", payload)
            timeout = float(self.quirks.get("request_timeout", 120))
            with self.opener.open(request, timeout=timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
            content = raw["choices"][0]["message"]["content"]
        except Exception as exc:
            self._log(model=model.name, payload=payload, started=started, error=str(exc))
            return None
        self._log(model=model.name, payload=payload, started=started, response=raw)
        return content if isinstance(content, str) and content.strip() else None

    # Embeddings / discovery ────────────────────────────────────────────

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        # The provider's own embedding model wins: callers pass
        # [runtime].embedding_model, which may name another runtime's model.
        selected_model = self.config.embedding_model or model
        if not selected_model:
            raise RuntimeErrorWithHint(
                "No embedding model configured. Set [runtime].embedding_model in config/models.toml."
            )
        payload: dict[str, Any] = {
            "model": selected_model,
            "input": texts,
        }
        request = self._request(f"{self._base}/embeddings", payload)
        started = time.perf_counter()
        try:
            with self.opener.open(request, timeout=120) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            self._log(model=selected_model, payload=payload, started=started,
                      error=f"HTTP {exc.code}: {detail}")
            raise RuntimeErrorWithHint(
                f"Embedding runtime returned HTTP {exc.code} for model '{selected_model}': {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            self._log(model=selected_model, payload=payload, started=started, error=str(exc))
            raise RuntimeErrorWithHint(
                f"Embedding runtime is unavailable at {self.config.base_url}."
            ) from exc

        vectors = parse_embedding_response(raw)
        if len(vectors) != len(texts):
            raise RuntimeErrorWithHint(
                f"Embedding runtime returned {len(vectors)} vectors for {len(texts)} inputs."
            )
        self._log(
            model=selected_model,
            payload={**payload, "input": f"{len(texts)} texts"},
            started=started,
            response={"embeddings": len(vectors), "dimensions": len(vectors[0]) if vectors else 0},
        )
        return vectors

    def list_models(self) -> list[str]:
        try:
            raw = self._get_json(f"{self._base}/models", timeout=10)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeErrorWithHint(
                f"Runtime returned HTTP {exc.code} at {self.config.base_url}: {detail}"
            ) from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise RuntimeErrorWithHint(
                f"Runtime is unavailable at {self.config.base_url}."
            ) from exc

        models = raw.get("data", []) if isinstance(raw, dict) else []
        names = [item.get("id") for item in models if isinstance(item, dict) and item.get("id")]
        return sorted(names)

    def loaded_context_length(self, model_name: str) -> int | None:
        """Context window the runtime really allocated for ``model_name``.

        Ollama's OpenAI-compatible endpoint ignores ``options.num_ctx``; the
        effective window is the server default (or ``OLLAMA_CONTEXT_LENGTH``)
        and is only visible through the native ``/api/ps``. llama-server
        reports its ``-c`` value at ``/props``. Returns None for other
        runtimes or when the model is not loaded yet.
        """
        if self.server not in {"ollama", "llama.cpp"}:
            return None
        root = self._root
        try:
            if self.server == "llama.cpp":
                raw = self._get_json(f"{root}/props", timeout=2)
                settings = raw.get("default_generation_settings", {}) if isinstance(raw, dict) else {}
                n = settings.get("n_ctx") or (raw.get("n_ctx") if isinstance(raw, dict) else None)
                return int(n) if isinstance(n, int) and n > 0 else None
            raw = self._get_json(f"{root}/api/ps", timeout=2)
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
        if self.server == "ollama":
            return self._ollama_reports_audio(self._root, model_name)
        if self.server == "llama.cpp":
            return self._llama_server_reports_audio(self._root)
        return None

    def _unavailable_hint(self) -> str:
        if self.config.locality == "local":
            return (
                "Local runtime is unavailable. Start Ollama, llama.cpp server, or an MLX "
                f"OpenAI-compatible server at {self.config.base_url}."
            )
        return f"Provider '{self.id}' is unreachable at {self.config.base_url}."


__all__ = ["OpenAICompatProvider"]
