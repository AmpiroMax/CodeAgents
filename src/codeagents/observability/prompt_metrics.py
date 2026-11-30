"""Estimate token attribution on the payload that actually reaches a provider."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from codeagents.core.budget.token_counter import TokenBudget

_PARTIAL_THINKING = re.compile(r"\[Partial reasoning\](.*?)\[/Partial reasoning\]", re.S)
_ESTIMATED_MEDIA_TOKENS = 256
_SYSTEM_SUFFIX = re.compile(r"(?m)^<(?:environment|file-mentions|task-reminder)>")
_COMPACTED_HISTORY = re.compile(r"<compacted-history>.*?</compacted-history>", re.S)
_AUTO_RECALL_START = "[auto-recall] Earlier in this chat"
_IGNORED_WIRE_KEYS = frozenset({"cache_control"})
_COUNTER = TokenBudget()
MAX_TOOL_SCHEMA_NAMES = 32
MAX_TOOL_NAME_LENGTH = 128


def _tokens(text: str) -> int:
    return _COUNTER.estimate_raw(extra_text=text)


def _encoded(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _tool_tokens(value: Any) -> int:
    return _tokens(_encoded(value)) if value else 0


def _text_counts(text: str, role: str, counts: Counter[str]) -> None:
    if role == "assistant":
        thoughts = _PARTIAL_THINKING.findall(text)
        counts["reasoning"] += sum(_tokens(think) for think in thoughts)
        counts["assistant"] += _tokens(_PARTIAL_THINKING.sub("", text))
    elif role in {"system", "developer"}:
        summaries = _COMPACTED_HISTORY.findall(text)
        counts["summary"] += sum(_tokens(summary) for summary in summaries)
        counts["system"] += _tokens(_COMPACTED_HISTORY.sub("", text))
    elif role in {"tool", "function"}:
        counts["tool_results"] += _tokens(text)
    else:
        if text.startswith(_AUTO_RECALL_START):
            recall, separator, remainder = text.partition("\n\n")
            if separator:
                counts["system"] += _tokens(recall)
                text = remainder
        marker = _SYSTEM_SUFFIX.search(text)
        if marker:
            counts["system"] += _tokens(text[marker.start():])
            text = text[:marker.start()]
        counts["user"] += _tokens(text)


@dataclass(frozen=True, slots=True)
class PromptPart:
    fingerprint: bytes
    counts: Counter[str]


def _stamp(value: Any) -> bytes:
    # Some APIs move cache_control markers on each request. These do not
    # represent a change to the body of the prompt seen by the model.
    def clean(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: clean(part) for key, part in item.items() if key not in _IGNORED_WIRE_KEYS}
        if isinstance(item, list):
            return [clean(part) for part in item]
        return item

    return hashlib.blake2b(_encoded(clean(value)).encode(), digest_size=16).digest()


def _message_part(message: dict[str, Any]) -> PromptPart:
    role = str(message.get("role", "user"))
    content = message.get("content")
    counts: Counter[str] = Counter(overhead=4)
    if isinstance(content, str):
        _text_counts(content, role, counts)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                _text_counts(block, role, counts)
                continue
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                _text_counts(str(block.get("text") or ""), role, counts)
            elif kind == "tool_use":
                counts["tool_calls"] += _tool_tokens(block)
            elif kind == "tool_result":
                result = block.get("content")
                if isinstance(result, str):
                    counts["tool_results"] += _tokens(result)
                elif isinstance(result, list):
                    counts.update(_message_part({"role": "tool", "content": result}).counts)
            elif kind in {"thinking", "redacted_thinking"}:
                counts["reasoning"] += _tokens(str(block.get("thinking") or block.get("data") or ""))
            elif kind in {"image_url", "image", "input_audio", "audio", "input_image"}:
                counts["attachments"] += _ESTIMATED_MEDIA_TOKENS
    for field in ("reasoning_content", "reasoning", "thinking"):
        if isinstance(value := message.get(field), str) and value:
            counts["reasoning"] += _tokens(value)
    counts["tool_calls"] += _tool_tokens(message.get("tool_calls"))
    images = message.get("images")
    if isinstance(images, list):
        counts["attachments"] += _ESTIMATED_MEDIA_TOKENS * len(images)
    return PromptPart(_stamp(message), +counts)


def prompt_prepared(payload: dict[str, Any], endpoint: str) -> dict[str, Any]:
    """Emit local metrics only. Fingerprints and token counts contain no prompt text."""
    tools = payload.get("tools")
    settings = {name: payload[name] for name in (
        "model", "think", "thinking", "reasoning_effort", "chat_template_kwargs", "tool_choice",
    ) if name in payload}
    options = payload.get("options")
    if isinstance(options, dict) and "num_ctx" in options:
        settings["num_ctx"] = options["num_ctx"]
    scope = _stamp((endpoint, settings))
    parts = [PromptPart(_stamp(tools), Counter(tool_schemas=_tool_tokens(tools)))]
    if system := payload.get("system"):
        parts.append(_message_part({"role": "system", "content": system}))
    parts.extend(_message_part(msg) for msg in payload.get("messages", []) if isinstance(msg, dict))
    event = {"type": "prompt_prepared", "scope": scope, "parts": parts}
    if isinstance(tools, list):
        names = []
        for schema in tools[:MAX_TOOL_SCHEMA_NAMES]:
            if isinstance(schema, dict):
                function = schema.get("function", schema)  # Ollama/OpenAI wrapper or Anthropic tool
                name = function.get("name") if isinstance(function, dict) else None
                if isinstance(name, str) and 0 < len(name) <= MAX_TOOL_NAME_LENGTH and name.isprintable():
                    names.append(name)
        if names:
            event["tool_schema_names"] = names
    return event


def describe_prompt(
    current: list[PromptPart], previous: list[PromptPart] | None,
) -> tuple[dict[str, int], dict[str, int]]:
    total: Counter[str] = Counter()
    for part in current:
        total.update(part.counts)
    if previous is None:
        return dict(+total), {}
    common = 0
    for now, before in zip(current, previous):
        if now.fingerprint != before.fingerprint:
            break
        common += sum(now.counts.values())
    old_tokens = sum(sum(part.counts.values()) for part in previous)
    available = Counter(part.fingerprint for part in previous)
    added: Counter[str] = Counter()
    for part in current:
        if available[part.fingerprint]:
            available[part.fingerprint] -= 1
        else:
            added.update(part.counts)
    return dict(+total), {
        "previous_tokens": old_tokens,
        "common_prefix_tokens": common,
        "new_tokens": sum(added.values()),
        **{f"new_{key}": value for key, value in (+added).items()},
    }
