"""The model's tool calls: recovered from text and replayed into history."""

from __future__ import annotations

import json
from typing import Any

# Marker in the notice emitted when tool calls are recovered from plain text;
# persistence uses it to drop that JSON from the saved assistant reply.
TEXT_TOOL_CALL_NOTICE = "tool call(s) as text"


def replay_arguments(raw: Any) -> str:
    """Tool-call arguments serialized the way a replay of the saved chat
    renders them (``AssistantMessage.to_openai``), so the next request's
    history is a byte-for-byte prefix extension of this one."""
    if isinstance(raw, dict):
        return json.dumps(raw, ensure_ascii=False)
    if not isinstance(raw, str):
        return str(raw)
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return raw
    return json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else raw


def parse_text_tool_calls(text: str, allowed: set[str]) -> list[dict[str, str]]:
    """Recover tool calls a model wrote as plain text.

    Smaller local models (and some chat templates) emit
    ``{"name": "write_file", "arguments": {...}}`` — bare, in ```json fences
    or inside ``<tool_call>`` tags — instead of structured ``tool_calls``.
    Only objects naming an allowed tool are accepted.
    """
    decoder = json.JSONDecoder()
    calls: list[dict[str, str]] = []
    pos = 0
    while True:
        start = text.find("{", pos)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except ValueError:
            pos = start + 1
            continue
        pos = end
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                continue
        if isinstance(name, str) and name in allowed and isinstance(args, dict):
            calls.append({"name": name, "arguments": json.dumps(args, ensure_ascii=False)})
    return calls
