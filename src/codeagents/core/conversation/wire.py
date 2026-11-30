"""Tool calls in provider requests, shared by live turns and saved chat replay."""

import json
from typing import Any

_encode = json.JSONEncoder(ensure_ascii=False).encode


def replay_arguments(raw: Any) -> str:
    """Tool-call arguments serialized the way a replay of the saved chat
    renders them (``AssistantMessage.to_openai``), so the next request's
    history is a byte-for-byte prefix extension of this one."""
    if isinstance(raw, dict):
        return _encode(raw)
    if not isinstance(raw, str):
        return str(raw)
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return raw
    return _encode(value) if isinstance(value, dict) else raw


def wire_tool_call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": replay_arguments(arguments)},
    }
