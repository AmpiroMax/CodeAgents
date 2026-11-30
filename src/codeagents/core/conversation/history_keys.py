"""Stable identities for comparing stored and replayed conversation messages."""

import hashlib
import json
from typing import Any

from codeagents.core.conversation.tool_images import without_tool_image

_encode_key = json.JSONEncoder(ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode


def message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    text = content if isinstance(content, str) else ""
    if message.get("role") == "user":
        start = text.find("<environment>")
        if start >= 0 and text.rstrip().endswith("</environment>"):
            return text[:start].rstrip("\n")
    return text


def history_key(message: dict[str, Any], *, legacy_environment: bool = False) -> str:
    message = without_tool_image(message)
    if legacy_environment and message.get("role") == "user" and isinstance(message.get("content"), str):
        message = {**message, "content": message_text(message)}
    encoded = _encode_key(message)
    return hashlib.sha256(encoded.encode()).hexdigest()


def tool_results_end(messages: list[dict[str, Any]], start: int) -> int:
    """Return the first position after the tool results starting at start."""
    while start < len(messages) and messages[start].get("role") == "tool":
        start += 1
    return start
