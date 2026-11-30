"""Stable identities for comparing stored and replayed conversation messages."""

import hashlib
import json
import re
from typing import Any

from codeagents.core.conversation.tool_images import without_tool_image

_ENV_NOTE_RE = re.compile(r"\n*<environment>.*?</environment>\s*$", re.S)


def message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    text = content if isinstance(content, str) else ""
    return _ENV_NOTE_RE.sub("", text) if message.get("role") == "user" else text


def history_key(message: dict[str, Any], *, legacy_environment: bool = False) -> str:
    message = without_tool_image(message)
    if legacy_environment and message.get("role") == "user" and isinstance(message.get("content"), str):
        message = {**message, "content": message_text(message)}
    encoded = json.dumps(message, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def tool_results_end(messages: list[dict[str, Any]], start: int) -> int:
    """Return the first position after the tool results starting at start."""
    while start < len(messages) and messages[start].get("role") == "tool":
        start += 1
    return start
