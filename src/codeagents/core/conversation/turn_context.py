"""Replay turn-specific recall and workspace notes while the history prefix matches."""

import hashlib
import json
from collections import deque
from typing import Any

_encode = json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode


def with_turn_notes(message: dict[str, Any], before: str = "", after: str = "") -> dict[str, Any]:
    """Wrap the user's original content in this turn's recall and environment notes."""
    content = message.get("content")
    if isinstance(content, list):
        parts = content.copy()
        if before:
            parts.insert(0, {"type": "text", "text": before})
        if after:
            parts.append({"type": "text", "text": after})
        return {**message, "content": parts}
    return {**message, "content": "\n\n".join(filter(None, (before, content, after)))}


def replay_turn_notes(
    cache: deque[tuple[bytes, tuple[str, str]]], raw: list[dict[str, Any]], prepared: list[dict[str, Any]],
    *, scope: tuple[str, ...], notes: tuple[str, str],
) -> None:
    """Keep earlier recall/environment snapshots for matching turns on a warm agent."""
    latest = next((i for i in reversed(range(len(raw))) if raw[i]["role"] == "user"), None)
    if latest is None:
        return
    snapshots = dict(cache)
    history = hashlib.sha256(_encode(scope).encode("utf-8", "surrogatepass"))
    for i in range(latest + 1):
        message = raw[i]
        content = message.get("content")
        if isinstance(content, str) and len(content) >= 4096:
            # Keep large historical results out of the JSON encoder used for the key.
            digest = hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()
            fields = {key: value for key, value in message.items() if key != "content"}
            record = (fields, digest)
        else:
            record = message
        # JSON escapes NUL, so a zero byte separates adjacent records unambiguously.
        history.update(b"\0")
        history.update(_encode(record).encode("utf-8", "surrogatepass"))
        if message["role"] != "user":
            continue
        prefix = history.digest()
        if i == latest:
            if sum(map(len, notes)) <= 65536:
                cache.append((prefix, notes))
        elif prefix in snapshots:
            prepared[i] = with_turn_notes(message, *snapshots[prefix])
