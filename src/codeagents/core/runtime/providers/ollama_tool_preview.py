"""Read-only preview of tokens buffered by Ollama's structured tool parser."""

from __future__ import annotations

import codecs
import re
from collections.abc import Iterator
from typing import Any


# Only recognize a tool header while the native parser withholds the body.
# Keep the following bytes in the model's format for display. Execution
# always uses Ollama's final structured call.
_NAME = r"([\w.:-]+)"
_HEADERS = tuple(re.compile(pattern) for pattern in (
    r"<tool_call>\s*<function=" + _NAME + r">",
    r'(?:<tool_call>|<\|content_invoke_tool_json\|>)\s*\{\s*"name"\s*:\s*"' + _NAME
    + r'"\s*,\s*"(?:arguments|args)"\s*:\s*',
    r"<\|tool_call>\s*call:" + _NAME + r"(?=\{)",
    r"\bto=(?:functions\.)?" + _NAME + r"(?:<\|channel\|>commentary)?(?:\s+(?:code|json))?<\|message\|>",
    r'<atem:function_calls>\s*<atem:invoke name="' + _NAME + r'">',
))


class OllamaToolPreview:
    def __init__(self) -> None:
        self.name = ""
        self.header = ""
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, tokens: list[dict[str, Any]], index: int) -> Iterator[dict[str, Any]]:
        pieces = []
        for token in tokens:
            raw = token.get("bytes")
            if isinstance(raw, list) and raw:
                pieces.append(bytes(raw))
            else:
                pieces.append(str(token.get("token") or "").encode("utf-8"))
        text = self.decoder.decode(b"".join(pieces))
        if not text:
            return
        if not self.name:
            candidate = self.header + text
            match = next((hit for pattern in _HEADERS if (hit := pattern.search(candidate))), None)
            if match is None:
                self.header = candidate[-512:]
                return
            self.name = match.group(1)
            self.header = ""
            text = candidate[match.end():]
            yield {"type": "tool_call_start", "index": index, "name": self.name}
        if text:
            yield {"type": "tool_call_delta", "index": index, "name": self.name, "delta": text}
