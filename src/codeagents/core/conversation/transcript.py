"""Project model stream events onto the messages retained in chat history."""

from __future__ import annotations

import json
from collections.abc import Iterable
from io import StringIO
from typing import Any

from codeagents.core.loop.tool_calls import TEXT_TOOL_CALL_NOTICE
from codeagents.core.schemas import (
    AssistantMessage, FunctionCall, FunctionCallContent, FunctionContent, FunctionMessage,
    TextContent, ThinkingContent,
)


class TurnTranscript:
    """Collect one turn. A snapshot includes partial output and leaves the stream open."""

    def __init__(self, start_index: int) -> None:
        self.start_index = start_index
        self.model: str | None = None
        self._messages: list[AssistantMessage | FunctionMessage] = []
        self._blocks: list[TextContent | ThinkingContent | FunctionCallContent] = []
        self._kind = "delta"
        self._buffer = StringIO()

    def _pending_block(self) -> TextContent | ThinkingContent | None:
        text = self._buffer.getvalue()
        if text:
            if self._kind == "delta":
                return TextContent(text=text)
            if text.strip():
                return ThinkingContent(thinking=text)
        return None

    def _flush(self) -> None:
        if block := self._pending_block():
            self._blocks.append(block)
        self._buffer = StringIO()

    def _assistant(self, blocks: list[TextContent | ThinkingContent | FunctionCallContent]) -> AssistantMessage:
        return AssistantMessage(index=self.start_index + len(self._messages), content=blocks, model=self.model)

    def snapshot(self) -> tuple[list[Any], str | None]:
        messages = self._messages.copy()
        blocks = self._blocks.copy()
        if block := self._pending_block():
            blocks.append(block)
        if blocks:
            messages.append(self._assistant(blocks))
        return messages, self.model

    def append(self, row: dict[str, Any]) -> None:
        kind = row.get("type")
        if kind in ("delta", "thinking"):
            if self._kind != kind:
                self._flush()
                self._kind = kind
            self._buffer.write(row.get("content", ""))
        elif kind == "model_info" or (kind == "done" and not self.model):
            self.model = row.get("model")
        elif kind == "tool_call":
            self._flush()
            try:
                args = json.loads(row.get("arguments", "{}"))
            except (ValueError, TypeError):
                args = {}
            call = FunctionCall(id=row.get("_id", ""), name=row.get("name", ""),
                                arguments=args if isinstance(args, dict) else {})
            self._blocks.append(FunctionCallContent(function_call=call))
        elif kind == "tool_result" and not row.get("parent_tool_call_id"):
            self._flush()
            if self._blocks:
                self._messages.append(self._assistant(self._blocks))
                self._blocks = []
            self._messages.append(FunctionMessage(
                index=self.start_index + len(self._messages), name=row.get("name"),
                function_call_id=row.get("_id", ""), content=[FunctionContent(function=row.get("result", ""))],
            ))
        elif kind == "notice" and self._kind == "delta" and TEXT_TOOL_CALL_NOTICE in str(row.get("message", "")):
            self._buffer = StringIO()
        elif kind == "retract":
            for stream, cls, attr in (("delta", TextContent, "text"), ("thinking", ThinkingContent, "thinking")):
                if tail := row.get(attr):
                    active = self._kind == stream
                    remainder = _drop_tail(self._buffer.getvalue() if active else "", self._blocks, cls, attr, tail)
                    if active:
                        self._buffer = StringIO()
                        self._buffer.write(remainder)


def messages_from_events(events: Iterable[dict[str, Any]], *, start_index: int) -> tuple[list[Any], str | None]:
    transcript = TurnTranscript(start_index)
    for event in events:
        transcript.append(event)
    return transcript.snapshot()


def _drop_tail(
    buffer: str, blocks: list[Any], block_type: type, attr: str, tail: Any
) -> str:
    """Remove ``tail`` from the end of one stream (text or thinking): first
    the unflushed ``buffer``, then that type's blocks of ``blocks`` from the
    last one back. Stops at the first mismatch. Returns the new buffer."""
    left = tail if isinstance(tail, str) else ""
    if not left:
        return buffer
    if buffer.endswith(left):
        return buffer[: len(buffer) - len(left)]
    if not left.endswith(buffer):
        return buffer
    left = left[: len(left) - len(buffer)]
    for i in range(len(blocks) - 1, -1, -1):
        if not left:
            break
        block = blocks[i]
        if not isinstance(block, block_type):
            continue
        value = getattr(block, attr)
        if value.endswith(left):
            rest = value[: len(value) - len(left)]
            # Whitespace-only thinking is never kept (see _pending_block).
            if rest.strip() or (rest and block_type is TextContent):
                blocks[i] = block.model_copy(update={attr: rest})
            else:
                del blocks[i]
            break
        if not left.endswith(value):
            break
        left = left[: len(left) - len(value)]
        del blocks[i]
    return ""
