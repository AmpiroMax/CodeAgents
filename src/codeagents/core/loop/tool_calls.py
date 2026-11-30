"""Stage 3 — parse the tool calls.

A call is repaired the moment it arrives (:func:`receive_tool_call`), so
the announced, persisted and executed arguments are the same. After the
stream, :func:`settle_tool_calls` recovers calls the model wrote as text
and re-asks for arguments nothing could parse; :func:`assistant_message`
is the history entry the calls are replayed from. Validation against the
tool's schema happens when a call runs (:mod:`.tool_exec`).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Generator
from typing import Any

from codeagents.core.loop.state import RunState, TurnOutput
from codeagents.core.stream_events import (
    AgentStreamEvent,
    StreamNoticeEvent,
    StreamToolCallEvent,
)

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


def receive_tool_call(
    state: RunState, turn: TurnOutput, event: dict[str, Any]
) -> Generator[AgentStreamEvent, None, None]:
    """A structured call from the stream: id, repair, announce."""
    # Assign the id before announcing the call so clients,
    # the persisted chat and the tool result all agree.
    event["_id"] = f"call_{uuid.uuid4().hex[:16]}"
    turn.collected_tool_calls.append(event)
    # Repair first, so the announced, persisted and executed
    # arguments are the same; unparsable ones are announced
    # after the re-ask below.
    # Looking up an unpublished MCP name to repair its arguments can start
    # the server. Unauthorized calls go straight to the normal rejection.
    if event.get("name") in state.allowed_tool_names:
        repaired = state.agent._repair_call_arguments(event)
        if repaired:
            yield StreamNoticeEvent(level="info", message=repaired)
    if not event.get("_unparsable"):
        yield StreamToolCallEvent(
            name=str(event.get("name", "")),
            arguments=str(event.get("arguments", "")),
            tool_call_id=str(event.get("_id", "")),
        )


def settle_tool_calls(
    state: RunState, turn: TurnOutput
) -> Generator[AgentStreamEvent, None, None]:
    """After the stream: recover text calls, re-ask unparsable arguments."""
    yield from _recover_text_calls(state, turn)
    yield from _reask_unparsable(state, turn)


def _recover_text_calls(
    state: RunState, turn: TurnOutput
) -> Generator[AgentStreamEvent, None, None]:
    if not turn.collected_tool_calls and turn.full_content and '"name"' in turn.full_content:
        recovered = parse_text_tool_calls(turn.full_content, state.allowed_tool_names)
        if recovered:
            yield StreamNoticeEvent(
                level="info",
                message=(
                    f"model wrote {len(recovered)} {TEXT_TOOL_CALL_NOTICE} — "
                    "executing them as structured calls."
                ),
            )
            for call in recovered:
                call["_id"] = f"call_{uuid.uuid4().hex[:16]}"
                turn.collected_tool_calls.append(call)
                state.agent._repair_call_arguments(call)
                yield StreamToolCallEvent(
                    name=call["name"],
                    arguments=call["arguments"],
                    tool_call_id=call["_id"],
                )
            # The JSON was the call, not prose for the transcript.
            turn.full_content = ""


def _reask_unparsable(
    state: RunState, turn: TurnOutput
) -> Generator[AgentStreamEvent, None, None]:
    # Arguments json_repair could not save: one schema-constrained
    # re-ask per call (skipped when the reply was cut off — that
    # would just regenerate a too-long body).
    for call in turn.collected_tool_calls:
        if call.get("_unparsable"):
            if not turn.output_limit_reached:
                yield from state.agent._reask_call_arguments(call, model=state.model, mode=state.mode)
            yield StreamToolCallEvent(
                name=str(call.get("name", "")),
                arguments=str(call.get("arguments", "")),
                tool_call_id=str(call["_id"]),
            )


def assistant_message(turn: TurnOutput) -> dict[str, Any]:
    """The assistant entry of a tool turn, as a replay renders it."""
    tc_openai = []
    for tc in turn.collected_tool_calls:
        tc_openai.append(
            {
                "id": tc["_id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": replay_arguments(tc["arguments"]),
                },
            }
        )

    assistant_msg: dict[str, Any] = {"role": "assistant"}
    if turn.full_content:
        assistant_msg["content"] = turn.full_content
    if tc_openai:
        assistant_msg["tool_calls"] = tc_openai
    if turn.thinking_parts:
        # Providers drop this unless they need it back
        # (``quirks.send_back_reasoning``, e.g. DeepSeek + tools).
        assistant_msg["reasoning_content"] = "".join(turn.thinking_parts)
    return assistant_msg
