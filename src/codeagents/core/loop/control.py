"""Stage 5 — continue or stop.

After a reply: nudge the model after a runtime error or an empty turn
(auto-continue, capped), finish when it answered without tool calls, or go
on to run its calls (:func:`decide_after_turn`). After the last allowed
turn: ask for a plain-text summary (:func:`finish_at_turn_limit`).

Stop reasons decided here: ``completed``, ``error``, ``empty_turns`` and
``max_turns``; ``stalled`` comes from the watchdog (:mod:`.model_call`)
and ``stuck`` from the loop guard (:mod:`.tool_exec`).
"""

from __future__ import annotations

from collections.abc import Generator

from codeagents.core.loop.prepare import fit_turn_context
from codeagents.core.loop.state import Flow, RunState, TurnOutput
from codeagents.core.stream_events import (
    AgentStreamEvent,
    StreamContextUsageEvent,
    StreamDeltaEvent,
    StreamDoneEvent,
    StreamErrorEvent,
    StreamNoticeEvent,
    StreamThinkingEvent,
)

MAX_TURNS = 1000
# Consecutive empty/errored turns tolerated before giving up; reset
# whenever the model makes progress.
MAX_AUTO_CONTINUES = 3


def decide_after_turn(state: RunState, turn: TurnOutput) -> Generator[AgentStreamEvent, None, Flow]:
    """PROCEED to the tool calls, nudge (NEXT_TURN) or finish (STOP)."""
    flow = yield from _nudge_after_runtime_error(state, turn)
    if flow is not Flow.PROCEED:
        return flow
    flow = yield from _nudge_after_empty_turn(state, turn)
    if flow is not Flow.PROCEED:
        return flow
    if not turn.collected_tool_calls:
        yield StreamDoneEvent(model=state.model_name, stop_reason="completed")
        return Flow.STOP
    state.auto_continues_used = 0
    return Flow.PROCEED


def _nudge_after_runtime_error(
    state: RunState, turn: TurnOutput
) -> Generator[AgentStreamEvent, None, Flow]:
    # Recover from runtime-level errors (most importantly HTTP 500
    # "model produced invalid JSON in a tool call") by feeding the
    # error message back to the model as a corrective nudge so the
    # chat doesn't simply stall with a red banner.
    stream_error_msg = turn.stream_error_msg
    if stream_error_msg and not turn.collected_tool_calls and not turn.full_content.strip():
        if state.auto_continues_used >= MAX_AUTO_CONTINUES:
            yield StreamDoneEvent(model=state.model_name, stop_reason="error")
            return Flow.STOP
        state.auto_continues_used += 1
        is_tool_json_error = "invalid JSON in a tool call" in stream_error_msg
        if is_tool_json_error:
            nudge = (
                "Your previous tool call failed because its JSON "
                "arguments were malformed. Runtime said: "
                f"{stream_error_msg}\n\n"
                "RETRY the same tool call, but make sure every "
                "string argument is valid JSON:\n"
                "  - backslashes must be doubled (\\\\)\n"
                "  - double quotes must be escaped (\\\")\n"
                "  - newlines must be \\n, tabs \\t.\n"
                "Do NOT change the tool name or the intent — just "
                "fix the escaping and call it again."
            )
        else:
            nudge = (
                "Your previous turn errored out at the runtime level: "
                f"{stream_error_msg}\n\nRetry the action."
            )
        yield StreamNoticeEvent(
            level="info",
            message=(
                f"Auto-continue ({state.auto_continues_used}/{MAX_AUTO_CONTINUES}): "
                f"{'tool-call JSON error' if is_tool_json_error else 'runtime error'}"
            ),
        )
        state.messages.append({"role": "assistant", "content": ""})
        state.messages.append({"role": "user", "content": nudge})
        return Flow.NEXT_TURN
    return Flow.PROCEED


def _nudge_after_empty_turn(
    state: RunState, turn: TurnOutput
) -> Generator[AgentStreamEvent, None, Flow]:
    # Auto-continue when the model produced an empty turn (no text and
    # no tool calls). This happens with reasoning models that "think"
    # but forget to emit a final answer or tool call. Inject a nudge
    # and retry, capped to avoid infinite loops.
    if not turn.collected_tool_calls and not turn.full_content.strip():
        if state.auto_continues_used >= MAX_AUTO_CONTINUES:
            reason = (
                "Stopped: model produced empty responses for "
                f"{MAX_AUTO_CONTINUES + 1} turns in a row "
                f"(thinking only={turn.had_thinking})."
            )
            yield StreamNoticeEvent(level="warn", message=reason)
            yield StreamDoneEvent(model=state.model_name, stop_reason="empty_turns")
            return Flow.STOP
        state.auto_continues_used += 1
        nudge = (
            "Your previous turn was empty (no text, no tool calls). "
            "Continue the user's task. If you finished, say so explicitly. "
            "If you need to call a tool, do it now."
        )
        yield StreamNoticeEvent(
            level="info",
            message=(
                f"Auto-continue ({state.auto_continues_used}/{MAX_AUTO_CONTINUES}): empty turn"
            ),
        )
        state.messages.append({"role": "assistant", "content": ""})
        state.messages.append({"role": "user", "content": nudge})
        return Flow.NEXT_TURN
    return Flow.PROCEED


def finish_at_turn_limit(state: RunState) -> Generator[AgentStreamEvent, None, None]:
    """The tool-calling budget is spent: one last request, without tools."""
    # Reached max_turns without a clean text answer. Tell the user why so
    # they don't see a silent stop, and ask the model for a final summary.
    yield StreamNoticeEvent(
        level="warn",
        message=(
            f"Reached the {MAX_TURNS}-turn tool-calling limit. "
            "Asking the model to summarize progress and what is left."
        ),
    )
    state.messages.append(
        {
            "role": "user",
            "content": (
                "You've reached the maximum number of tool-call iterations for this "
                "request. Stop calling tools now. In plain text, summarize: (1) what "
                "you did, (2) what is still left, (3) any blockers."
            ),
        }
    )
    # After the longest history of the run: fit it like any other request
    # (elision, summary, goal note, output reserve), only without tools.
    agent = state.agent
    yield from fit_turn_context(state, with_tools=False)
    try:
        for event in agent.runtime.chat_stream(
            model=state.model,
            messages=agent._request_messages(state.messages),
            tool_schemas=None,
            **agent._turn_limits(),
        ):
            etype = event.get("type")
            if etype == "delta":
                yield StreamDeltaEvent(content=event.get("content", ""))
            elif etype == "thinking":
                yield StreamThinkingEvent(content=event.get("content", ""))
            elif etype == "context_usage":
                yield StreamContextUsageEvent(
                    prompt_tokens=int(event.get("prompt_tokens", 0) or 0),
                    completion_tokens=int(event.get("completion_tokens", 0) or 0),
                    total_tokens=int(event.get("total_tokens", 0) or 0),
                    context_window=int(event.get("context_window", 0) or 0),
                )
            elif etype == "error":
                yield StreamErrorEvent(message=str(event.get("message", "")))
    except Exception as exc:
        yield StreamErrorEvent(message=f"Summary turn failed: {exc}")
    yield StreamDoneEvent(model=state.model_name, stop_reason="max_turns")
