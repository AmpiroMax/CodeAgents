"""Stage 5 — continue or stop.

After a reply: nudge the model after a runtime error
(auto-continue, capped), finish when it answered without tool calls, or go
on to run its calls (:func:`decide_after_turn`). After the last allowed
turn: ask for a plain-text summary (:func:`finish_at_turn_limit`).

Stop reasons decided here: ``completed``, ``error``, ``empty_response`` and
``max_turns``; ``stalled`` comes from the watchdog (:mod:`.model_call`)
and ``stuck`` from the loop guard (:mod:`.tool_exec`).
"""

from __future__ import annotations

from collections.abc import Generator
from concurrent.futures import CancelledError
from time import monotonic

from codeagents.core.conversation.compaction import PromptTooLarge
from codeagents.core.loop.model_call import stream_turn
from codeagents.core.loop.prepare import fit_turn_context
from codeagents.core.loop.state import Flow, RunState, TurnOutput
from codeagents.core.stream_events import (
    AgentStreamEvent,
    StreamDoneEvent,
    StreamErrorEvent,
    StreamNoticeEvent,
    StreamRetractEvent,
)
from codeagents.observability.inference_progress import publish_inference_progress

MAX_TURNS = 1000
# Consecutive runtime errors tolerated before giving up; reset
# whenever the model makes progress.
MAX_AUTO_CONTINUES = 3


def stream_with_context_recovery(state: RunState) -> Generator[AgentStreamEvent, None, TurnOutput]:
    """For a context failure, send one materially smaller request without a nudge."""
    agent = state.agent
    if state.tool_schemas and state.discovery is not None:
        agent._last_discovery_focus = agent._context_scope(state.model), state.discovery.focused_extras
    previous_size = agent._last_raw_estimate
    turn = yield from stream_turn(state)
    if not (
        (turn.context_overflow or turn.output_context_exhausted)
        and not state.context_recovery_used
        and not turn.full_content.strip()
        and not turn.collected_tool_calls
    ):
        return turn

    state.context_recovery_used = True
    if turn.overflow_context_window:
        agent.token_budget.observe_context_window(state.model_name, turn.overflow_context_window)
    schemas = state.tool_schemas
    if schemas and state.discovery is not None and state.discovery.searchable:
        schemas = state.discovery.focus()
    started = monotonic()
    try:
        messages, notices = agent._fit_context(
            state.messages, tool_schemas=schemas, model=state.model, model_name=state.model_name,
            recovering=True,
        )
    except PromptTooLarge:
        return turn
    if agent._last_raw_estimate >= previous_size:
        return turn
    state.context_fit_seconds = monotonic() - started
    state.messages = messages
    state.tool_schemas = schemas
    if schemas and state.discovery is not None:
        agent._last_discovery_focus = agent._context_scope(state.model), state.discovery.focused_extras
    if turn.full_content or turn.thinking_parts or turn.tool_call_starts:
        yield StreamRetractEvent(
            reason="context_recovery", text=turn.full_content,
            thinking="".join(turn.thinking_parts), tool_calls=turn.tool_call_starts,
        )
    category = "inference" if publish_inference_progress.get() else None
    for notice in notices:
        yield StreamNoticeEvent(level="info", message=notice, category=category)
    yield StreamNoticeEvent(
        level="info", message="Retrying with a smaller prompt after the context limit.", category=category,
    )
    return (yield from stream_turn(state))


def stop_at_context_limit(state: RunState, turn: TurnOutput) -> Generator[AgentStreamEvent, None, bool]:
    if not (turn.context_overflow or turn.output_context_exhausted):
        return False
    if not turn.context_overflow and turn.collected_tool_calls:
        # Completed calls can make progress. The output cap still prevents
        # a repair request for any truncated arguments from this reply.
        return False
    if turn.stream_error_msg:
        yield StreamErrorEvent(message=turn.stream_error_msg)
    reason = "error" if turn.context_overflow else "output_limit"
    yield StreamDoneEvent(model=state.model_name, stop_reason=reason)
    return True


def decide_after_turn(state: RunState, turn: TurnOutput) -> Generator[AgentStreamEvent, None, Flow]:
    """PROCEED to the tool calls, nudge (NEXT_TURN) or finish (STOP)."""
    if turn.output_limit_reached and not turn.collected_tool_calls:
        # Repeating the request can spend the entire budget on reasoning again.
        yield StreamDoneEvent(model=state.model_name, stop_reason="output_limit")
        return Flow.STOP
    flow = yield from _nudge_after_runtime_error(state, turn)
    if flow is not Flow.PROCEED:
        return flow
    if not turn.collected_tool_calls:
        reason = "completed" if turn.full_content.strip() else "empty_response"
        if reason == "completed" and state.plan_run is not None:
            unfinished = state.plan_run.unfinished()
            if unfinished:
                if state.plan_run.reminded:
                    yield StreamNoticeEvent(level="warn", message="Plan execution remains unfinished.")
                    yield StreamDoneEvent(model=state.model_name, stop_reason="error")
                    return Flow.STOP
                state.plan_run.reminded = True
                yield StreamRetractEvent(
                    reason="plan_incomplete", text=turn.full_content,
                    thinking="".join(turn.thinking_parts), tool_calls=turn.tool_call_starts,
                )
                yield StreamNoticeEvent(level="info", message="Checking the unfinished plan.")
                state.messages.extend([
                    {"role": "assistant", "content": turn.full_content},
                    {"role": "user", "content": unfinished + "\nIf blocked, explain what is needed."},
                ])
                return Flow.NEXT_TURN
        if reason == "empty_response":
            yield StreamNoticeEvent(level="warn", message="The model finished without an answer or a tool call.")
        yield StreamDoneEvent(model=state.model_name, stop_reason=reason)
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
    yield from fit_turn_context(state, with_tools=False)
    schemas = state.tool_schemas
    state.tool_schemas = None
    try:
        turn = yield from stream_with_context_recovery(state)
        if (yield from stop_at_context_limit(state, turn)):
            return
        if turn.stall_msg:
            yield StreamErrorEvent(message=turn.stall_msg)
    except CancelledError:
        raise
    except Exception as exc:
        yield StreamErrorEvent(message=f"Summary turn failed: {exc}")
    finally:
        state.tool_schemas = schemas
    yield StreamDoneEvent(model=state.model_name, stop_reason="max_turns")
