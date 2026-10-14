"""Stage 2 — call the model.

:func:`stream_turn` sends one request and relays its stream as typed
events, collecting the reply in a :class:`TurnOutput`; :func:`watch_stall`
re-sends a request the provider cancelled for silence once, and ends the
run on a second silence in a row.
"""

from __future__ import annotations

import time
from collections.abc import Generator
from typing import Any

from codeagents.core.loop.state import Flow, RunState, TurnOutput
from codeagents.core.loop.tool_calls import receive_tool_call
from codeagents.core.stream_events import (
    AgentStreamEvent,
    StreamContextUsageEvent,
    StreamDeltaEvent,
    StreamDoneEvent,
    StreamErrorEvent,
    StreamNoticeEvent,
    StreamRetractEvent,
    StreamThinkingEvent,
    StreamToolCallDeltaEvent,
    StreamToolCallStartEvent,
)

# ─── Stall watchdog ──────────────────────────────────────────────────
# A request the provider cancelled for silence is re-sent this many times
# before the run ends with stop_reason "stalled".
MAX_STALL_RETRIES = 1
# Runtime events that mean the model produced a token.
_TOKEN_EVENT_TYPES = frozenset(
    {"delta", "thinking", "tool_call_start", "tool_call_delta", "tool_call"}
)


def _rate_since(tokens: int, since: float | None) -> float | None:
    """Tokens per second from ``since`` (monotonic) until now."""
    if since is None or tokens <= 0:
        return None
    elapsed = time.monotonic() - since
    return round(tokens / elapsed, 2) if elapsed > 0 else None


def _stall_stop_notice(last: str) -> str:
    return (
        f"{last} The model stalled twice in a row, so the run was stopped. The model "
        "server may be overloaded, swapping or hung: check `ollama ps`, memory pressure "
        "and the Mac's thermal state, then send the message again. (The silence limit is "
        "`stall_timeout` in config/models.toml, or CODEAGENTS_STALL_TIMEOUT.)"
    )


def stream_turn(state: RunState) -> Generator[AgentStreamEvent, None, TurnOutput]:
    """Send the next request; forward its events as they arrive."""
    agent = state.agent
    turn = TurnOutput()
    for event in agent.runtime.chat_stream(
        model=state.model,
        messages=agent._request_messages(state.messages),
        tool_schemas=state.tool_schemas,
        **agent._turn_limits(),
    ):
        etype = event.get("type")
        if turn.first_token_at is None and etype in _TOKEN_EVENT_TYPES:
            turn.first_token_at = time.monotonic()
        if etype == "delta":
            turn.full_content += event.get("content", "")
            yield StreamDeltaEvent(content=event.get("content", ""))
        elif etype == "thinking":
            turn.had_thinking = True
            turn.thinking_parts.append(str(event.get("content", "")))
            yield StreamThinkingEvent(content=event.get("content", ""))
        elif etype == "tool_call":
            yield from receive_tool_call(state, turn, event)
        elif etype == "tool_call_start":
            turn.tool_call_starts += 1
            yield StreamToolCallStartEvent(
                index=int(event.get("index", 0)),
                name=str(event.get("name", "")),
            )
        elif etype == "tool_call_delta":
            yield StreamToolCallDeltaEvent(
                index=int(event.get("index", 0)),
                delta=str(event.get("delta", "")),
                name=str(event.get("name", "")),
            )
        elif etype == "context_usage":
            yield from _report_usage(state, turn, event)
        elif etype == "error" and event.get("stalled"):
            # Not an error yet: the loop below retries once.
            turn.stall_msg = str(event.get("message", "")) or "Model stalled."
        elif etype == "error":
            msg = str(event.get("message", ""))
            turn.stream_error_msg = msg
            yield StreamErrorEvent(message=msg)
        elif etype == "notice":
            msg = str(event.get("message", ""))
            if msg and event.get("progress"):
                # Periodic ("still writing… 6:00"): each one counts, even
                # when an earlier request said the same.
                yield StreamNoticeEvent(level="info", message=msg)
            elif msg and msg not in state.runtime_notices:
                state.runtime_notices.add(msg)
                level = event.get("level")
                yield StreamNoticeEvent(
                    level=level if level in {"info", "warn", "error"} else "info",
                    message=msg,
                )
    return turn


def _report_usage(
    state: RunState, turn: TurnOutput, event: dict[str, Any]
) -> Generator[AgentStreamEvent, None, None]:
    """Relay token usage; calibrate the budget and watch decode speed."""
    agent = state.agent
    model_name = state.model_name
    real_pt = int(event.get("prompt_tokens", 0) or 0)
    cw = int(event.get("context_window", 0) or 0)
    observed_ctx = agent.runtime.loaded_context_length(state.model)
    if observed_ctx:
        agent.token_budget.observe_context_window(model_name, observed_ctx)
        cw = observed_ctx
    if real_pt > 0:
        agent._last_prompt_tokens = real_pt
        if cw > 0:
            agent._last_context_window = cw
        # Calibrate the local TokenBudget against the real
        # prompt_eval_count reported by the runtime.
        if agent._last_raw_estimate > 0:
            agent.token_budget.record(
                model=agent._last_model or model_name,
                predicted=agent._last_raw_estimate,
                actual=real_pt,
            )
    completion = int(event.get("completion_tokens", 0) or 0)
    tps = event.get("tokens_per_second") or _rate_since(completion, turn.first_token_at)
    yield StreamContextUsageEvent(
        prompt_tokens=real_pt,
        completion_tokens=completion,
        total_tokens=int(event.get("total_tokens", 0) or 0),
        context_window=cw,
        tokens_per_second=tps,
        prompt_tokens_per_second=event.get("prompt_tokens_per_second"),
    )
    slow = agent._speed_drop_notice(model_name, tps, completion)
    if slow and not state.speed_warned:
        state.speed_warned = True
        yield StreamNoticeEvent(level="warn", message=slow)


def watch_stall(state: RunState, turn: TurnOutput) -> Generator[AgentStreamEvent, None, Flow]:
    """Retry a request the provider cancelled for silence, or stop."""
    # Stall watchdog: the provider closed a request that went silent.
    # Re-send it once; a second silence in a row ends the run.
    if turn.stall_msg and not turn.collected_tool_calls:
        state.stalls_in_row += 1
        if state.stalls_in_row > MAX_STALL_RETRIES:
            yield StreamNoticeEvent(level="error", message=_stall_stop_notice(turn.stall_msg))
            yield StreamDoneEvent(model=state.model_name, stop_reason="stalled")
            return Flow.STOP
        thinking = "".join(turn.thinking_parts)
        if turn.full_content or thinking or turn.tool_call_starts:
            # The retry streams its reply anew: clients and persistence drop
            # this partial one instead of keeping both ("HelHello").
            yield StreamRetractEvent(
                text=turn.full_content, thinking=thinking, tool_calls=turn.tool_call_starts
            )
        yield StreamNoticeEvent(level="warn", message=f"{turn.stall_msg} Retrying once.")
        return Flow.NEXT_TURN
    if turn.stall_msg:
        # It went silent after finishing tool calls: they run (no retry),
        # but say why the reply ended early.
        n = len(turn.collected_tool_calls)
        yield StreamNoticeEvent(
            level="warn",
            message=f"{turn.stall_msg} Running the {n} tool call{'s' * (n != 1)} it completed.",
        )
    state.stalls_in_row = 0
    return Flow.PROCEED
