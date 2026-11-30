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
from codeagents.core.runtime.activation_capture import read_activation_capture
from codeagents.core.runtime.reasoning import request_profile
from codeagents.core.runtime.providers.base import OUTPUT_LIMIT_MESSAGE
from codeagents.observability.inference_progress import DecodeProgress, publish_inference_progress
from codeagents.observability.prompt_metrics import describe_prompt
from codeagents.core.stream_events import (
    AgentStreamEvent,
    StreamActivationSampleEvent,
    StreamContextUsageEvent,
    StreamDeltaEvent,
    StreamDoneEvent,
    StreamErrorEvent,
    StreamNoticeEvent,
    StreamInferenceProgressEvent,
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
    telemetry = publish_inference_progress.get()
    progress = None
    attribution = {}
    first_text_at = None
    tool_timing: dict[str, Any] = {}
    progress_fields = {
        "model": state.model_name,
        "context_window": agent._last_context_window,
        "request_started_epoch_ms": time.time_ns() // 1_000_000,
        "estimated_prompt_tokens": agent._last_estimate,
    }
    if telemetry:
        yield StreamInferenceProgressEvent(phase="waiting", **progress_fields)
    request_messages = agent._request_messages(state.messages)
    limits = agent._turn_limits()
    read_capture = read_activation_capture.get()
    if (read_capture is not None or state.activation_capture.enabled) and (
        agent.config.provider_for(state.model).kind == "llama_activations"
    ):
        limits["activation_capture"] = read_capture() if read_capture is not None else state.activation_capture
    request_started_at = time.monotonic()
    for event in agent.runtime.chat_stream(
        model=request_profile(state.model),
        messages=request_messages,
        tool_schemas=state.tool_schemas,
        **limits,
    ):
        etype = event.get("type")
        if etype == "prompt_prepared" and telemetry:
            scope = (agent.workspace.chat_id, event["scope"])
            parts = event["parts"]
            previous = agent.last_prompt_snapshot
            breakdown, change = describe_prompt(parts, previous[2] if previous and previous[:2] == scope else None)
            agent.last_prompt_snapshot = (*scope, parts)
            attribution = {"prompt_breakdown": breakdown, "prompt_change": change}
            progress_fields.update(attribution)
            yield StreamInferenceProgressEvent(
                phase="waiting", tool_schema_names=event.get("tool_schema_names"), **progress_fields,
            )
        first_tool = telemetry and not tool_timing and (
            etype in {"tool_call_start", "tool_call"}
            or (etype == "tool_call_delta" and isinstance(event.get("delta"), str) and bool(event["delta"]))
        )
        if first_tool:
            tool_timing["first_tool_seconds"] = round(time.monotonic() - request_started_at, 3)
            if etype == "tool_call" or event.get("_whole_tool_call") is True:
                tool_timing["first_tool_event_only"] = True
            progress_fields.update(tool_timing)
        first_token = turn.first_token_at is None and etype in _TOKEN_EVENT_TYPES
        if first_token:
            turn.first_token_at = time.monotonic()
            if telemetry:
                progress = DecodeProgress(turn.first_token_at)
        if telemetry and etype == "delta" and first_text_at is None and event.get("content"):
            first_text_at = time.monotonic()
        if progress is not None:
            sampled = False
            if etype in {"delta", "thinking", "tool_call_delta"}:
                fragment = event.get("content") or event.get("delta")
                if isinstance(fragment, str) and fragment:
                    progress.pending.append(fragment)
                    sampled = progress.sample(time.monotonic(), agent.token_budget._count_tokens)
            if first_token or first_tool or sampled:
                yield StreamInferenceProgressEvent(
                    phase="decoding", estimated_output_tokens=progress.tokens,
                    rates=progress.rates(), **progress_fields,
                )
        if etype == "delta":
            turn.full_content += event.get("content", "")
            yield StreamDeltaEvent(content=event.get("content", ""))
        elif etype == "activation_sample":
            yield StreamActivationSampleEvent.model_validate(event)
        elif etype == "thinking":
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
            yield from _report_usage(
                state, turn, event, first_text_at=first_text_at, attribution={**attribution, **tool_timing},
            )
        elif etype == "error" and event.get("stalled"):
            # Not an error yet: the loop below retries once.
            turn.stall_msg = str(event.get("message", "")) or "Model stalled."
        elif etype == "error":
            msg = str(event.get("message") or "Model runtime error.")
            code = event.get("code")
            if code == "context_overflow":
                turn.context_overflow = True
                window = event.get("context_window")
                if type(window) is int and window > 0:
                    turn.overflow_context_window = window
            elif code == "output_context_exhausted":
                turn.output_context_exhausted = True
            if code in {"output_limit", "output_context_exhausted"} or msg == OUTPUT_LIMIT_MESSAGE:
                turn.output_limit_reached = True
            turn.stream_error_msg = msg
            # The loop can recover from context failures. It reports the error
            # only if it cannot safely continue with a smaller prompt.
            if code not in {"context_overflow", "output_context_exhausted"}:
                yield StreamErrorEvent(message=msg)
        elif etype == "notice":
            msg = str(event.get("message", ""))
            if msg and event.get("progress"):
                # Periodic ("still writing… 6:00"): each one counts, even
                # when an earlier request said the same.
                yield StreamNoticeEvent(level="info", message=msg, category="inference" if telemetry else None)
            elif msg and msg not in state.runtime_notices:
                state.runtime_notices.add(msg)
                level = event.get("level")
                yield StreamNoticeEvent(
                    level=level if level in {"info", "warn", "error"} else "info",
                    message=msg,
                )
    return turn


def _report_usage(
    state: RunState, turn: TurnOutput, event: dict[str, Any], *,
    first_text_at: float | None = None, attribution: dict[str, Any] | None = None
) -> Generator[AgentStreamEvent, None, None]:
    """Relay token usage; calibrate the budget and watch decode speed."""
    agent = state.agent
    model_name = state.model_name
    real_pt = int(event.get("prompt_tokens", 0) or 0)
    cached = event.get("cached_prompt_tokens")
    agent._cached_prompt_tokens = min(cached, real_pt) if type(cached) is int and cached > 0 else 0
    cw = int(event.get("context_window", 0) or 0)
    # Native and compatible providers already resolved the window for this
    # response. A missing key identifies providers without that measurement.
    observed_ctx = (
        event["runtime_context_window"] if "runtime_context_window" in event
        else agent.runtime.loaded_context_length(state.model)
    )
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
    telemetry = publish_inference_progress.get()
    extra = {}
    if telemetry:
        extra = {name: event[name] for name in (
            "prompt_processed_tokens", "cached_prompt_tokens", "prefill_seconds", "model_load_seconds",
        ) if event.get(name) is not None}
        extra.update(attribution or {})
        extra["request_seconds"] = round(time.monotonic() - turn.request_started_at, 3)
        if state.model_prepare_seconds is not None:
            extra["model_prepare_seconds"] = round(state.model_prepare_seconds, 3)
            state.model_prepare_seconds = None
        if state.context_fit_seconds is not None:
            extra["context_fit_seconds"] = round(state.context_fit_seconds, 3)
        if first_text_at is not None:
            extra["first_text_seconds"] = round(first_text_at - turn.request_started_at, 3)
    yield StreamContextUsageEvent(
        **extra,
        activation_samples=event.get("activation_samples"),
        activation_values=event.get("activation_values"),
        router_samples=event.get("router_samples"),
        router_expert_ids=event.get("router_expert_ids"),
        prompt_tokens=real_pt,
        completion_tokens=completion,
        total_tokens=int(event.get("total_tokens", 0) or 0),
        context_window=cw,
        first_token_seconds=(
            round(turn.first_token_at - turn.request_started_at, 3)
            if turn.first_token_at is not None else None
        ),
        tokens_per_second=tps,
        prompt_tokens_per_second=event.get("prompt_tokens_per_second"),
    )
    slow = agent._speed_drop_notice(model_name, tps, completion)
    if slow and not state.speed_warned:
        state.speed_warned = True
        yield StreamNoticeEvent(level="warn", message=slow, category="inference" if telemetry else None)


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
