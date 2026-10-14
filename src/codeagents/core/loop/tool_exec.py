"""Stage 4 — run the tools.

Every call of a turn runs in order and answers with its own tool result,
success or error, so the model sees which ones worked. Per call
(:func:`_run_call`): authorise the name for the mode, validate the
arguments against the schema, ask the user when policy says so
(approvals, destructive commands, network hosts — decided by
``AgentCore._confirmation_requirements``), execute, cap the result (the
full text is spilled to a file) and pass it through the loop guard, which
can end the run.
"""

from __future__ import annotations

import json
import queue
import uuid
from collections.abc import Generator
from typing import Any

from codeagents.capabilities.subagents import run_task
from codeagents.core.loop.state import Flow, RunState, TurnOutput
from codeagents.core.loop.tool_calls import assistant_message
from codeagents.core.routing import (
    RESEARCH_STAGE_BY_TOOL,
    ConfirmationDecision,
    _PENDING_DECISIONS,
    close_decision,
    summarize_result,
)
from codeagents.core.stream_events import (
    AgentStreamEvent,
    StreamNoticeEvent,
    StreamResearchProgressEvent,
    StreamToolPendingEvent,
    StreamToolResultEvent,
)
from codeagents.tools import ToolSpec

# Seconds an approval prompt waits for the user before it is rejected.
APPROVAL_TIMEOUT = 300


def run_tool_calls(state: RunState, turn: TurnOutput) -> Generator[AgentStreamEvent, None, Flow]:
    """Execute every call of the turn; STOP when the loop guard ends the run."""
    # Intermediate turn with tool calls — execute every one of them.
    # Each call produces its own tool_result (success or error JSON),
    # so the model can see exactly which ones worked and which failed
    # before deciding the next turn.
    state.messages.append(assistant_message(turn))

    for tc in turn.collected_tool_calls:
        if (yield from _run_call(state, tc)):
            return Flow.STOP
    return Flow.PROCEED


def _run_call(state: RunState, tc: dict[str, Any]) -> Generator[AgentStreamEvent, None, bool]:
    """One call, start to finish; True when the run must stop."""
    agent = state.agent
    name = tc["name"]
    try:
        args = json.loads(tc["arguments"])
    except (ValueError, TypeError):
        args = None  # rejected below with an example call

    # Authorise at execution time, not only when listing tools:
    # hidden or other-mode tools must not run just because the
    # model guessed their name.
    if name not in state.allowed_tool_names:
        result_text = json.dumps(
            {
                "error": "unknown_tool",
                "message_to_model": (
                    f"Tool '{name}' does not exist or is not available in "
                    f"{state.mode} mode. Use only these tools: "
                    f"{', '.join(sorted(state.allowed_tool_names))}."
                ),
            },
            ensure_ascii=False,
        )
        return (
            yield from _guarded_result(state, tc, name=name, args=args, result_text=result_text)
        )

    needs_confirm = False
    confirm_warning = ""
    try:
        spec = agent.tools.get(name)
        invalid_args = agent._invalid_tool_arguments(name, args, spec, strict=True)
        if invalid_args is not None:
            result_text = json.dumps(invalid_args, ensure_ascii=False)
            return (
                yield from _guarded_result(state, tc, name=name, args=args, result_text=result_text)
            )
        needs_confirm, confirm_warning = agent._confirmation_requirements(name, args, spec)
    except Exception:
        pass

    if needs_confirm:
        approved = yield from _ask_approval(state, tc, name, args, spec, confirm_warning)
        if not approved:
            return False

    executed = yield from _execute(state, tc, name, args, needs_confirm=needs_confirm)
    if executed is None:
        return False
    result_value, result_text = executed
    # The client sees exactly what the model sees, so a replayed
    # history is byte-identical to the in-flight one.
    result_text = agent._cap_result(result_text, str(tc["_id"]), state.model_name)

    if (yield from _guarded_result(state, tc, name=name, args=args, result_text=result_text)):
        return True
    yield from _research_progress(state, name, result_value)
    return False


def _guarded_result(
    state: RunState, tc: dict[str, Any], *, name: str, args: Any, result_text: str
) -> Generator[AgentStreamEvent, None, bool]:
    """Send a result through the loop guard; True when it ended the run."""
    stuck = yield from state.agent._emit_tool_result(
        state.guard, state.messages, name=name, args=args, result_text=result_text, tc=tc
    )
    if stuck:
        yield from state.agent._stop_stuck(stuck, state.model_name)
        return True
    return False


def _ask_approval(
    state: RunState,
    tc: dict[str, Any],
    name: str,
    args: Any,
    spec: ToolSpec,
    confirm_warning: str,
) -> Generator[AgentStreamEvent, None, bool]:
    """Wait for the user's decision; a rejection answers the call."""
    agent = state.agent
    decision_id = uuid.uuid4().hex
    decision_q: queue.Queue = queue.Queue(maxsize=1)
    _PENDING_DECISIONS[decision_id] = decision_q
    # The prompt is open from here until the decision arrives. A run closed
    # or cancelled meanwhile — even while suspended at the yield, before it
    # waits — ends it as "cancelled", so the entry never leaks.
    outcome = "cancelled"
    try:
        yield StreamToolPendingEvent(
            decision_id=decision_id,
            name=name,
            arguments=str(tc["arguments"]),
            remember_supported=agent._remember_supported(name, args),
            remember_pattern=agent._suggested_remember_pattern(name, args),
            warning=confirm_warning,
            tool_call_id=tc["_id"],
        )
        try:
            decision = decision_q.get(timeout=APPROVAL_TIMEOUT)
            outcome = "cancelled" if decision.cancelled else "answered"
        except queue.Empty:
            decision = ConfirmationDecision(approved=False)
            outcome = "expired"
    finally:
        close_decision(decision_id, outcome)
    if not decision.approved:
        result_text = json.dumps(
            {"status": "rejected_by_user", "tool": name}
        )
        yield StreamToolResultEvent(
            name=name,
            result=result_text,
            tool_call_id=tc["_id"],
        )
        state.messages.append(
            {
                "role": "tool",
                "tool_call_id": tc["_id"],
                "content": result_text,
            }
        )
        return False
    if decision.remember and agent._remember_supported(name, args):
        try:
            approval_label = agent._persist_remembered_approval(
                name, args, spec, pattern=decision.remember_pattern
            )
            yield StreamNoticeEvent(
                level="info",
                message=(
                    f"Approved {approval_label} for future use in workspace "
                    f"{agent.workspace.root}."
                ),
            )
        except Exception as exc:
            yield StreamNoticeEvent(
                level="warn",
                message=f"Failed to persist approval for {name}: {exc}",
            )
    return True


def _execute(
    state: RunState, tc: dict[str, Any], name: str, args: Any, *, needs_confirm: bool
) -> Generator[AgentStreamEvent, None, tuple[Any, str] | None]:
    """Run the tool: ``(result_value, result_text)``, or None when the
    call was already answered."""
    agent = state.agent
    result_value: Any = None
    try:
        if name == "task":
            # The sub-agent loop runs here, not in a tool handler, so
            # its progress streams as notices; only its final answer
            # becomes the tool result.
            result_value = yield from run_task(agent, args, model=state.model)
        elif needs_confirm:
            # User-approved: execute directly to bypass policy gate.
            spec = agent.tools.get(name)
            invalid_args = agent._invalid_tool_arguments(name, args, spec)
            if invalid_args is not None:
                result_value = invalid_args
                result_text = json.dumps(result_value, ensure_ascii=False)
                yield StreamToolResultEvent(
                    name=name,
                    result=result_text,
                    tool_call_id=tc["_id"],
                )
                state.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["_id"],
                        "content": result_text,
                    }
                )
                return None
            handler = agent.tools.handler(name)
            result_value = handler(args)
            agent.audit.record(
                tool_name=name,
                permission=spec.permission.value,
                arguments=args,
                result_summary=summarize_result(result_value),
                confirmation_required=True,
            )
        else:
            call_result = agent.call_tool(name, args)
            result_value = call_result.result
        result_text = json.dumps(result_value, ensure_ascii=False, default=str)
    except Exception as exc:
        result_text = json.dumps({"error": str(exc)}, ensure_ascii=False)
    return result_value, result_text


def _research_progress(
    state: RunState, name: str, result_value: Any
) -> Generator[AgentStreamEvent, None, None]:
    # Phase 2.B.3: surface research progress to the GUI without
    # making it parse tool result JSON.
    stage = RESEARCH_STAGE_BY_TOOL.get(name)
    if stage and isinstance(result_value, dict):
        if "error" not in result_value:
            try:
                yield StreamResearchProgressEvent(
                    chat_id=state.agent.workspace.chat_id or "",
                    report_id=str(result_value.get("report_id", "")),
                    stage=stage,
                    section_idx=(
                        int(result_value["section_idx"])
                        if isinstance(result_value.get("section_idx"), int)
                        else None
                    ),
                    detail={
                        k: v
                        for k, v in result_value.items()
                        if k in {"status", "title", "count", "sections", "sources"}
                    },
                )
            except Exception:
                pass
