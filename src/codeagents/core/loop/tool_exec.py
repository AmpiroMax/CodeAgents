"""Stage 4 — run the tools.

Independent page fetches can overlap. Calls publish results in request order,
success or error, so the model sees which ones worked. Per call
(:func:`_run_call`): authorise the name for the mode, validate the
arguments against the schema, ask the user when policy says so
(approvals, destructive commands, network hosts — decided by
``AgentCore._confirmation_requirements``), execute, cap the result (the
full text is spilled to a file) and pass it through the loop guard, which
can end the run.
"""

from __future__ import annotations

import ipaddress
import json
import queue
import time
import uuid
from functools import partial
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from itertools import groupby, islice
from typing import Any
from urllib.parse import urlsplit

from codeagents.core.conversation.tool_results import cap_tool_text
from codeagents.tools.filesystem import FileTool, approval_target
from codeagents.capabilities.subagents import CHILD_TOOL_RESULT_MAX_CHARS, run_task
from codeagents.core.loop.discovery import DISCOVER
from codeagents.core.loop.state import Flow, RunState, TurnOutput
from codeagents.core.loop.tool_calls import assistant_message
from codeagents.core.model_confirmation import ASK_USER_REASON
from codeagents.core.conversation.tool_images import TOOL_IMAGE
from codeagents.core.routing import (
    RESEARCH_STAGE_BY_TOOL,
    ConfirmationDecision,
    _PENDING_DECISIONS,
    close_decision,
    submit_confirmation,
    summarize_result,
)
from codeagents.core.stream_events import (
    AgentStreamEvent,
    StreamNoticeEvent,
    StreamResearchProgressEvent,
    StreamToolPendingEvent,
    StreamToolAuthorizedEvent,
    StreamToolResultEvent,
)
from codeagents.tools import ToolSpec
from codeagents.tools.plans import plan_tool_scope
from codeagents.tools.vision import SCREENSHOT, VIEW_IMAGE, ImageResult, screenshot_region, view_image

# Seconds an approval prompt waits for the user before it is rejected.
APPROVAL_TIMEOUT = 300
MAX_LIVE_IMAGES = 4


def run_tool_calls(state: RunState, turn: TurnOutput) -> Generator[AgentStreamEvent, None, Flow]:
    """Execute every call of the turn; STOP when the loop guard ends the run."""
    # Intermediate turn with tool calls — execute every one of them.
    # Each call produces its own tool_result (success or error JSON),
    # so the model can see exactly which ones worked and which failed
    # before deciding the next turn.
    state.messages.append(assistant_message(turn))

    for fetching, calls in groupby(turn.collected_tool_calls, key=lambda tc: tc["name"] == "web_fetch"):
        while group := tuple(islice(calls, 4)):
            if fetching and len(group) > 1 and "web_fetch" in state.allowed_tool_names:
                inputs = [_parallel_fetch_args(state, tc) for tc in group]
                if all(args is not None for args in inputs):
                    with ThreadPoolExecutor(max_workers=len(group)) as pool:
                        futures = [
                            pool.submit(copy_context().run, _call_without_approval, state, "web_fetch", args)
                            for args in inputs
                        ]
                        for tc, args, future in zip(group, inputs, futures, strict=True):
                            if (yield from _finish_call(state, tc, args, *future.result())):
                                return Flow.STOP
                    continue
            for tc in group:
                if (yield from _run_call(state, tc, turn)):
                    return Flow.STOP
    return Flow.PROCEED


def _parallel_fetch_args(state: RunState, tc: dict[str, Any]) -> dict[str, Any] | None:
    """Only independent, valid fetches that need no interactive approval overlap."""
    agent = state.agent
    spec = agent.tools.get("web_fetch")
    try:
        args = json.loads(tc["arguments"])
    except (TypeError, ValueError):
        return None
    if isinstance(args, dict) and ASK_USER_REASON in args:
        return None  # The serial path validates the reason and waits for consent.
    if agent._invalid_tool_arguments("web_fetch", args, spec, strict=True) is not None:
        return None
    confirm, _ = agent._confirmation_requirements("web_fetch", args, spec)
    return None if confirm else args


def _call_without_approval(state: RunState, name: str, args: Any) -> tuple[Any, str]:
    try:
        with plan_tool_scope("checklist" if state.mode == "agent" else "plan"):
            if name == "create_plan" and state.plan_run is not None:
                value = state.plan_run.create(state.agent, args)
            else:
                value = state.agent.call_tool(name, args).result
        return value, json.dumps(value, ensure_ascii=False, default=str)
    except Exception as exc:
        return None, json.dumps({"error": str(exc)}, ensure_ascii=False)


def _run_call(
    state: RunState, tc: dict[str, Any], turn: TurnOutput
) -> Generator[AgentStreamEvent, None, bool]:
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
        if name == VIEW_IMAGE and not state.vision_supported:
            result_text = json.dumps({
                "error": "vision_unavailable",
                "message_to_model": "view_image requires a vision-capable model. Ask the user to select one.",
            })
            return (yield from _guarded_result(state, tc, name=name, args=args, result_text=result_text))
        if state.discovery is not None and state.discovery.searchable:
            hint = "Use discover_tools to find available tools."
        else:
            hint = f"Use only these tools: {', '.join(sorted(state.allowed_tool_names))}."
        result_text = json.dumps(
            {
                "error": "unknown_tool",
                "message_to_model": (
                    f"Tool '{name}' does not exist or is not available in "
                    f"{state.mode} mode. {hint}"
                ),
            },
            ensure_ascii=False,
        )
        return (
            yield from _guarded_result(state, tc, name=name, args=args, result_text=result_text)
        )

    if state.discovery is not None and name == DISCOVER.name:
        if agent.workspace.permission_level == "minimal":
            approved = yield from _ask_approval(state, tc, name, args, None, "")
            if not approved:
                yield from _reject_call(state, tc, name)
                return False
        try:
            result = state.discovery.discover(args)
        except Exception as exc:
            result = {"error": str(exc)}
        state.allowed_tool_names = state.discovery.allowed_names()
        state.tool_schemas = state.discovery.schemas()
        return (yield from _finish_call(state, tc, args, result, json.dumps(result, ensure_ascii=False)))

    reason = None
    try:
        spec = agent.tools.get(name)
        if (
            state.mode in {"agent", "plan"}
            and spec.kind == "native"
            and isinstance(args, dict)
            and ASK_USER_REASON in args
        ):
            supplied_reason = args.pop(ASK_USER_REASON)
            if not agent.workspace.full_access:
                if not isinstance(supplied_reason, str) or not supplied_reason.strip():
                    error = {
                        "error": "invalid_tool_arguments",
                        "reason": f"{ASK_USER_REASON} must be a non-empty string.",
                    }
                    return (yield from _guarded_result(
                        state, tc, name=name, args=args, result_text=json.dumps(error)
                    ))
                reason = supplied_reason
        invalid_args = agent._invalid_tool_arguments(name, args, spec, strict=True)
        if invalid_args is not None:
            result_text = json.dumps(invalid_args, ensure_ascii=False)
            return (
                yield from _guarded_result(state, tc, name=name, args=args, result_text=result_text)
            )
        if name == SCREENSHOT:
            screenshot_region(args.get("region"))
        needs_confirm, confirm_warning = agent._confirmation_requirements(name, args, spec)
        sends_image = name == VIEW_IMAGE or (name == SCREENSHOT and state.vision_supported)
        if sends_image and not agent.workspace.full_access:
            confirm_warning = " ".join(filter(None, (confirm_warning, _image_transfer_warning(state))))
            needs_confirm = needs_confirm or bool(confirm_warning)
        if reason or needs_confirm:
            blocked = agent._network_block(name, args, spec)
            if blocked is not None:
                return (yield from _guarded_result(
                    state, tc, name=name, args=args, result_text=json.dumps(blocked)
                ))
    except Exception as exc:
        return (yield from _guarded_result(
            state, tc, name=name, args=args, result_text=json.dumps({"error": str(exc)})
        ))

    if state.plan_run is not None:
        problem = state.plan_run.check_call(
            tc, args, spec.permission, turn.collected_tool_calls
        )
        if problem:
            return (yield from _guarded_result(
                state, tc, name=name, args=args, result_text=json.dumps({"error": problem})
            ))
    if needs_confirm or reason:
        file_call = name in {"write_file", "edit_file", "rm"}
        target = approval_target(agent.workspace, args) if file_call else None
        approved = yield from _ask_approval(
            state, tc, name, args, spec, confirm_warning, reason=reason, file_target=target
        )
        if not approved:
            yield from _reject_call(state, tc, name)
            return False
        if file_call and target != approval_target(agent.workspace, args):
            error = {"error": "File target changed while awaiting approval. Retry for a fresh decision."}
            return (yield from _guarded_result(
                state, tc, name=name, args=args, result_text=json.dumps(error)
            ))

    result_value, result_text = yield from _execute(
        state, tc, name, args, needs_confirm=needs_confirm, warning=confirm_warning
    )
    if name == SCREENSHOT and state.vision_supported and isinstance(result_value, dict) and result_value.get("status") == "ok":
        image = view_image(agent.workspace, {"path": result_value["path"]})
        if isinstance(image, ImageResult):
            image.update(result_value)
            result_value = image
        else:
            result_value = {**result_value, "image_error": image["error"]}
        result_text = json.dumps(result_value, ensure_ascii=False)
    return (yield from _finish_call(state, tc, args, result_value, result_text))


def _image_transfer_warning(state: RunState) -> str:
    provider = state.agent.config.provider_for(state.model)
    host = urlsplit(provider.base_url).hostname or ""
    local = host.casefold() == "localhost"
    if not local:
        try:
            local = ipaddress.ip_address(host).is_loopback
        except ValueError:
            pass
    target = host or provider.id
    if local and provider.locality == "local":
        target = state.agent.runtime.remote_model_host(state.model)
    return f"Allow sending the requested image to the model endpoint {target}?" if target else ""


def _finish_call(
    state: RunState, tc: dict[str, Any], args: Any, result_value: Any, result_text: str
) -> Generator[AgentStreamEvent, None, bool]:
    name = tc["name"]
    # Persist the same text the model sees. Image bytes are run-local.
    result_text = state.agent._cap_result(result_text, str(tc["_id"]), state.model_name, tool_name=name)

    if (yield from _guarded_result(state, tc, name=name, args=args, result_text=result_text)):
        return True
    if isinstance(result_value, ImageResult):
        state.messages[-1][TOOL_IMAGE] = {
            "url": result_value.image_url,
            "width": result_value["width"],
            "height": result_value["height"],
        }
        images = [message for message in state.messages if TOOL_IMAGE in message]
        for old in images[:-MAX_LIVE_IMAGES]:
            del old[TOOL_IMAGE]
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
    spec: ToolSpec | None,
    confirm_warning: str,
    *,
    reason: str | None = None,
    file_target: tuple | None = None,
) -> Generator[AgentStreamEvent, None, bool]:
    """Wait for the user's decision; a rejection answers the call."""
    agent = state.agent
    remember_supported = spec is not None and reason is None and not confirm_warning and agent._remember_supported(name, args)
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
            arguments=json.dumps(args, ensure_ascii=False) if reason else str(tc["arguments"]),
            remember_supported=remember_supported,
            remember_pattern=agent._suggested_remember_pattern(name, args) if remember_supported else None,
            warning="\n".join(part for part in (confirm_warning, reason) if part),
            tool_call_id=tc["_id"],
        )
        auto_authorized = False

        def reconsider() -> None:
            nonlocal auto_authorized
            if spec is None or not agent._confirmation_requirements(name, args, spec)[0]:
                if submit_confirmation(decision_id, True):
                    auto_authorized = True

        policy = agent.workspace.live_permissions
        with policy.pending(reconsider) if policy else nullcontext():
            try:
                decision = decision_q.get(timeout=APPROVAL_TIMEOUT)
                outcome = "cancelled" if decision.cancelled else "answered"
            except queue.Empty:
                decision = ConfirmationDecision(approved=False)
                outcome = "expired"
    finally:
        close_decision(decision_id, outcome)
    if not decision.approved:
        return False
    if auto_authorized:
        yield StreamToolAuthorizedEvent(decision_id=decision_id)
    if (
        decision.remember and remember_supported and spec is not None
        and (file_target is None or file_target == approval_target(agent.workspace, args))
        and agent._remember_supported(name, args)
    ):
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


def _reject_call(state: RunState, tc: dict[str, Any], name: str) -> Generator[AgentStreamEvent, None, None]:
    text = json.dumps({"status": "rejected_by_user", "tool": name})
    yield StreamToolResultEvent(name=name, result=text, tool_call_id=tc["_id"])
    state.messages.append({"role": "tool", "tool_call_id": tc["_id"], "content": text})


def _execute(
    state: RunState, tc: dict[str, Any], name: str, args: Any, *, needs_confirm: bool, warning: str
) -> Generator[AgentStreamEvent, None, tuple[Any, str]]:
    """Run the tool: ``(result_value, result_text)``."""
    agent = state.agent
    result_value: Any = None
    try:
        if name == "task":
            # The sub-agent loop runs here, not in a tool handler, so
            # its progress streams as notices; only its final answer
            # becomes the tool result.
            child_approval = None
            if agent.workspace.permission_level == "minimal":
                child_approval = partial(_run_child_with_approval, state, tc["_id"])
            result_value = yield from run_task(agent, args, model=state.model, execute_with_approval=child_approval)
        elif needs_confirm:
            # User-approved: execute directly to bypass policy gate. The
            # arguments passed the strict check before the prompt, and an
            # approval cannot change them, so they are not checked again.
            spec = agent.tools.get(name)
            blocked = agent._network_block(name, args, spec)
            if blocked is not None:
                return blocked, json.dumps(blocked, ensure_ascii=False)
            handler = agent.tools.handler(name)
            started = time.monotonic()
            # A routine approval in an explicit ask policy only covers a routine
            # change. The destination may have changed while the prompt was open.
            if isinstance(handler, FileTool) and not warning:
                result_value = handler.run(args, "routine")
            else:
                with plan_tool_scope("checklist" if state.mode == "agent" else "plan"):
                    result_value = handler(args)
            agent.audit.record(
                tool_name=name,
                permission=spec.permission.value,
                arguments=args,
                result_summary=summarize_result(result_value),
                confirmation_required=True,
                elapsed_seconds=round(time.monotonic() - started, 4),
            )
        else:
            return _call_without_approval(state, name, args)
        result_text = json.dumps(result_value, ensure_ascii=False, default=str)
    except Exception as exc:
        result_value = None
        result_text = json.dumps({"error": str(exc)}, ensure_ascii=False)
    return result_value, result_text


def _run_child_with_approval(
    state: RunState, parent_id: str, name: str, args: dict[str, Any]
) -> Generator[AgentStreamEvent, None, str]:
    """A delegated read still belongs to the parent run's one-call approval policy."""
    agent = state.agent
    spec = agent.tools.get(name)
    error = agent._invalid_tool_arguments(name, args, spec, strict=True) or agent._network_block(name, args, spec)
    if error:
        return json.dumps(error, ensure_ascii=False)
    tc = {"name": name, "arguments": json.dumps(args, ensure_ascii=False), "_id": uuid.uuid4().hex}
    approved = yield from _ask_approval(state, tc, name, args, spec, "")
    if approved:
        value, text = yield from _execute(state, tc, name, args, needs_confirm=True, warning="")
        summary = text if value is None or "error" in value else summarize_result(value)
    else:
        text = json.dumps({"status": "rejected_by_user", "tool": name})
        summary = text
    yield StreamToolResultEvent(name=name, result=summary, tool_call_id=tc["_id"], parent_tool_call_id=parent_id)
    return cap_tool_text(text, CHILD_TOOL_RESULT_MAX_CHARS)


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
