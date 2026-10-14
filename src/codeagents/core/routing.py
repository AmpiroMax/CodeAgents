"""Standalone primitives extracted from the agent loop.

These were previously module-level definitions in ``agent.py``. Pulled
out so :mod:`codeagents.core.orchestrator` only contains the
:class:`AgentCore` class and the helpers that genuinely depend on
``self``.

Contents:

* :class:`ConfirmationDecision`, :func:`submit_confirmation` and the
  in-process queue ``_PENDING_DECISIONS`` — bridge between the HTTP
  ``/confirm`` endpoint and the agent's tool-call loop.
* :class:`ToolCallResult` — return type of ``AgentCore.call_tool``.
* :func:`allowed_permissions_for_mode` — thin wrapper over
  :func:`codeagents.core.modes.allowed_permissions_for`.
* :data:`RESEARCH_STAGE_BY_TOOL` — mapping used to tag streaming events
  emitted while research tools execute.
* :data:`CODING_TASKS` — task labels that should route to a coding-tuned
  model.
* :func:`summarize_result` / :func:`has_shell_metacharacters` — tiny
  pure helpers reused by the orchestrator and tool dispatch.
"""

from __future__ import annotations

import queue
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from codeagents.core.permissions import Permission


# Global registry for pending tool-call confirmations. Keyed by
# ``decision_id``; value is a ``Queue[ConfirmationDecision]`` that the
# HTTP confirm endpoint fills.
_PENDING_DECISIONS: dict[str, queue.Queue] = {}
# Decisions no longer pending, oldest first: id -> "answered", "cancelled"
# (the run was stopped or closed while the prompt showed) or "expired" (no
# answer in time). Lets ``/chat/confirm`` tell a late answer from an
# unknown id.
_CLOSED_DECISIONS: OrderedDict[str, str] = OrderedDict()
_CLOSED_DECISIONS_MAX = 1024
_DECISIONS_LOCK = threading.Lock()


@dataclass(frozen=True)
class ConfirmationDecision:
    approved: bool
    remember: bool = False
    # With ``remember``: a pattern such as ``python3 -m pytest *`` to
    # remember instead of the exact command (shell tools only).
    remember_pattern: str | None = None
    # A rejection on behalf of a run that is being stopped (not the user's).
    cancelled: bool = False


def _mark_closed(decision_id: str, outcome: str) -> None:
    with _DECISIONS_LOCK:
        _CLOSED_DECISIONS[decision_id] = outcome
        _CLOSED_DECISIONS.move_to_end(decision_id)
        while len(_CLOSED_DECISIONS) > _CLOSED_DECISIONS_MAX:
            _CLOSED_DECISIONS.popitem(last=False)


def close_decision(decision_id: str, outcome: str) -> None:
    """The prompt ``decision_id`` is over (``answered``, ``cancelled`` or
    ``expired``): stop accepting answers for it. A ``cancelled`` mark made
    earlier by :func:`cancel_confirmation` is kept."""
    _PENDING_DECISIONS.pop(decision_id, None)
    with _DECISIONS_LOCK:
        if _CLOSED_DECISIONS.get(decision_id) == "cancelled":
            return
    _mark_closed(decision_id, outcome)


def decision_status(decision_id: str) -> str | None:
    """``"pending"``, a closed outcome (see ``_CLOSED_DECISIONS``), or
    ``None`` for an id this process never issued (or forgot)."""
    with _DECISIONS_LOCK:
        closed = _CLOSED_DECISIONS.get(decision_id)
    if closed is not None:
        return closed
    return "pending" if decision_id in _PENDING_DECISIONS else None


def submit_confirmation(
    decision_id: str,
    approved: bool,
    *,
    remember: bool = False,
    remember_pattern: str | None = None,
) -> bool:
    """Deliver a decision for a pending tool confirmation.

    Returns ``True`` if the decision was delivered to a waiter. Never
    blocks: a decision that was already answered (e.g. by another window,
    or by a cancel racing the approval prompt) is ignored and ``False``
    returned — the waiter may be the calling thread itself.
    """
    q = _PENDING_DECISIONS.get(decision_id)
    if q is None:
        return False
    try:
        q.put_nowait(
            ConfirmationDecision(
                approved=approved,
                remember=remember,
                remember_pattern=(remember_pattern or "").strip() or None,
            )
        )
    except queue.Full:
        return False
    return True


def cancel_confirmation(decision_id: str) -> bool:
    """Reject a pending prompt because its run is stopping. Unlike a user's
    rejection, a later answer to it is refused as ``cancelled``."""
    q = _PENDING_DECISIONS.get(decision_id)
    if q is None:
        return False
    try:
        q.put_nowait(ConfirmationDecision(approved=False, cancelled=True))
    except queue.Full:
        return False  # already answered: that answer stands
    _mark_closed(decision_id, "cancelled")
    return True


@dataclass(frozen=True)
class ToolCallResult:
    tool_name: str
    result: dict[str, Any]
    confirmation_required: bool


# Maps research tool names to a stream "stage" tag (Phase 2.B.3).
RESEARCH_STAGE_BY_TOOL: dict[str, str] = {
    "plan_research": "plan_ready",
    "expand_query": "queries_ready",
    "extract_facts": "facts_extracted",
    "draft_section": "section_drafted",
    "assemble_report": "assembled",
}


CODING_TASKS = {"code", "coding", "edit", "fast"}


def allowed_permissions_for_mode(mode: str) -> set[Permission] | None:
    """``None`` means all enabled tools; otherwise restrict by permission.

    Thin wrapper around :func:`codeagents.core.modes.allowed_permissions_for`.
    """
    from codeagents.core.modes import allowed_permissions_for

    return allowed_permissions_for(mode)


def summarize_result(result: dict[str, Any]) -> str:
    if "status" in result:
        return str(result["status"])
    if "exit_code" in result:
        return f"exit_code={result['exit_code']}"
    if "content" in result:
        return f"content_chars={len(str(result['content']))}"
    if "diff" in result:
        return f"diff_chars={len(str(result['diff']))}"
    return "ok"


def has_shell_metacharacters(command: str) -> bool:
    return any(char in command for char in "\n\r;&|<>`$")


__all__ = [
    "CODING_TASKS",
    "ConfirmationDecision",
    "RESEARCH_STAGE_BY_TOOL",
    "ToolCallResult",
    "_PENDING_DECISIONS",
    "allowed_permissions_for_mode",
    "cancel_confirmation",
    "close_decision",
    "decision_status",
    "has_shell_metacharacters",
    "submit_confirmation",
    "summarize_result",
]
