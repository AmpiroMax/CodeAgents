"""Plan-store tools: create_plan / patch_plan / mark_step / list_plans.

Thin handlers around :class:`codeagents.stores.plan.PlanStore`. The
``chat_id`` is injected by ``AgentCore`` via ``workspace.chat_id`` so the
model never has to pass it explicitly.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from codeagents.core.workspace import Workspace
from codeagents.stores.plan import Plan, PlanKind, PlanLimitError, PlanStore, PlanSummary, default_plans_dir

_plan_kind: ContextVar[PlanKind | None] = ContextVar("plan_tool_kind", default=None)
PLAN_MUTATIONS = frozenset({"create_plan", "patch_plan", "mark_step"})


@contextmanager
def plan_tool_scope(kind: PlanKind) -> Iterator[None]:
    token = _plan_kind.set(kind)
    try:
        yield
    finally:
        _plan_kind.reset(token)


def _require_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing required string argument: {key}")
    return value


def plan_store_for(workspace: Workspace) -> PlanStore:
    if workspace.chat_store_root is not None:
        flat = default_plans_dir()
        return PlanStore(root=flat) if flat else PlanStore(chats_dir=workspace.chat_store_root)
    return PlanStore.global_default()


def _in_workspace_chat(plan: Plan, workspace: Workspace) -> bool:
    return plan.chat_id == workspace.chat_id and (
        not plan.workspace or plan.workspace == str(workspace.root)
    )


def active_chat_plan(workspace: Workspace, *, kind: PlanKind) -> Plan | None:
    if not workspace.chat_id:
        return None
    active = [
        plan for plan in plan_store_for(workspace).active(chat_id=workspace.chat_id)
        if plan.kind == kind and _in_workspace_chat(plan, workspace)
    ]
    # Legacy chats may have multiple drafts. Prefer work already underway,
    # then the most recently updated plan (the store lists newest first).
    return next((p for p in active if p.status == "building"), active[0] if active else None)


def _plan_content(plan: Plan) -> dict[str, Any]:
    content = {"checklist": plan.checklist()} if plan.kind == "checklist" else {"markdown": plan.to_markdown()}
    return {**PlanSummary.from_plan(plan).to_dict(), **content}


def saved_plan_result(plan: Plan, notice: str) -> dict[str, Any]:
    return {**_plan_content(plan), "notice": notice}


def create_plan_tool(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    title = _require_str(args, "title").strip()
    summary = str(args.get("summary") or "").strip()
    raw_steps = args.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        return {"error": "steps must be a non-empty list of {title, detail} objects"}
    norm_steps: list[dict[str, Any]] = []
    for step in raw_steps:
        if not isinstance(step, dict):
            return {"error": "each step must be an object with 'title' and 'detail'"}
        s_title = str(step.get("title") or step.get("name") or "").strip()
        if not s_title:
            return {"error": "each step requires a non-empty 'title'"}
        norm_steps.append(
            {
                "title": s_title,
                "detail": str(step.get("detail") or step.get("description") or "").strip(),
            }
        )
    scope = _plan_kind.get()
    chat_id = workspace.chat_id if scope else (workspace.chat_id or str(args.get("chat_id") or "")).strip()
    kind = scope or "plan"
    try:
        plan = plan_store_for(workspace).create(
            title=title, summary=summary, steps=norm_steps,
            workspace=str(workspace.root), chat_id=chat_id, kind=kind,
        )
    except PlanLimitError as exc:
        return {"error": str(exc)}
    if kind == "checklist":
        return saved_plan_result(
            plan, "Use these working steps if they fit the current request. Use patch_plan to revise them and mark_step to record progress."
        )
    return saved_plan_result(
        plan, "Plan saved. Start its first step with mark_step and execute it in this run."
    )


def patch_plan_tool(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    from codeagents.stores.plan import PlanNotFoundError

    plan_id = _require_str(args, "plan_id").strip()
    title = args.get("title")
    summary = args.get("summary")
    raw_steps = args.get("steps")
    steps: list[dict[str, Any]] | None = None
    if raw_steps is not None:
        if not isinstance(raw_steps, list):
            return {"error": "steps must be a list when provided"}
        steps = []
        for step in raw_steps:
            if not isinstance(step, dict):
                return {"error": "each step must be an object"}
            s_title = str(step.get("title") or step.get("name") or "").strip()
            if not s_title:
                return {"error": "each step requires a non-empty 'title'"}
            normalized: dict[str, Any] = {"title": s_title}
            if "detail" in step or "description" in step:
                normalized["detail"] = str(step.get("detail", step.get("description")) or "").strip()
            if "previous_step_n" in step:
                normalized["previous_step_n"] = step["previous_step_n"]
            steps.append(normalized)
    if title is None and summary is None and steps is None:
        return {"error": "provide at least one of title, summary, steps"}
    try:
        store = plan_store_for(workspace)
        if (workspace.chat_id or _plan_kind.get()) and not _in_workspace_chat(store.load(plan_id), workspace):
            return {"error": "The plan belongs to another chat."}
        plan = store.patch(
            plan_id,
            title=title.strip() if isinstance(title, str) else None,
            summary=summary.strip() if isinstance(summary, str) else None,
            steps=steps,
            kind=_plan_kind.get(),
        )
    except PlanNotFoundError:
        return {"error": f"plan {plan_id} not found"}
    except (PlanLimitError, ValueError) as exc:
        return {"error": str(exc)}
    return _plan_content(plan)


def mark_step_tool(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    from codeagents.stores.plan import PlanNotFoundError

    plan_id = _require_str(args, "plan_id").strip()
    try:
        step_n = int(args["step_n"])
    except (KeyError, TypeError, ValueError):
        return {"error": "step_n must be an integer"}
    status = str(args.get("status") or "").strip()
    if status not in {"pending", "in_progress", "done", "skipped"}:
        return {
            "error": "status must be one of 'pending', 'in_progress', 'done', 'skipped'"
        }
    note = str(args.get("note") or "").strip()
    try:
        store = plan_store_for(workspace)
        if (workspace.chat_id or _plan_kind.get()) and not _in_workspace_chat(store.load(plan_id), workspace):
            return {"error": "The plan belongs to another chat."}
        plan = store.mark_step(plan_id, step_n, status, note=note, kind=_plan_kind.get())  # type: ignore[arg-type]
    except PlanNotFoundError:
        return {"error": f"plan {plan_id} not found"}
    except ValueError as exc:
        return {"error": str(exc)}
    return {**PlanSummary.from_plan(plan).to_dict(), "checklist": plan.checklist()}


def list_plans_tool(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    raw = str(args.get("status") or "all").strip().lower()
    kind = _plan_kind.get()
    scoped = bool(workspace.chat_id or kind)
    plans = plan_store_for(workspace).list(chat_id=workspace.chat_id if scoped else None)
    if scoped:
        plans = [p for p in plans if _in_workspace_chat(p, workspace)]
    if kind is not None:
        plans = [p for p in plans if p.kind == kind]
    if raw == "active":
        from codeagents.stores.plan import ACTIVE_STATUSES

        plans = [p for p in plans if p.status in ACTIVE_STATUSES]
    elif raw in {"draft", "building", "completed", "rejected"}:
        plans = [p for p in plans if p.status == raw]
    rows = []
    for plan in plans:
        row = PlanSummary.from_plan(plan).to_dict()
        if plan.kind == "checklist":
            row["checklist"] = plan.checklist()
        rows.append(row)
    return {"plans": rows}


__all__ = [
    "create_plan_tool",
    "list_plans_tool",
    "mark_step_tool",
    "patch_plan_tool",
]
