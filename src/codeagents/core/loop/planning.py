"""Bind one user-initiated Plan run to its persisted checklist."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Any

from codeagents.core.permissions import Permission
from codeagents.stores.plan import ACTIVE_STATUSES, Plan, PlanNotFoundError, PlanStore
from codeagents.tools.plans import active_chat_plan, saved_plan_result

if TYPE_CHECKING:
    from codeagents.core.orchestrator import AgentCore

_CREATE_LOCK = Lock()


@dataclass
class PlanRun:
    store: PlanStore
    plan_id: str = ""
    reminded: bool = False

    def create(self, agent: AgentCore, args: dict[str, Any]) -> dict[str, Any]:
        # A second run could have saved its checklist since our preparation.
        with _CREATE_LOCK:
            existing = self.saved() if self.plan_id else active_chat_plan(agent.workspace, kind="plan")
            if self.plan_id and (existing is None or existing.status not in ACTIVE_STATUSES):
                return {"error": f"The saved plan {self.plan_id} is closed or was removed."}
            if existing:
                self.plan_id = existing.id
                return saved_plan_result(existing, "Resume this plan at its first unfinished step.")
            result = agent.call_tool("create_plan", args).result
            if result.get("id"):
                self.plan_id = result["id"]
            return result

    def saved(self) -> Plan | None:
        if self.plan_id:
            try:
                return self.store.load(self.plan_id)
            except PlanNotFoundError:
                pass
        return None

    def check_call(
        self,
        call: dict[str, Any],
        args: dict[str, Any],
        permission: Permission,
        calls: list[dict[str, Any]],
    ) -> str | None:
        name = call["name"]
        tracking = name in {"mark_step", "patch_plan"}
        if not tracking and permission in {Permission.READ_ONLY, Permission.NETWORK}:
            return None
        if tracking and args.get("plan_id") != self.plan_id:
            return "Use the saved plan ID for this run."
        plan = self.saved()
        if plan is None:
            return "Save the plan with create_plan before executing its steps."
        if plan.status not in ACTIVE_STATUSES:
            return f"Plan {plan.id} is {plan.status}."
        if name == "patch_plan":
            return None
        step = next((s for s in plan.steps if s.status not in {"done", "skipped"}), None)
        if step is None:
            return "The plan has no unfinished steps."
        if name == "mark_step":
            if args.get("step_n") != step.n:
                return f"Resume at the first unfinished step, {step.n}."
            if (
                args.get("status") in {"done", "skipped"}
                and not str(args.get("note") or "").strip()
            ):
                return "Record the verified result or the reason for skipping in note."
            if args.get("status") != "done":
                return None
            if call is not calls[0] or any(other["name"] != "mark_step" for other in calls):
                return "Inspect the tool results before marking the step done in the next turn."
        if step.status != "in_progress":
            return f"Mark step {step.n} in_progress before doing or finishing its work."
        return None

    def unfinished(self) -> str | None:
        plan = self.saved()
        if plan is None:
            return "This run has no saved plan. Call create_plan with the steps to execute."
        if plan.status == "completed" and plan.is_complete:
            return None
        if plan.status not in ACTIVE_STATUSES:
            return f"Plan {plan.id} is {plan.status}."
        return f"Continue plan {plan.id} at the first unfinished step.\n{plan.to_markdown()}"
