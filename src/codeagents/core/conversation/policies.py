"""Policy guidance for using the per-turn working-checklist snapshot.

Tool names used here must be in Agent mode's catalog.
"""

from __future__ import annotations

WORKING_CHECKLIST_ADDENDUM = (
    "\n\n## Saved working steps\n"
    "If working steps are supplied with this turn, use them when they help with the latest request. The latest user instruction "
    "takes precedence, including requests to change, skip, reorder, or revisit steps. "
    "Apply requested edits directly with `patch_plan` and update status with `mark_step`. "
    "Keep still-valid results and reopen affected steps when they need more work. "
    "For an unrelated question, leave the existing checklist alone unless the user asks to change it. "
    "For a new multi-step task, revise the checklist to match the new task if useful.\n"
)


__all__ = ["WORKING_CHECKLIST_ADDENDUM"]
