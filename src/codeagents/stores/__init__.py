"""Persistent stores for chats, plans, and projects.

Each module owns one storage surface:

* :mod:`codeagents.stores.chat` — chat sessions on disk.
* :mod:`codeagents.stores.projects` — projects (named working dirs grouping chats).
* :mod:`codeagents.stores.plan` — task plans.
"""

from codeagents.stores.chat import ChatStore, ChatSummary, default_chats_dir
from codeagents.stores.plan import (
    Plan,
    PlanLimitError,
    PlanNotFoundError,
    PlanStep,
    PlanStore,
    PlanSummary,
    default_plans_dir,
)
from codeagents.stores.projects import Project, ProjectNotFoundError, ProjectStore

__all__ = [
    "ChatStore",
    "ChatSummary",
    "Plan",
    "PlanLimitError",
    "PlanNotFoundError",
    "PlanStep",
    "PlanStore",
    "PlanSummary",
    "Project",
    "ProjectNotFoundError",
    "ProjectStore",
    "default_chats_dir",
    "default_plans_dir",
]
