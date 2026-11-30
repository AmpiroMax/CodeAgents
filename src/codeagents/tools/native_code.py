"""Registers the native tool surface (filesystem / shell / web / plans /
workspace control / RAG / sessions).

The actual handler implementations live in dedicated subsystem modules:

- ``codeagents.tools.filesystem``      — read/write/edit/ls/grep/glob/rm
- ``codeagents.tools.shell``           — bash + subprocess helpers
- ``codeagents.tools.web``             — web_fetch, web_search
- ``codeagents.tools.papers``          — paper_search
- ``codeagents.tools.plans``           — create_plan / patch_plan / mark_step / list_plans
- ``codeagents.tools.workspace_ctl``   — cd / change_workspace
- ``codeagents.tools.rag``             — recall_chat / search_code
- ``codeagents.tools.sessions``        — list_sessions / read_session / send_to_session
- ``codeagents.tools.capabilities``    — use_skill / task (sub-agent)

Descriptions, parameter schemas and permissions come from
:data:`codeagents.tools._native_specs.NATIVE_TOOL_SPECS`; this module only
attaches handlers to those specs by name.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from codeagents.core.workspace import Workspace
from codeagents.tools import ToolRegistry
from codeagents.tools._native_specs import NATIVE_TOOL_SPECS
from codeagents.tools.capabilities import register_capability_tools
from codeagents.tools.filesystem import (
    FileTool,
    edit_file,
    glob_files,
    grep,
    ls,
    pwd,
    read_file,
    rm,
    write_file,
)
from codeagents.tools.papers import paper_search
from codeagents.tools.plans import (
    create_plan_tool,
    list_plans_tool,
    mark_step_tool,
    patch_plan_tool,
)
from codeagents.tools.rag import recall_chat, search_code
from codeagents.tools.sessions import list_sessions, read_session, send_to_session
from codeagents.tools.shell import dangerous_shell
from codeagents.tools.web import web_fetch, web_search
from codeagents.tools.workspace_ctl import cd, change_workspace

__all__ = [
    "register_code_tools",
    # Re-exports: handler functions tests import from here.
    "cd",
    "change_workspace",
    "create_plan_tool",
    "dangerous_shell",
    "edit_file",
    "glob_files",
    "grep",
    "list_plans_tool",
    "ls",
    "mark_step_tool",
    "patch_plan_tool",
    "pwd",
    "read_file",
    "recall_chat",
    "rm",
    "search_code",
    "web_fetch",
    "web_search",
    "write_file",
]

_SPECS = {spec.name: spec for spec in NATIVE_TOOL_SPECS}


def register_code_tools(
    registry: ToolRegistry, workspace: Workspace, *, lsp: Any | None = None
) -> None:
    handlers = {
        "read_file": read_file,
        "pwd": pwd,
        "ls": ls,
        "grep": grep,
        "glob_files": glob_files,
        "cd": cd,
        "change_workspace": change_workspace,
        "web_search": web_search,
        "web_fetch": web_fetch,
        "paper_search": paper_search,
        "recall_chat": recall_chat,
        "search_code": search_code,
        "create_plan": create_plan_tool,
        "patch_plan": patch_plan_tool,
        "mark_step": mark_step_tool,
        "list_plans": list_plans_tool,
        "list_sessions": list_sessions,
        "read_session": read_session,
        "send_to_session": send_to_session,
        "rm": rm,
    }
    for name, handler in handlers.items():
        registry.register(_SPECS[name], handler=partial(handler, workspace))
    for name, handler in (("write_file", write_file), ("edit_file", edit_file)):
        registry.register(_SPECS[name], handler=FileTool(handler, workspace, lsp))
    registry.register(_SPECS["bash"], handler=partial(dangerous_shell, workspace))

    # When ``lsp`` is None the agent simply has no LSP tools (degrades to
    # read_file / search_code).

    # Capability layer: use_skill (load a SKILL.md on demand) and task
    # (sub-agent in an isolated context; driven by the agent loop).
    register_capability_tools(registry, workspace)
