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

from typing import Any, Callable

from codeagents.core.workspace import Workspace
from codeagents.tools import ToolRegistry
from codeagents.tools._native_specs import NATIVE_TOOL_SPECS
from codeagents.tools.capabilities import register_capability_tools
from codeagents.tools.filesystem import (
    edit_file,
    glob_files,
    grep,
    ls,
    pwd,
    read_file,
    rm,
    with_diagnostics as _with_diagnostics,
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
    # Compact tool surface in the spirit of opencode: read/write/edit/glob/
    # grep/bash + workspace + plans + RAG + web + sessions. Anything else
    # (mkdir, mv, git, tests, python, conda, ...) goes through bash.
    handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
        # Read / navigate.
        "read_file": lambda args: read_file(workspace, args),
        "pwd": lambda args: pwd(workspace, args),
        "ls": lambda args: ls(workspace, args),
        "grep": lambda args: grep(workspace, args),
        "glob_files": lambda args: glob_files(workspace, args),
        "cd": lambda args: cd(workspace, args),
        "change_workspace": lambda args: change_workspace(workspace, args),
        # Web.
        "web_search": lambda args: web_search(workspace, args),
        "web_fetch": lambda args: web_fetch(workspace, args),
        "paper_search": lambda args: paper_search(workspace, args),
        # RAG.
        "recall_chat": lambda args: recall_chat(workspace, args),
        "search_code": lambda args: search_code(workspace, args),
        # Plans.
        "create_plan": lambda args: create_plan_tool(workspace, args),
        "patch_plan": lambda args: patch_plan_tool(workspace, args),
        "mark_step": lambda args: mark_step_tool(workspace, args),
        "list_plans": lambda args: list_plans_tool(workspace, args),
        # Inter-session tools (Sessions API v2).
        "list_sessions": lambda args: list_sessions(workspace, args),
        "read_session": lambda args: read_session(workspace, args),
        "send_to_session": lambda args: send_to_session(workspace, args),
        # Write / shell. write_file/edit_file results gain LSP diagnostics
        # when a language server covers the file.
        "rm": lambda args: rm(workspace, args),
        "write_file": lambda args: _with_diagnostics(workspace, lsp, args, write_file(workspace, args)),
        "edit_file": lambda args: _with_diagnostics(workspace, lsp, args, edit_file(workspace, args)),
        "bash": lambda args: dangerous_shell(workspace, args),
    }
    for name, handler in handlers.items():
        registry.register(_SPECS[name], handler=handler)
    # When ``lsp`` is None the agent simply has no LSP tools (degrades to
    # read_file / search_code).

    # Capability layer: use_skill (load a SKILL.md on demand) and task
    # (sub-agent in an isolated context; driven by the agent loop).
    register_capability_tools(registry, workspace)
