"""Bind core tool schemas to the current workspace and its language server."""

from __future__ import annotations

from functools import partial
from typing import Any

from codeagents.core.workspace import Workspace
from codeagents.tools import ToolRegistry
from codeagents.tools._native_specs import NATIVE_SPECS_BY_NAME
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

def register_edit_tools(registry: ToolRegistry, workspace: Workspace, lsp: Any | None) -> None:
    for operation in (write_file, edit_file):
        registry.register(NATIVE_SPECS_BY_NAME[operation.__name__], handler=FileTool(operation, workspace, lsp))


def register_code_tools(
    registry: ToolRegistry, workspace: Workspace, *, lsp: Any | None = None
) -> None:
    for handler in (
        read_file, pwd, ls, grep, glob_files, cd, change_workspace, web_search, web_fetch,
        paper_search, recall_chat, search_code, list_sessions, read_session, send_to_session, rm,
    ):
        registry.register(NATIVE_SPECS_BY_NAME[handler.__name__], handler=partial(handler, workspace))
    for name, handler in (
        ("create_plan", create_plan_tool), ("patch_plan", patch_plan_tool),
        ("mark_step", mark_step_tool), ("list_plans", list_plans_tool), ("bash", dangerous_shell),
    ):
        registry.register(NATIVE_SPECS_BY_NAME[name], handler=partial(handler, workspace))
    register_edit_tools(registry, workspace, lsp)
    register_capability_tools(registry, workspace)
