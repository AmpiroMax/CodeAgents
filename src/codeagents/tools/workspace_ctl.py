"""Workspace navigation tools (``cd`` and ``change_workspace``).

``cd`` changes the working directory, as does a directory change in a
foreground Bash command. ``change_workspace`` switches the project root
and its approval scope.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from codeagents.core.workspace import Workspace, WorkspaceError


def _require_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing required string argument: {key}")
    return value


def cd(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    raw = _require_str(args, "path")
    target = Path(raw).expanduser()
    try:
        workspace.change_cwd(target)
    except WorkspaceError as exc:
        return {"error": str(exc)}
    return directory_status(workspace)


def directory_status(workspace: Workspace) -> dict[str, Any]:
    """Explain where subsequent file operations resolve after a directory change."""
    inside = workspace.is_inside_root()
    return {
        "cwd": str(workspace.cwd),
        "workspace_root": str(workspace.root),
        "inside_workspace": inside,
        "read_only": workspace.read_only,
        "notice": (
            "Relative paths start in this directory."
            if inside
            else "Relative paths now start outside the project. Use an absolute project path "
                 "or cd back to workspace_root for project edits."
        ),
    }


def change_workspace(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    raw = _require_str(args, "path")
    target = Path(raw).expanduser()
    try:
        new_root = workspace.change_root(target)
    except WorkspaceError as exc:
        return {"error": str(exc)}
    return {
        "workspace_root": str(new_root),
        "cwd": str(workspace.cwd),
        "notice": (
            "Workspace switched. Approvals/permissions are scoped to the new root; "
            "you may need to re-grant write/network access."
        ),
    }


__all__ = ["cd", "change_workspace"]
