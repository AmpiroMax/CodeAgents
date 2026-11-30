"""Filesystem-flavoured native tools.

Read/write/edit/remove files, directory listing, glob, grep (with rg
fallback to a pure-python search), and the LSP-diagnostics post-processor
that ``write_file``/``edit_file`` use.
"""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import os
import re
import shutil
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Callable, Literal

from codeagents.core import pending_edits
from codeagents.core.conversation.compaction import spill_dir, spill_exact
from codeagents.core.workspace import Workspace, WorkspaceError
from codeagents.tools.shell import _python_search, _run
from codeagents.tools.trash import move_to_trash


def _require_str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing required string argument: {key}")
    return value


def _not_found(workspace: Workspace, relative: str, what: str = "Path") -> dict[str, Any]:
    """A not-found error that names the cwd (relative paths start there) and
    the path the model probably meant."""
    return {"error": f"{what} not found: {relative} ({workspace.missing_path_hint(relative)[0]})"}


# ── Read / list ───────────────────────────────────────────────────────


_SELECTION_CONFLICT = "Stale or foreign selection_id. Re-read with for_edit=true."
_SELECTION = re.compile(r"([1-9][0-9]{0,18})-([1-9][0-9]{0,18})-[0-9a-f]{16}")


def _selection_id(
    workspace: Workspace, path: Path, first: int, last: int, content: bytes
) -> str:
    # Stateless optimistic version. Hash the whole file so inserting identical
    # lines above the selection cannot silently retarget it.
    scope = [str(workspace.root), str(path), workspace.chat_id, first, last]
    digest = hashlib.blake2s(digest_size=8)
    digest.update(json.dumps(scope).encode("ascii") + b"\0")
    digest.update(content)
    return f"{first}-{last}-{digest.hexdigest()}"


def read_file(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    relative = _require_str(args, "path")
    for_edit = args.get("for_edit") is True
    path = workspace.resolve_writable(relative) if for_edit else workspace.resolve_for_read(relative)
    note = ""
    if not path.exists():
        if for_edit:
            return _not_found(workspace, relative, "File")
        # Reading is harmless: take the one file the path names from the
        # workspace root or the cwd's parent, and say so.
        hint, alternative = workspace.missing_path_hint(relative, exists=Path.is_file)
        if alternative is None:
            return {"error": f"File not found: {relative} ({hint})"}
        path = alternative
        note = (
            f"{relative} is not under the cwd ({workspace.display_cwd()}); "
            f"read {workspace.from_cwd(path)} instead."
        )
    if not path.is_file():
        return {"error": f"Not a file: {workspace.display_path(path)}"}
    offset = int(args.get("offset", 1))
    limit = int(args.get("limit", 200))
    result: dict[str, Any] = {"path": workspace.display_path(path)}
    if for_edit:
        if offset < 1 or limit < 1:
            return {"error": "Select a positive offset and limit.", "path": relative}
        content = path.read_bytes()
        lines = io.StringIO(content.decode("utf-8"), newline="").readlines()
        last = min(offset + limit - 1, len(lines))
        if offset > last:
            return {"error": "No lines in this range.", "path": relative}
        result["selection_id"] = _selection_id(workspace, path, offset, last, content)
        if last > offset:
            result["selection_scope"] = (
                f"edit_file will replace ALL {last - offset + 1} selected lines ({offset}-{last}). "
                "For one line, select it with limit=1 or use a unique old_text without selection_id."
            )
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
    total = len(lines)
    selected = lines[max(offset - 1, 0) : max(offset - 1, 0) + limit]
    if for_edit:
        selected = [line.rstrip("\r\n") for line in selected]
    numbered = "\n".join(f"{i}|{line}" for i, line in enumerate(selected, offset))
    if note:
        result["note"] = note
    result.update(total_lines=total, content=numbered)
    return result


def pwd(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "cwd": str(workspace.cwd),
        "workspace_root": str(workspace.root),
        "read_only": workspace.read_only,
    }


def ls(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    relative = str(args.get("path", "."))
    show_all = bool(args.get("all", False))
    long = bool(args.get("long", False))
    max_results = int(args.get("max_results", 200))
    target = workspace.resolve_for_read(relative)
    if not target.exists():
        return _not_found(workspace, relative)
    base = target if target.is_dir() else target.parent
    if target.is_file():
        return {"path": relative, "entries": [_ls_entry(target, base, long=long)], "count": 1}
    entries: list[str] = []
    for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        if not show_all and child.name.startswith("."):
            continue
        entries.append(_ls_entry(child, base, long=long))
        if len(entries) >= max_results:
            entries.append("... (truncated)")
            break
    return {"path": relative, "entries": entries, "count": len(entries)}


def grep(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    query = _require_str(args, "query")
    relative = str(args.get("path", "."))
    ignore_case = bool(args.get("ignore_case", False))
    max_count = int(args.get("max_count", 100))
    target = workspace.resolve_for_read(relative)
    if not target.exists():
        return _not_found(workspace, relative)
    if shutil.which("rg") is not None:
        argv = ["rg", "--line-number", "--max-count", str(max_count)]
        if ignore_case:
            argv.append("--ignore-case")
        # `-e` + `--` keep a query like "--pre=sh" from being parsed as an
        # rg flag (which would execute a program on every file).
        argv.extend(["-e", query, "--", str(target)])
        return _run(argv, cwd=workspace.cwd)
    return _python_search(workspace, query=query, max_count=max_count, root=target, ignore_case=ignore_case)


# ── Write / edit / remove ─────────────────────────────────────────────


def rm(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    relative = _require_str(args, "path")
    recursive = bool(args.get("recursive", False))
    force = bool(args.get("force", False))
    try:
        path = workspace.resolve_writable(relative)
    except WorkspaceError as exc:
        return {"error": str(exc)}
    if path == workspace.root:
        return {"error": "Refusing to remove the workspace root"}
    display_path = workspace.display_path(path)
    if not path.exists():
        if force:
            return {"status": "missing", "path": display_path}
        return _not_found(workspace, relative)
    # Never delete for good: the Trash (or .codeagents/trash) keeps it.
    is_dir = path.is_dir() and not path.is_symlink()
    if is_dir and not recursive:
        return {"error": f"Is a directory: {relative}. Pass recursive=true to remove directories."}
    try:
        with pending_edits.write_lock(path):
            moved_to = move_to_trash(path, workspace_root=workspace.root)
    except OSError as exc:
        return {"error": f"Could not move {relative} to the Trash: {exc}"}
    return {
        "status": "removed",
        "path": display_path,
        "kind": "directory" if is_dir else "file",
        "recursive": is_dir,
        "moved_to": moved_to,
    }


FileReview = Literal["preview", "routine", "approved"]
_WRITE_DRAFT_ID = re.compile(r"[0-9a-f]{24}")
# Match control surfaces by location or conventional name. Game assets,
# build descriptions and source code have no extension allowlist.
_CONTROL_DIRS = frozenset({
    ".ssh", ".gnupg", ".aws", ".codex", ".claude", ".cursor", ".vscode", ".idea",
    ".config", ".husky", ".githooks", "githooks", ".gitlab", ".circleci", ".devcontainer",
})
_CONTROL_FILES = frozenset({
    "agents.md", "claude.md", "gemini.md", ".gitmodules", ".gitattributes", ".gitconfig",
    ".gitignore", ".gitlab-ci.yml", ".pre-commit-config.yaml", ".npmrc", ".pypirc", ".netrc", ".envrc",
    ".bashrc", ".zshrc", ".profile", "package.json", "pyproject.toml", "setup.py",
    "conftest.py", "sitecustomize.py", "usercustomize.py", "cargo.toml", "build.rs",
})
_CONTROL_PATHS = frozenset({
    "config/local.toml", "config/models.toml", "config/model_registry.toml",
    "config/providers.toml", "config/providers.example.toml", "registry/permissions.toml",
    "registry/mcp.toml", "registry/jobs.toml", "registry/lsp.toml",
})
_SETTINGS_NAME = re.compile(
    r"(?:^|[.])(config|settings|credentials|secrets?|permissions)"
    r"(?:[.](?:js|mjs|cjs|ts|py|rb|json|toml|ini|cfg|conf|ya?ml))*$"
)


def approval_target(workspace: Workspace, args: dict[str, Any]) -> tuple:
    """Bind a one-time file decision to the workspace, target and observed version."""
    try:
        path = workspace.resolve_writable(_require_str(args, "path"))
        try:
            st = path.stat()
        except FileNotFoundError:
            return workspace.root, path, None
        return workspace.root, path, st.st_dev, st.st_ino, st.st_ctime_ns
    except (OSError, ValueError, RuntimeError):
        return workspace.root, workspace.cwd, "unresolved"


def _requires_approval(tool: str, reason: str) -> dict[str, Any]:
    return {"status": "confirmation_required", "tool": tool, "warning": reason}


def _path_warning(workspace: Workspace, relative: str, path: Path) -> str:
    # Check the spelling as well as the actual target. A symlink or '..'
    # can hide a sensitive destination behind an ordinary source name.
    if workspace.cwd / relative != path or path.resolve() != path or workspace.read_only:
        return "The file path is indirect or the current directory is outside the workspace."
    parts = tuple(part.casefold() for part in path.relative_to(workspace.root).parts)
    if not parts:
        return "This path is the workspace root."
    name = parts[-1]
    if (
        _CONTROL_DIRS.intersection(parts[:-1])
        or any(pair in {(".github", "workflows"), (".github", "actions")}
               for pair in zip(parts, parts[1:]))
        or "/".join(parts) in _CONTROL_PATHS
        or parts[:2] in {("registry", "prompts"), ("registry", "skills"), ("registry", "chat_templates")}
        or name in _CONTROL_FILES
        or name == ".env" or name.startswith(".env.")
        or _SETTINGS_NAME.search(name)
    ):
        return "This path holds project settings, credentials or execution hooks."
    if path.exists() and (not path.is_file() or path.stat().st_nlink > 1):
        return "This path is a special file, directory or hard link."
    return ""


class FileTool:
    """A native file handler can preview risk or recheck it at the mutation."""

    def __init__(self, operation: Callable[..., dict[str, Any]], workspace: Workspace, lsp: Any):
        self.operation = operation
        self.workspace = workspace
        self.lsp = lsp

    def __call__(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.run(args, "approved")

    def run(self, args: dict[str, Any], review: FileReview) -> dict[str, Any]:
        result = self.operation(self.workspace, args, review=review)
        if review == "preview" or result.get("status") == "confirmation_required":
            return result
        return with_diagnostics(self.workspace, self.lsp, result)


def _write_result_path(workspace: Workspace, relative: str, path: Path) -> dict[str, str]:
    result = {"path": relative}
    # Clients use the original spelling. Supply the actual identity whenever
    # reading that spelling from the workspace root would point elsewhere.
    if workspace.root / relative != path:
        result["resolved_path"] = str(path)
    return result


def _ambiguous_write_targets(workspace: Workspace, relative: str) -> dict[str, str] | None:
    raw = Path(relative)
    if raw.is_absolute() or relative.startswith(("./", "../")) or workspace.cwd == workspace.root:
        return None
    try:
        alternative = workspace.resolve_writable(workspace.root / raw)
    except (OSError, RuntimeError, WorkspaceError):
        return None
    if not alternative.is_file():
        return None
    try:
        path = workspace.resolve_writable(relative)
    except WorkspaceError:
        # A shell inspection may have left the cwd inside an external SDK.
        # Offer the verified project file without granting access to the SDK.
        if workspace.read_only and not workspace.is_inside_root(workspace.resolve_for_read(relative)):
            return {"workspace_root": str(alternative)}
        raise
    if alternative == path:
        return None
    return {"cwd": str(path), "workspace_root": str(alternative)}


def _save_write_draft(
    workspace: Workspace, relative: str, targets: dict[str, str], content: str,
) -> dict[str, Any]:
    directory = spill_dir(workspace.root, workspace.chat_id)
    payload = json.dumps({"targets": list(targets.values()), "content": content})
    saved = spill_exact(directory, "write-draft", payload) if directory.resolve() == directory else None
    if saved is None:
        return {"error": "Ambiguous write target and the draft could not be saved.", "path": relative}
    return {
        "status": "target_selection_required",
        "path": relative,
        "draft_id": saved.stem.removeprefix("write-draft-"),
        "targets": targets,
        "hint": "No file written. Choose an absolute path from targets, then call write_file with "
                "that path and this draft_id instead of content.",
    }


def _load_write_draft(workspace: Workspace, relative: str, path: Path, draft_id: Any) -> str:
    if not isinstance(draft_id, str) or not _WRITE_DRAFT_ID.fullmatch(draft_id):
        raise ValueError("Invalid write draft id.")
    if relative != str(path):
        raise ValueError("Use one of the absolute paths returned with the write draft.")
    directory = spill_dir(workspace.root, workspace.chat_id)
    draft_path = directory / f"write-draft-{draft_id}.raw"
    if draft_path.resolve() != draft_path:
        raise ValueError("Write draft is unavailable in this chat.")
    try:
        data = draft_path.read_bytes()
        draft = json.loads(data)
    except (OSError, ValueError) as exc:
        raise ValueError("Write draft is unavailable in this chat.") from exc
    if (hashlib.sha256(data).hexdigest()[:24] != draft_id or not isinstance(draft, dict)
            or not isinstance(draft.get("targets"), list) or not isinstance(draft.get("content"), str)):
        raise ValueError("Write draft is unavailable in this chat.")
    if relative not in draft["targets"]:
        raise ValueError("This path is not one of the targets returned with the write draft.")
    return draft["content"]


def write_file(
    workspace: Workspace, args: dict[str, Any], *, review: FileReview = "approved"
) -> dict[str, Any]:
    relative = _require_str(args, "path")
    content = args.get("content")
    if "draft_id" not in args and isinstance(content, str):
        if targets := _ambiguous_write_targets(workspace, relative):
            return {} if review == "preview" else _save_write_draft(workspace, relative, targets, content)
    path = workspace.resolve_writable(relative)
    if "draft_id" in args:
        if "content" in args:
            return {"error": "Provide draft_id or content, not both.", "path": relative}
        try:
            content = _load_write_draft(workspace, relative, path, args["draft_id"])
        except ValueError as exc:
            return {"error": str(exc), "path": relative}
    elif not isinstance(content, str):
        return {"error": "Provide content or draft_id.", "path": relative}
    if review != "approved":
        reason = _path_warning(workspace, relative, path)
        if reason or path.exists():
            return _requires_approval("write_file", reason or "This replaces the entire existing file.")
        if review == "preview":
            return {}
    warning = ""
    if not path.parent.exists():
        # A new directory is often a path written from the wrong place
        # ("app/x.js" after `cd app`). Write where asked, but say so.
        _hint, alternative = workspace.missing_path_hint(
            relative, exists=lambda p: p.parent.is_dir()
        )
        if alternative is not None:
            new_dir = path.parent
            while not new_dir.parent.exists():
                new_dir = new_dir.parent
            meant = workspace.from_cwd(alternative)
            warning = (
                f"Created the new directory {workspace.display_path(new_dir)}: paths start at "
                f"the cwd ({workspace.display_cwd()}). Did you mean {meant}?"
            )
    data = content.encode("utf-8")
    inside = workspace.root if path.is_relative_to(workspace.root) else None
    if inside is None:
        path.parent.mkdir(parents=True, exist_ok=True)
    # Pin in-workspace parents. A symlink swap must not redirect a selected
    # draft or routine create between validation and the actual write.
    with pending_edits.write_lock(path, create_inside=inside) as parent:
        existed = False
        try:
            fd = os.open(path.name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666, dir_fd=parent)
        except FileExistsError:
            if review != "approved":
                return _requires_approval("write_file", "This replaces the entire existing file.")
            fd = os.open(path.name, os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW, dir_fd=parent)
            existed = True
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
    result: dict[str, Any] = {
        "status": "overwritten" if existed else "created",
        **_write_result_path(workspace, relative, path),
        "bytes": len(data),
    }
    if warning:
        result["warning"] = warning
    return result


def edit_file(
    workspace: Workspace, args: dict[str, Any], *, review: FileReview = "approved"
) -> dict[str, Any]:
    """Check and apply one edit atomically, with a unified diff for review."""
    relative = _require_str(args, "path")
    path = workspace.resolve_writable(relative)
    if review != "approved":
        reason = _path_warning(workspace, relative, path)
        if reason:
            return _requires_approval("edit_file", reason)
    if not path.exists():
        return _not_found(workspace, relative, "File")

    with pending_edits.write_lock(path):
        if review == "routine" and (reason := _path_warning(workspace, relative, path)):
            return _requires_approval("edit_file", reason)
        if not path.is_file():
            return {"error": f"Not a regular file: {relative}", "path": relative}
        result = _edit_locked(workspace, args, relative, path, review)
    # A reviewer can hold the pending-edits lock while waiting on this
    # directory. Release the directory before pruning acquires that lock.
    if "pending_edit_id" in result:
        try:
            pending_edits.prune(workspace.root)
        except Exception:
            pass
    return result


def _deletes_fragment(before: Iterable[str], after: Iterable[str]) -> bool:
    return any(line.strip() for line in before) and not any(line.strip() for line in after)


def _edit_locked(
    workspace: Workspace, args: dict[str, Any], relative: str, path: Path, review: FileReview
) -> dict[str, Any]:
    original_bytes = path.read_bytes()
    if "selection_id" in args:
        if "edits" in args or not isinstance(args.get("new_text"), str):
            return {"error": "Use selection_id with a string new_text and omit edits.", "path": relative}
        # The selection binds the exact range and file snapshot. A redundant
        # old_text from the model must neither redirect the edit nor bypass it.
        token = args["selection_id"]
        match = _SELECTION.fullmatch(token) if isinstance(token, str) else None
        if not match:
            return {"error": "Invalid selection_id. Re-read with for_edit=true.", "path": relative}
        first, last = map(int, match.groups())
        if token != _selection_id(workspace, path, first, last, original_bytes):
            conflict = {"error": _SELECTION_CONFLICT, "path": relative}
            if 1 <= last - first + 1 <= 20:
                try:
                    current = read_file(workspace, {
                        "path": relative, "offset": first, "limit": last - first + 1, "for_edit": True,
                    })
                except (OSError, UnicodeError):
                    return conflict
                if last <= current.get("total_lines", 0) and len(current["content"]) <= 2400:
                    return {
                        **conflict,
                        "error": "Stale or foreign selection_id. Review current_selection. "
                        "If these are the intended lines, copy its selection_id unchanged and retry.",
                        "current_selection": current,
                    }
            return conflict
        original_text = original_bytes.decode("utf-8")
        original_lines = io.StringIO(original_text, newline="").readlines()
        if not 1 <= first <= last <= len(original_lines):
            return {"error": "Invalid selection range.", "path": relative}
        whole_file = not any(line.strip() for line in original_lines[:first - 1]) and not any(
            line.strip() for line in original_lines[last:]
        )
        new_lines = original_lines.copy()
        preceding = original_lines[first - 2] if first > 1 else ""
        selected = original_lines[first - 1:last]
        deletes_fragment = _deletes_fragment(selected, (args["new_text"],))
        new_lines[first - 1:last] = _replacement_lines(selected, args["new_text"], preceding)
        applied = 1
    else:
        original_text = io.StringIO(original_bytes.decode("utf-8"), newline=None).read()
        original_lines = original_text.splitlines(keepends=True)

        edits = args.get("edits")
        if isinstance(edits, list) and edits:
            new_lines, applied, error = _apply_line_edits(original_lines, edits)
            if error is not None:
                return {"error": error, "path": relative}
            # Validated, non-overlapping ranges. Count meaningful lines so
            # leaving only a trailing blank line cannot disguise a rewrite.
            replaced = sum(
                bool(line.strip()) for edit in edits for line in edit.get("old_lines", [])
            )
            whole_file = replaced == sum(bool(line.strip()) for line in original_lines)
            deletes_fragment = any(
                _deletes_fragment(edit.get("old_lines", []), edit.get("new_lines", []))
                for edit in edits
            )
        elif "old_text" in args:
            old_text = _require_str(args, "old_text")
            new_text = args.get("new_text", "")
            if not isinstance(new_text, str):
                raise ValueError("new_text must be a string")
            count = original_text.count(old_text)
            if count == 0:
                result = {"error": "old_text not found in file", "path": relative}
                candidate = old_text.lstrip(" \t")
                if candidate and "\n" not in old_text and "\r" not in old_text:
                    match_line = None
                    for number, line in enumerate(original_text.split("\n"), 1):
                        if line.lstrip(" \t") != candidate:
                            continue
                        if match_line is not None:
                            break
                        match_line = number
                    else:
                        if match_line is not None:
                            result["hint"] = (
                                f"Line {match_line} matches apart from leading spaces or tabs. "
                                f"Re-read it with read_file (offset={match_line}, limit=1, for_edit=true) "
                                "and retry with selection_id or exact old_text."
                            )
                return result
            if count > 1:
                return {
                    "error": f"old_text matches {count} locations — provide more context",
                    "path": relative,
                }
            whole_file = old_text.strip() == original_text.strip()
            deletes_fragment = _deletes_fragment((old_text,), (new_text,))
            updated = original_text.replace(old_text, new_text, 1)
            new_lines = updated.splitlines(keepends=True)
            applied = 1
        else:
            return {
                "error": (
                    "Provide either `edits` (list of {line, old_lines, new_lines}) "
                    "or legacy `old_text`/`new_text`"
                ),
                "path": relative,
            }

    new_text_full = "".join(new_lines)
    if new_text_full == original_text:
        return {
            "status": "noop",
            **_write_result_path(workspace, relative, path),
            "edits_applied": applied,
            "diff": "",
        }

    if review != "approved" and (whole_file or not new_text_full.strip()):
        return _requires_approval("edit_file", "This edit replaces or empties the entire file.")
    if review != "approved" and deletes_fragment:
        return _requires_approval("edit_file", "This edit removes a non-blank fragment of the file.")
    if review == "preview":
        return {}

    diff_path = workspace.display_path(path)
    diff = "".join(
        difflib.unified_diff(
            original_lines,
            new_lines,
            fromfile=f"a/{diff_path}",
            tofile=f"b/{diff_path}",
            n=3,
        )
    )

    proposed_bytes = new_text_full.encode("utf-8")
    if not pending_edits.replace_file_bytes(path, proposed_bytes, expected=original_bytes):
        return {"error": _SELECTION_CONFLICT, "path": relative}

    pending_meta = None if workspace.full_access else _publish_pending_edit(
        workspace=workspace,
        relative=relative,
        path=path,
        original_text=original_bytes.decode("utf-8"),
        new_text=new_text_full,
        diff=diff,
        edits_applied=applied,
    )

    if review == "routine" and pending_meta is None:
        if not pending_edits.replace_file_bytes(path, original_bytes, expected=proposed_bytes):
            return {"error": "Review snapshot failed and the file changed again before rollback.", "path": relative}
        return {"error": "Could not save the review snapshot. Original file restored.", "path": relative}
    result: dict[str, Any] = {"status": "edited", **_write_result_path(workspace, relative, path)}
    if pending_meta is not None:
        # Ahead of the diff: a long result is truncated in the middle, and
        # the GUI needs the id for the card's Accept/Reject buttons.
        result["pending_edit_id"] = pending_meta
    result["edits_applied"] = applied
    result["diff"] = diff
    return result


def _replacement_lines(original: list[str], replacement: str, preceding: str) -> list[str]:
    """Keep corresponding line endings and the selection's final boundary."""
    endings = [line[len(line.rstrip("\r\n")):] for line in original]
    fallback = preceding[len(preceding.rstrip("\r\n")):] or "\n"
    default = next((ending for ending in endings if ending), fallback)
    lines = io.StringIO(replacement, newline="").readlines()
    for i, line in enumerate(lines):
        ending = endings[min(i, len(endings) - 1)] or default
        lines[i] = line.rstrip("\r\n") + (endings[-1] if i == len(lines) - 1 else ending)
    return lines


def _apply_line_edits(
    original_lines: list[str], edits: list[Any]
) -> tuple[list[str], int, str | None]:
    """Validate and apply line-based edits bottom-up.

    Returns (new_lines, num_edits_applied, error_message_or_None).
    """
    normalized: list[dict[str, Any]] = []
    for idx, raw in enumerate(edits):
        if not isinstance(raw, dict):
            return [], 0, f"edits[{idx}] must be an object"
        if "line" not in raw:
            return [], 0, f"edits[{idx}] missing required 'line'"
        try:
            line = int(raw["line"])
        except (TypeError, ValueError):
            return [], 0, f"edits[{idx}].line must be an integer"
        if line < 1 or line > len(original_lines) + 1:
            return [], 0, (
                f"edits[{idx}].line {line} out of range (file has "
                f"{len(original_lines)} lines)"
            )
        old_lines = raw.get("old_lines", [])
        new_lines = raw.get("new_lines", [])
        if not isinstance(old_lines, list) or not all(isinstance(s, str) for s in old_lines):
            return [], 0, f"edits[{idx}].old_lines must be a list of strings"
        if not isinstance(new_lines, list) or not all(isinstance(s, str) for s in new_lines):
            return [], 0, f"edits[{idx}].new_lines must be a list of strings"
        normalized.append({"line": line, "old_lines": old_lines, "new_lines": new_lines})

    ranges = sorted(
        ((e["line"], e["line"] + len(e["old_lines"])) for e in normalized),
        key=lambda r: r[0],
    )
    for (a_start, a_end), (b_start, _b_end) in zip(ranges, ranges[1:]):
        if b_start < a_end:
            return [], 0, (
                f"overlapping edits: lines [{a_start}, {a_end}) and [{b_start}, …)"
            )

    working = list(original_lines)
    for edit in sorted(normalized, key=lambda e: e["line"], reverse=True):
        line = edit["line"]
        old = edit["old_lines"]
        start = line - 1
        end = start + len(old)
        if end > len(working):
            return [], 0, (
                f"edit at line {line}: file has only {len(working)} lines, "
                f"cannot match {len(old)} lines"
            )
        actual = [working[i].rstrip("\r\n") for i in range(start, end)]
        if actual != old:
            return [], 0, (
                f"edit at line {line}: old_lines do not match. Expected:\n"
                + "\n".join(f"  {s!r}" for s in old)
                + "\nActual:\n"
                + "\n".join(f"  {s!r}" for s in actual)
            )
        replacement = [s + "\n" for s in edit["new_lines"]]
        working[start:end] = replacement

    return working, len(normalized), None


def _publish_pending_edit(
    *,
    workspace: Workspace,
    relative: str,
    path: Path | None = None,
    original_text: str,
    new_text: str,
    diff: str,
    edits_applied: int,
) -> str | None:
    """Write proposed edit snapshots so the GUI / a Cursor extension can show
    the diff and accept or reject it (see :mod:`codeagents.core.pending_edits`).

    Best-effort: any failure here is swallowed — we never block the actual
    file write. Returns the edit id on success, otherwise None.
    """
    try:
        pending_dir = pending_edits.pending_dir(workspace.root)
        if pending_dir.resolve() != pending_dir:
            return None
        pending_dir.mkdir(parents=True, exist_ok=True)
        edit_id = uuid.uuid4().hex[:16]
        proposed_path = pending_dir / f"{edit_id}.proposed"
        original_snapshot = pending_dir / f"{edit_id}.original"
        meta_path = pending_dir / f"{edit_id}.json"
        proposed_path.write_text(new_text, encoding="utf-8")
        original_snapshot.write_text(original_text, encoding="utf-8")
        # Relative paths resolve against the agent's cwd, not the root.
        target = path.resolve() if path is not None else (workspace.root / relative).resolve()
        try:
            rel = target.relative_to(workspace.root).as_posix()
        except ValueError:
            rel = relative
        meta = {
            "id": edit_id,
            "path": rel,
            "absolute_path": str(target),
            "original": str(original_snapshot),
            "proposed": str(proposed_path),
            "diff": diff,
            "edits_applied": edits_applied,
            "created_at": time.time(),
            "tool": "edit_file",
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        return None
    return edit_id


# ── Listing / glob ────────────────────────────────────────────────────


def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n //= 1024
    return f"{n:.1f}TB"


def _ls_entry(path: Path, root: Path, *, long: bool) -> str:
    rel = path.relative_to(root)
    marker = "/" if path.is_dir() else ""
    if not long:
        return f"{rel}{marker}"
    stat = path.stat()
    kind = "dir" if path.is_dir() else "file"
    return f"{kind}\t{_human(stat.st_size)}\t{rel}{marker}"


def glob_files(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    pattern = _require_str(args, "pattern")
    max_results = int(args.get("max_results", 100))
    skip = {".git", ".codeagents", "__pycache__", "node_modules", ".venv", "target"}
    matches: list[str] = []
    for p in sorted(workspace.root.glob(pattern)):
        if any(part in skip for part in p.parts):
            continue
        if p.is_file():
            matches.append(str(p.relative_to(workspace.root)))
        if len(matches) >= max_results:
            break
    return {"pattern": pattern, "matches": matches, "count": len(matches)}


# ── LSP diagnostics post-processor ────────────────────────────────────


def with_diagnostics(
    workspace: Workspace,
    lsp: Any | None,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Attach LSP ``diagnostics`` to a write-tool result, when possible.

    Degradation-friendly: any failure (no manager, no server for this
    extension, timeout, server crash) silently leaves the result alone.
    """
    if lsp is None or not isinstance(result, dict):
        return result
    if "error" in result or result.get("status") not in {"created", "overwritten", "edited", "noop"}:
        return result
    raw_path = result.get("resolved_path") or result.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return result
    try:
        path = workspace.resolve_inside(workspace.root / raw_path)
    except Exception:
        return result
    try:
        diags = lsp.diagnostics(path)
    except Exception:
        return result
    if diags:
        result["diagnostics"] = diags
    return result
