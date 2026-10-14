"""Filesystem-flavoured native tools.

Read/write/edit/remove files, directory listing, glob, grep (with rg
fallback to a pure-python search), and the LSP-diagnostics post-processor
that ``write_file``/``edit_file`` use.
"""

from __future__ import annotations

import difflib
import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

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


def read_file(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    relative = _require_str(args, "path")
    path = workspace.resolve_for_read(relative)
    note = ""
    if not path.exists():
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
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    total = len(lines)
    selected = lines[max(offset - 1, 0) : max(offset - 1, 0) + limit]
    numbered = "\n".join(f"{index + offset}|{line}" for index, line in enumerate(selected))
    result: dict[str, Any] = {"path": workspace.display_path(path)}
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
    try:
        rel_path = path.relative_to(workspace.root)
    except ValueError:
        return {"error": f"Path escapes workspace: {relative}"}
    if rel_path.parts and rel_path.parts[0] == ".codeagents":
        return {"error": "Refusing to remove CodeAgents internal state"}
    if not path.exists():
        if force:
            return {"status": "missing", "path": str(rel_path)}
        return _not_found(workspace, relative)
    # Never delete for good: the Trash (or .codeagents/trash) keeps it.
    is_dir = path.is_dir() and not path.is_symlink()
    if is_dir and not recursive:
        return {"error": f"Is a directory: {relative}. Pass recursive=true to remove directories."}
    try:
        moved_to = move_to_trash(path, workspace_root=workspace.root)
    except OSError as exc:
        return {"error": f"Could not move {relative} to the Trash: {exc}"}
    return {
        "status": "removed",
        "path": str(rel_path),
        "kind": "directory" if is_dir else "file",
        "recursive": is_dir,
        "moved_to": moved_to,
    }


def write_file(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    relative = _require_str(args, "path")
    content = _require_str(args, "content")
    path = workspace.resolve_writable(relative)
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
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    path.write_text(content, encoding="utf-8")
    result: dict[str, Any] = {
        "status": "overwritten" if existed else "created",
        "path": relative,
        "bytes": len(content.encode("utf-8")),
    }
    if warning:
        result["warning"] = warning
    return result


def edit_file(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    """Edit a file with either a list of line-based edits or a legacy
    old_text/new_text substitution. Writes atomically and returns a unified
    diff so callers can preview the change.
    """
    relative = _require_str(args, "path")
    path = workspace.resolve_writable(relative)
    if not path.exists():
        return _not_found(workspace, relative, "File")

    original_text = path.read_text(encoding="utf-8")
    original_lines = original_text.splitlines(keepends=True)

    edits = args.get("edits")
    if isinstance(edits, list) and edits:
        new_lines, applied, error = _apply_line_edits(original_lines, edits)
        if error is not None:
            return {"error": error, "path": relative}
    elif "old_text" in args:
        old_text = _require_str(args, "old_text")
        new_text = args.get("new_text", "")
        if not isinstance(new_text, str):
            raise ValueError("new_text must be a string")
        count = original_text.count(old_text)
        if count == 0:
            return {"error": "old_text not found in file", "path": relative}
        if count > 1:
            return {
                "error": f"old_text matches {count} locations — provide more context",
                "path": relative,
            }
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
            "path": relative,
            "edits_applied": applied,
            "diff": "",
        }

    diff = "".join(
        difflib.unified_diff(
            original_lines,
            new_lines,
            fromfile=f"a/{relative}",
            tofile=f"b/{relative}",
            n=3,
        )
    )

    pending_meta = _publish_pending_edit(
        workspace=workspace,
        relative=relative,
        path=path,
        original_text=original_text,
        new_text=new_text_full,
        diff=diff,
        edits_applied=applied,
    )

    tmp = path.with_suffix(path.suffix + f".codeagents-{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(new_text_full, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise

    result: dict[str, Any] = {"status": "edited", "path": relative}
    if pending_meta is not None:
        # Ahead of the diff: a long result is truncated in the middle, and
        # the GUI needs the id for the card's Accept/Reject buttons.
        result["pending_edit_id"] = pending_meta
    result["edits_applied"] = applied
    result["diff"] = diff
    return result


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
        pending_dir = workspace.root / ".codeagents" / "pending_edits"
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
    try:
        from codeagents.core.pending_edits import prune

        prune(workspace.root)
    except Exception:
        pass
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
    args: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Attach LSP ``diagnostics`` to a write-tool result, when possible.

    Degradation-friendly: any failure (no manager, no server for this
    extension, timeout, server crash) silently leaves the result alone.
    """
    if lsp is None or not isinstance(result, dict):
        return result
    if "error" in result:
        return result
    raw_path = args.get("path") if isinstance(args, dict) else None
    if not isinstance(raw_path, str) or not raw_path.strip():
        return result
    try:
        path = workspace.resolve_inside(raw_path.strip())
    except Exception:
        return result
    try:
        diags = lsp.diagnostics(path)
    except Exception:
        return result
    if diags:
        result["diagnostics"] = diags
    return result
