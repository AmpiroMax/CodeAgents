"""Review of the agent's file edits: accept, reject (revert) and tell the agent.

``edit_file`` applies every edit right away and leaves a snapshot in
``<workspace>/.codeagents/pending_edits/``:

* ``<id>.json`` — metadata (``path`` relative to the workspace root, the
  unified diff, ``created_at``);
* ``<id>.original`` / ``<id>.proposed`` — the file before / after the edit.

A decision — from the GUI (``POST /chats/{id}/edits/{edit_id}/accept|reject``)
or from the ``codeagents-diff`` VS Code extension — removes that triple and
drops an ``<id>.accepted`` / ``<id>.rejected`` marker. The agent reads (and
clears) the markers on its next turn (:func:`decisions_note`), so it learns
that a change was undone instead of assuming it is still there.
``decisions.jsonl`` keeps a short history so the GUI can show the outcome of
older cards. Old entries are pruned (:func:`prune`).

Reject restores ``<id>.original`` only while the file still holds exactly
``<id>.proposed``; if anything changed it since (a later edit, a command, the
user) the revert is refused with the reason (:class:`EditConflict`).
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PENDING_DIR = Path(".codeagents") / "pending_edits"
DECISIONS_LOG = "decisions.jsonl"
DECISIONS = ("accepted", "rejected")
# Pending snapshots older than this are dropped (the edit simply stays).
MAX_AGE_SECONDS = 7 * 24 * 3600
# At most this many undecided edits are kept per workspace (newest win).
MAX_PENDING = 200
MAX_LOG_LINES = 500
# Orphaned halves of a snapshot (no .json) are removed after this long.
_ORPHAN_GRACE_SECONDS = 120

_EDIT_ID_RE = re.compile(r"^[0-9a-f]{8,32}$")
_LOCK = threading.Lock()


class EditNotFound(LookupError):
    """No pending edit with this id (decided long ago, pruned, or never existed)."""


class EditConflict(RuntimeError):
    """The edit can't be reverted safely; the message says why."""


def pending_dir(root: Path) -> Path:
    return Path(root) / PENDING_DIR


def validate_edit_id(edit_id: str) -> str:
    if not isinstance(edit_id, str) or not _EDIT_ID_RE.match(edit_id):
        raise ValueError("invalid edit id")
    return edit_id


# ── reading ──────────────────────────────────────────────────────────────


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _pending_metas(directory: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not directory.is_dir():
        return out
    for meta_path in directory.glob("*.json"):
        meta = _read_json(meta_path)
        if meta and meta.get("id") == meta_path.stem:
            out[meta_path.stem] = meta
    return out


def _markers(directory: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not directory.is_dir():
        return out
    for decision in DECISIONS:
        for marker in directory.glob(f"*.{decision}"):
            data = _read_json(marker) or {}
            out[marker.stem] = {
                "id": marker.stem,
                "path": data.get("path") or "",
                "decision": decision,
                "decided_at": data.get("decided_at") or _mtime(marker),
                "source": data.get("source") or "extension",
            }
    return out


def _log_entries(directory: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    try:
        lines = (directory / DECISIONS_LOG).read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            out[row["id"]] = row
    return out


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _summary(meta: dict[str, Any]) -> dict[str, Any]:
    diff = str(meta.get("diff") or "")
    lines = diff.splitlines()
    return {
        "added": sum(1 for line in lines if line.startswith("+") and not line.startswith("+++")),
        "removed": sum(1 for line in lines if line.startswith("-") and not line.startswith("---")),
    }


def list_edits(root: Path, ids: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """``{id: {status, path, ...}}`` for ``ids`` (all known edits when ``None``).

    ``status``: ``pending`` | ``accepted`` | ``rejected`` | ``unknown``.
    """
    directory = pending_dir(root)
    pending = _pending_metas(directory)
    decided = {**_log_entries(directory), **_markers(directory)}
    wanted = ids if ids is not None else sorted({*pending, *decided})
    out: dict[str, dict[str, Any]] = {}
    for edit_id in wanted:
        if edit_id in decided:
            row = decided[edit_id]
            out[edit_id] = {
                "id": edit_id,
                "status": row.get("decision"),
                "path": row.get("path") or "",
                "decided_at": row.get("decided_at"),
            }
        elif edit_id in pending:
            meta = pending[edit_id]
            out[edit_id] = {
                "id": edit_id,
                "status": "pending",
                "path": meta.get("path") or "",
                "created_at": meta.get("created_at"),
                **_summary(meta),
            }
        else:
            out[edit_id] = {"id": edit_id, "status": "unknown"}
    return out


# ── deciding ─────────────────────────────────────────────────────────────


def _target(root: Path, meta: dict[str, Any]) -> Path:
    """The edited file, never outside the workspace."""
    base = Path(root).resolve()
    for raw in (meta.get("absolute_path"), meta.get("path")):
        if not isinstance(raw, str) or not raw:
            continue
        candidate = Path(raw)
        candidate = (candidate if candidate.is_absolute() else base / candidate).resolve()
        try:
            candidate.relative_to(base)
        except ValueError:
            continue
        return candidate
    raise EditConflict("The edit's file is outside the workspace; nothing was changed.")


def _open_parent_inside(path: Path, root: Path) -> int:
    """Open/create each parent relative to its pinned directory without following links."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parts = path.parent.relative_to(root).parts
    fd = os.open(root, flags)
    try:
        for part in parts:
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                try:
                    os.mkdir(part, dir_fd=fd)
                except FileExistsError:
                    pass  # Another creator won. Check the actual entry with O_NOFOLLOW.
                child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def write_lock(path: Path, *, create_inside: Path | None = None) -> Iterator[int]:
    """Serialize filesystem tools and rollback across processes, even after a rename."""
    # The parent inode survives replacement of the file and is the same
    # for agents accessing it through overlapping workspace roots.
    fd = (_open_parent_inside(path, create_inside) if create_inside is not None
          else os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def replace_file_bytes(path: Path, content: bytes, *, expected: bytes | None = None) -> bool:
    """Atomically replace under write_lock. Return False for a changed preimage."""
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            tmp = Path(handle.name)
            handle.write(content)
        shutil.copymode(path, tmp)
        if expected is not None and path.read_bytes() != expected:
            return False
        os.replace(tmp, path)
        return True
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _remove_snapshot(directory: Path, edit_id: str) -> None:
    for suffix in (".json", ".original", ".proposed"):
        try:
            (directory / f"{edit_id}{suffix}").unlink()
        except OSError:
            pass


def _append_log(directory: Path, row: dict[str, Any]) -> None:
    with (directory / DECISIONS_LOG).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def decide(root: Path, edit_id: str, decision: str) -> dict[str, Any]:
    """Accept or reject (revert) one edit. Returns its new status row.

    Raises :class:`EditNotFound` / :class:`EditConflict` (nothing changed).
    """
    validate_edit_id(edit_id)
    if decision not in ("accept", "reject"):
        raise ValueError("decision must be 'accept' or 'reject'")
    directory = pending_dir(root)
    with _LOCK:
        meta = _read_json(directory / f"{edit_id}.json")
        if meta is None:
            known = list_edits(root, [edit_id])[edit_id]
            if known["status"] in DECISIONS:
                raise EditConflict(f"This edit was already {known['status']}.")
            raise EditNotFound(edit_id)
        rel = str(meta.get("path") or "")
        if decision == "reject":
            _revert(root, directory, edit_id, meta)
        status = "accepted" if decision == "accept" else "rejected"
        row = {
            "id": edit_id,
            "path": rel,
            "decision": status,
            "decided_at": time.time(),
            "source": "gui",
        }
        marker = directory / f"{edit_id}.{status}"
        marker.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        _append_log(directory, row)
        _remove_snapshot(directory, edit_id)
    return {"id": edit_id, "status": status, "path": rel, "decided_at": row["decided_at"]}


def _revert(root: Path, directory: Path, edit_id: str, meta: dict[str, Any]) -> None:
    rel = str(meta.get("path") or "the file")
    target = _target(root, meta)
    try:
        original = (directory / f"{edit_id}.original").read_bytes()
        proposed = (directory / f"{edit_id}.proposed").read_bytes()
    except OSError as exc:
        raise EditConflict(f"The snapshot of this edit is incomplete ({exc}); nothing was changed.") from exc
    try:
        with write_lock(target):
            if replace_file_bytes(target, original, expected=proposed):
                return
    except FileNotFoundError as exc:
        raise EditConflict(
            f"{rel} was deleted after this edit, so there is nothing to revert."
        ) from exc
    except OSError as exc:
        raise EditConflict(f"Can't restore {rel} ({exc}); nothing was changed.") from exc
    later = [
        other
        for other_id, other in _pending_metas(directory).items()
        if other_id != edit_id
        and other.get("path") == meta.get("path")
        and float(other.get("created_at") or 0) > float(meta.get("created_at") or 0)
    ]
    if later:
        raise EditConflict(
            f"{rel} was edited again after this change ({len(later)} later edit"
            f"{'s' if len(later) > 1 else ''} still pending). Reject the later edits "
            "first, newest first, then this one."
        )
    raise EditConflict(
        f"{rel} changed after this edit (by a command, another tool or by hand), so "
        "reverting it would throw those changes away. Nothing was changed; revert it "
        "by hand or ask the agent to undo it."
    )


# ── telling the agent ────────────────────────────────────────────────────


def consume_decisions(root: Path) -> list[dict[str, Any]]:
    """Decisions the agent hasn't been told about yet (clears them)."""
    directory = pending_dir(root)
    if not directory.is_dir():
        return []
    with _LOCK:
        markers = _markers(directory)
        if not markers:
            return []
        logged = _log_entries(directory)
        out = []
        for edit_id, row in sorted(markers.items(), key=lambda kv: kv[1]["decided_at"] or 0):
            if edit_id not in logged:
                # The VS Code extension decided: keep the outcome for the GUI.
                try:
                    _append_log(directory, row)
                except OSError:
                    pass
            try:
                (directory / f"{edit_id}.{row['decision']}").unlink()
            except OSError:
                pass
            out.append(row)
        return out


def decisions_note(root: Path) -> str:
    """One-time note for the agent's next request ("" when nothing changed)."""
    try:
        rows = consume_decisions(root)
    except Exception:
        return ""
    if not rows:
        return ""
    lines = ["The user reviewed your file edits since the last message:"]
    for row in rows:
        path = row.get("path") or "a file"
        if row["decision"] == "rejected":
            lines.append(
                f"- REJECTED and reverted: {path} is back to its content before that edit. "
                "Don't redo it unless the user asks; re-read the file before editing it again."
            )
        else:
            lines.append(f"- accepted: {path}")
    return "\n".join(lines)


# ── housekeeping ─────────────────────────────────────────────────────────


def prune(root: Path, *, now: float | None = None) -> int:
    """Drop stale snapshots, markers and log lines. Returns removed edit count."""
    directory = pending_dir(root)
    if not directory.is_dir():
        return 0
    now = time.time() if now is None else now
    removed = 0
    with _LOCK:
        metas = _pending_metas(directory)
        by_age = sorted(
            metas.items(), key=lambda kv: float(kv[1].get("created_at") or 0), reverse=True
        )
        for index, (edit_id, meta) in enumerate(by_age):
            created = float(meta.get("created_at") or 0) or _mtime(directory / f"{edit_id}.json")
            if index >= MAX_PENDING or now - created > MAX_AGE_SECONDS:
                _remove_snapshot(directory, edit_id)
                removed += 1
        for path in directory.iterdir():
            suffix = path.suffix
            if suffix in (".original", ".proposed"):
                if path.stem not in metas and now - _mtime(path) > _ORPHAN_GRACE_SECONDS:
                    _unlink(path)
            elif suffix in (".accepted", ".rejected"):
                if now - _mtime(path) > MAX_AGE_SECONDS:
                    _unlink(path)
            elif path.name.endswith(".tmp") and now - _mtime(path) > _ORPHAN_GRACE_SECONDS:
                _unlink(path)
        log = directory / DECISIONS_LOG
        try:
            lines = log.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        if len(lines) > MAX_LOG_LINES:
            log.write_text("\n".join(lines[-MAX_LOG_LINES:]) + "\n", encoding="utf-8")
    return removed


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


__all__ = [
    "DECISIONS",
    "EditConflict",
    "EditNotFound",
    "PENDING_DIR",
    "consume_decisions",
    "decide",
    "decisions_note",
    "list_edits",
    "pending_dir",
    "prune",
    "replace_file_bytes",
    "validate_edit_id",
    "write_lock",
]
