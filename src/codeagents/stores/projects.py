"""Projects: named working directories that group chats (Sessions API v2).

All projects live in one small JSON document next to the chat library::

    <default_chats_dir().parent>/projects.json
    {"version": 1, "projects": [{"id", "name", "root", "created_at", "updated_at"}, …]}

The file is rewritten whole on every change (write-then-rename) under a
process-wide lock, and re-read on every call so several store instances —
the HTTP handler, agent tools, tests — always agree.

A chat links to its project through ``chat.meta.project_id`` (and keeps the
project root in ``chat.meta.workspace``); this store never touches chats.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import secrets
import tempfile
import threading
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from typing import Any

from codeagents.core.text import transliterate
from codeagents.stores.chat import default_chats_dir

_FILE_VERSION = 1
_NAME_MAX = 120

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    key = str(path)
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = _LOCKS[key] = threading.Lock()
        return lock


def default_projects_path() -> Path:
    """``projects.json`` beside the chat library (honours ``CODEAGENTS_CHATS_DIR``)."""
    return default_chats_dir().parent / "projects.json"


class ProjectNotFoundError(LookupError):
    """Raised when a project id is unknown."""

    def __str__(self) -> str:
        return "project_not_found"


@dataclass(frozen=True)
class Project:
    id: str
    name: str
    root: str
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Project":
        return cls(
            id=str(raw["id"]),
            name=str(raw.get("name") or ""),
            root=str(raw["root"]),
            created_at=str(raw.get("created_at") or ""),
            updated_at=str(raw.get("updated_at") or raw.get("created_at") or ""),
        )


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _resolve_root(root: str | Path) -> Path:
    """Expand ``~``, require an absolute path and make sure it is a directory.

    A missing directory is created when its parent exists, so "new project
    in ~/code/foo" works from the GUI without a separate mkdir step.
    """
    if not isinstance(root, (str, Path)) or not str(root).strip():
        raise ValueError("root must be a non-empty path")
    path = Path(str(root).strip()).expanduser()
    if not path.is_absolute():
        raise ValueError(f"root must be an absolute path: {root}")
    path = path.resolve()
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"root is not a directory: {path}")
        return path
    if not path.parent.is_dir():
        raise ValueError(f"parent directory does not exist: {path.parent}")
    path.mkdir()
    return path


def _clean_name(name: Any, fallback: str) -> str:
    if name is None:
        return fallback
    if not isinstance(name, str):
        raise ValueError("name must be a string")
    cleaned = " ".join(name.split())[:_NAME_MAX]
    return cleaned or fallback


class ProjectStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or default_projects_path()).expanduser().resolve()
        self._lock = _lock_for(self.path)

    @classmethod
    def global_default(cls) -> "ProjectStore":
        return cls(default_projects_path())

    # ── queries ───────────────────────────────────────────────────────

    def list(self) -> list[Project]:
        """All projects, newest first."""
        with self._lock:
            projects = self._read()
        return sorted(projects, key=lambda p: p.created_at, reverse=True)

    def find(self, project_id: str) -> Project | None:
        with self._lock:
            return next((p for p in self._read() if p.id == project_id), None)

    def get(self, project_id: str) -> Project:
        project = self.find(project_id)
        if project is None:
            raise ProjectNotFoundError(project_id)
        return project

    def find_by_root(self, root: str | Path) -> Project | None:
        target = str(Path(root).expanduser().resolve())
        with self._lock:
            return next((p for p in self._read() if p.root == target), None)

    # ── mutations ─────────────────────────────────────────────────────

    def create(self, root: str | Path, name: str | None = None) -> Project:
        """Create a project for ``root``; idempotent per resolved root.

        Calling it again for the same directory returns the existing project
        unchanged (the ``name`` argument is ignored then — use :meth:`rename`).
        """
        resolved = _resolve_root(root)
        with self._lock:
            projects = self._read()
            for project in projects:
                if project.root == str(resolved):
                    return project
            existing_ids = {p.id for p in projects}
            project_id = _new_id(existing_ids)
            now = _now()
            project = Project(
                id=project_id,
                name=_clean_name(name, resolved.name or str(resolved)),
                root=str(resolved),
                created_at=now,
                updated_at=now,
            )
            self._write([*projects, project])
            return project

    def create_workspace(self, name: str | None = None, *, named: bool = False) -> Project:
        """Allocate a new project folder or an anonymous standalone chat folder."""
        parent = Path.home() / "Documents" / "CodeAgents"
        if named:
            name = _clean_name(name, "")
            if not name:
                raise ValueError("A project name is required")
            latin = transliterate(unicodedata.normalize("NFKC", name))
            latin = "".join(c for c in unicodedata.normalize("NFKD", latin) if not unicodedata.combining(c))
            stem = re.sub(r"[^a-z0-9._+\-]+", "-", latin).strip(".-_")[:120] or "project"
        try:
            parent.mkdir(parents=True, exist_ok=True)
            if named:
                registered = {project.root for project in self.list()}
                for n in count(1):
                    root = parent / (stem if n == 1 else f"{stem}-{n}")
                    if str(root) in registered:
                        continue
                    try:
                        root.mkdir()
                    except FileExistsError:
                        continue
                    break
            else:
                root = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("chat-%Y-%m-%d-"), dir=parent))
        except OSError as exc:
            raise ValueError(f"Could not create a working folder in {parent}: {exc.strerror}") from exc
        try:
            return self.create(root, name)
        except Exception:
            root.rmdir()
            raise

    def rename(self, project_id: str, name: str) -> Project:
        with self._lock:
            projects = self._read()
            for i, project in enumerate(projects):
                if project.id == project_id:
                    cleaned = _clean_name(name, "")
                    if not cleaned:
                        raise ValueError("name must not be empty")
                    updated = replace(project, name=cleaned, updated_at=_now())
                    projects[i] = updated
                    self._write(projects)
                    return updated
        raise ProjectNotFoundError(project_id)

    def delete(self, project_id: str) -> bool:
        with self._lock:
            projects = self._read()
            kept = [p for p in projects if p.id != project_id]
            if len(kept) == len(projects):
                return False
            self._write(kept)
            return True

    # ── file I/O (caller holds the lock) ──────────────────────────────

    def _read(self) -> list[Project]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Never overwrite a file we can't parse: park it next to the
            # original so a hand-edit typo doesn't silently lose projects.
            backup = self.path.with_name(
                f"{self.path.name}.corrupt-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"
            )
            try:
                os.replace(self.path, backup)
            except OSError:
                pass
            return []
        items = raw.get("projects", []) if isinstance(raw, dict) else []
        out: list[Project] = []
        for item in items:
            try:
                out.append(Project.from_dict(item))
            except (KeyError, TypeError):
                continue
        return out

    def _write(self, projects: list[Project]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps(
            {"version": _FILE_VERSION, "projects": [p.to_dict() for p in projects]},
            ensure_ascii=False,
            indent=2,
        )
        tmp = self.path.with_name(f".{self.path.name}.{secrets.token_hex(4)}.tmp")
        try:
            tmp.write_text(body, encoding="utf-8")
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)


def _new_id(taken: set[str]) -> str:
    while True:
        candidate = f"p_{secrets.token_hex(5)}"
        if candidate not in taken:
            return candidate


__all__ = [
    "Project",
    "ProjectNotFoundError",
    "ProjectStore",
    "default_projects_path",
]
