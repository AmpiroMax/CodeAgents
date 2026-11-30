from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List

from codeagents.core.permissions import LivePermissions, PermissionLevel


class WorkspaceError(ValueError):
    pass


@dataclass
class Workspace:
    """Mutable workspace handle.

    `root` is the trust boundary for write operations. `cwd` is the agent's
    current working directory and may move freely (including outside `root`).
    When `cwd` is outside `root`, the workspace is in implicit read-only mode:
    write tools refuse because their resolved paths fall outside `root`.
    A user grant of full access lifts the write boundary for its run.
    """

    root: Path
    cwd: Path = field(default=None)  # type: ignore[assignment]
    on_root_change: List[Callable[["Workspace"], None]] = field(default_factory=list)
    # Active chat id (mutated per-turn by AgentCore). Plan tools read this to
    # scope writes to ``<chats_dir>/<chat_id>/plans/``. Empty string means
    # "no chat context yet" — plans then land in the orphan bucket.
    chat_id: str = ""
    # Model profile of the active chat turn (set per turn by AgentCore). Tools
    # that make their own LLM sub-calls (research) use it so they run on the
    # chat's model instead of loading — and swapping in — another one.
    chat_model: Any = None
    chat_store_root: Path | None = field(default=None, init=False)
    _permission_level: PermissionLevel = field(default="default", init=False)
    live_permissions: LivePermissions | None = field(default=None, init=False, repr=False)

    @property
    def permission_level(self) -> PermissionLevel:
        return self.live_permissions.level if self.live_permissions else self._permission_level

    @permission_level.setter
    def permission_level(self, value: PermissionLevel) -> None:
        self._permission_level = value

    @property
    def full_access(self) -> bool:
        return self.permission_level == "full_access"

    @full_access.setter
    def full_access(self, enabled: bool) -> None:
        self.permission_level = "full_access" if enabled else "default"

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        if self.cwd is None:
            self.cwd = self.root
        else:
            self.cwd = Path(self.cwd).resolve()

    @classmethod
    def from_path(cls, path: Path | str) -> "Workspace":
        root = Path(path).resolve()
        if not root.exists():
            raise WorkspaceError(f"Workspace does not exist: {root}")
        if not root.is_dir():
            raise WorkspaceError(f"Workspace is not a directory: {root}")
        return cls(root=root, cwd=root)

    def is_inside_root(self, path: Path | str | None = None) -> bool:
        candidate = Path(path).resolve() if path is not None else self.cwd
        try:
            candidate.relative_to(self.root)
            return True
        except ValueError:
            return False

    @property
    def read_only(self) -> bool:
        """Whether the working directory falls outside the run’s write boundary."""
        return not self.full_access and not self.is_inside_root(self.cwd)

    def resolve_for_read(self, path: Path | str) -> Path:
        """Resolve a path for read operations.

        Relative paths resolve against `cwd`. Absolute paths are accepted as-is.
        No boundary check — read tools may peek anywhere on disk.
        """
        raw = Path(path)
        candidate = raw if raw.is_absolute() else (self.cwd / raw)
        return candidate.resolve()

    def resolve_inside(self, path: Path | str) -> Path:
        """Resolve a path that must stay inside `root` (for write/safe tools).

        Relative paths resolve against `cwd`. Raises WorkspaceError if the
        result escapes `root`.
        """
        raw = Path(path)
        candidate = raw if raw.is_absolute() else (self.cwd / raw)
        candidate = candidate.resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise WorkspaceError(
                f"Path escapes workspace: {candidate}. Current directory: {self.cwd}. "
                f"Use a path inside the workspace root: {self.root}."
            ) from exc
        return candidate

    # Agent file tools must never write here: `.codeagents/` holds the
    # approvals store (a model could grant itself shell access) and `.git/`
    # hooks run code on the user's next git command.
    PROTECTED_DIRS = frozenset({".codeagents", ".git"})

    def resolve_writable(self, path: Path | str) -> Path:
        """Like :meth:`resolve_inside`, but refuses protected directories.

        The check is case-insensitive because macOS file systems are.
        """
        candidate = self.resolve_for_read(path) if self.full_access else self.resolve_inside(path)
        rel_parts = candidate.parts if self.full_access else candidate.relative_to(self.root).parts
        if any(part.casefold() in self.PROTECTED_DIRS for part in rel_parts):
            raise WorkspaceError(
                f"Refusing to modify protected path (CodeAgents internal state or git metadata): {path}"
            )
        return candidate

    def display_path(self, path: Path) -> str:
        """Render a path relative to root when possible, else absolute."""
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)

    def display_cwd(self) -> str:
        """The cwd for messages: relative to root (``.`` at root), else absolute."""
        return self.display_path(self.cwd) or "."

    def from_cwd(self, path: Path) -> str:
        """``path`` as a tool argument would name it from the cwd."""
        return os.path.relpath(path, self.cwd)

    def missing_path_hint(
        self, path: Path | str, *, exists: Callable[[Path], bool] = Path.exists
    ) -> tuple[str, Path | None]:
        """For a ``path`` that is not there: ``(hint, alternative)``.

        Relative paths start at the cwd, so after ``cd app`` the model's
        ``app/main.js`` means ``app/app/main.js``. The alternative is the
        one existing path the same text names from the workspace root or the
        cwd's parent (None if neither or both); the hint names the cwd and,
        if there is one, the alternative as written from the cwd.
        """
        raw = Path(path)
        found: list[Path] = []
        if not raw.is_absolute():
            missing = (self.cwd / raw).resolve()
            for base in (self.root, self.cwd.parent):
                candidate = (base / raw).resolve()
                if candidate != missing and candidate not in found and exists(candidate):
                    found.append(candidate)
        alternative = found[0] if len(found) == 1 else None
        hint = f"cwd: {self.display_cwd()}"
        if alternative is not None:
            hint += f"; did you mean {self.from_cwd(alternative)}?"
        return hint, alternative

    def change_cwd(self, path: Path | str) -> Path:
        """Move the current working directory anywhere on disk.

        Existence and directory checks are enforced. Returns the resolved cwd.
        """
        target = self.resolve_for_read(path)
        if not target.exists():
            raise WorkspaceError(f"Directory not found: {path}")
        if not target.is_dir():
            raise WorkspaceError(f"Not a directory: {path}")
        self.cwd = target
        return target

    def change_root(self, path: Path | str) -> Path:
        """Switch the workspace root. Creates `.codeagents/` skeleton.

        cwd is reset to the new root. Existing tool registrations keep working
        because they captured the same `Workspace` instance by reference.
        """
        target = Path(path).expanduser().resolve()
        if target.exists() and not target.is_dir():
            raise WorkspaceError(f"Not a directory: {path}")
        target.mkdir(parents=True, exist_ok=True)
        (target / ".codeagents").mkdir(parents=True, exist_ok=True)
        self.root = target
        self.cwd = target
        for callback in list(self.on_root_change):
            try:
                callback(self)
            except Exception:
                continue
        return target
