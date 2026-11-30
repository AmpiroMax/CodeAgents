from __future__ import annotations

import json
import os
import re
import threading
from tempfile import TemporaryDirectory
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from codeagents import __version__ as CODEAGENTS_VERSION
from codeagents.core.modes import normalize_mode
from codeagents.core.schemas import AssistantMessage, Chat, TextContent
from codeagents.platform.fileio import replace_text
from codeagents.stores._files import iter_jsonl, path_locks, read_json

_GLOBAL_DIR = Path.home() / ".codeagents"
_GLOBAL_REGISTRY = Path(os.environ.get("CODEAGENTS_CHAT_REGISTRY_PATH") or _GLOBAL_DIR / "chat_registry.jsonl").expanduser()


# The chat library shared by every client (TUI / GUI / SDK) lives in the
# repo's ``.codeagents/chats`` (an editable install runs from the repo), so
# the user can inspect the ``.json`` files directly. The
# ``CODEAGENTS_CHATS_DIR`` env var still overrides this for tests and
# one-off setups.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHATS_DIR = PROJECT_ROOT / ".codeagents" / "chats"


def default_chats_dir() -> Path:
    """Resolve the canonical place where chats live.

    1. ``CODEAGENTS_CHATS_DIR`` env var (absolute or ``~`` accepted) — escape
       hatch for tests and special setups.
    2. :data:`DEFAULT_CHATS_DIR` — ``<repo>/.codeagents/chats``, so TUI, GUI
       and the SDK all see the same library.
    """

    raw = os.environ.get("CODEAGENTS_CHATS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return DEFAULT_CHATS_DIR.resolve()


# Chat ids become directory names under the chats root, so anything outside
# this alphabet (``..``, ``/``, ``%2F``…) could escape it. Ids we mint are
# 24 hex chars; the wider set keeps hand-made/legacy ids working.
_CHAT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class InvalidChatIdError(ValueError):
    """Raised for a chat id that is not a safe single path component."""


class ChatNotFoundError(FileNotFoundError):
    """Raised by :meth:`ChatStore.load` when the chat does not exist."""

    def __str__(self) -> str:  # stable, path-free message for API errors
        return "chat_not_found"


def validate_chat_id(chat_id: Any) -> str:
    """Return ``chat_id`` if it is a safe id, else raise :class:`InvalidChatIdError`."""
    if not isinstance(chat_id, str) or not _CHAT_ID_RE.fullmatch(chat_id):
        raise InvalidChatIdError(f"Invalid chat id: {chat_id!r}")
    return chat_id


# One re-entrant lock per chat file, shared by every ChatStore instance in
# the process (the HTTP server, background runs and agent tools each build
# their own store over the same directory). Read-modify-write sequences —
# run persistence, inbox delivery, renames — take it so none of them can
# silently drop another's change.
_lock_for = path_locks(threading.RLock)


def _stored_meta(raw: dict[str, Any]) -> dict[str, Any]:
    meta = raw.get("meta") or {}
    if "mode" in meta:
        return {**meta, "mode": normalize_mode(meta["mode"], fallback="agent")}
    return meta


class ChatSummary(BaseModel):
    id: str
    title: str
    path: str
    updated_at: str
    message_count: int
    workspace: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)


class ChatStore:
    """File-backed chat library.

    By default chats live in a single global directory (see
    :func:`default_chats_dir`) so the same history is visible from every
    workspace and every client (TUI / GUI). The ``workspace`` argument is kept
    for back-compat — callers can still pin a chat library to a specific
    directory if they want — but new code should prefer
    :meth:`ChatStore.global_default`.
    """

    def __init__(self, workspace: Path | None = None, *, root: Path | None = None) -> None:
        if root is not None:
            self.root = Path(root).expanduser().resolve()
            self.workspace = self.root.parent
        elif workspace is not None:
            self.workspace = Path(workspace).resolve()
            self.root = self.workspace / ".codeagents" / "chats"
        else:
            self.root = default_chats_dir()
            self.workspace = self.root.parent
        self.root.mkdir(parents=True, exist_ok=True)
        self._summaries: dict[tuple, bytes] = {}

    @classmethod
    def global_default(cls) -> "ChatStore":
        """Return a store rooted at :func:`default_chats_dir`."""
        return cls(root=default_chats_dir())

    def create(self, *, title: str = "New chat", meta: dict[str, Any] | None = None) -> Chat:
        import uuid
        unique_title = self._unique_title(title)
        merged_meta: dict[str, Any] = {
            "title": unique_title,
            "codeagents_version": CODEAGENTS_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
            **(meta or {}),
        }
        chat = Chat(
            id=uuid.uuid4().hex[:24],
            messages=[],
            meta=merged_meta,
        )
        path = self.save(chat)
        _register_global(
            chat_id=chat.id,
            title=unique_title,
            workspace=str(self.workspace),
            path=str(path),
            message_count=0,
            event="created",
        )
        return chat

    def _unique_title(self, title: str) -> str:
        """Append _2, _3, … if a chat with the same title already exists."""
        existing = {(s.title or "").strip() for s in self.list()}
        if title.strip() not in existing:
            return title
        i = 2
        while f"{title}_{i}" in existing:
            i += 1
        return f"{title}_{i}"

    def save(self, chat: Chat) -> Path:
        payload = chat.model_dump(mode="json", exclude_none=True)
        now = datetime.now(UTC).isoformat()
        payload["updated_at"] = now
        # Always stamp the build that last touched this chat so old clients
        # don't silently mishandle new fields and so users can see in the file
        # which version produced/updated it.
        meta_payload = payload.setdefault("meta", {})
        if isinstance(meta_payload, dict):
            meta_payload.setdefault("codeagents_version", CODEAGENTS_VERSION)
            meta_payload["last_codeagents_version"] = CODEAGENTS_VERSION
        body = json.dumps(payload, ensure_ascii=False, indent=2)
        with self.lock(chat.id):
            path = self._path(chat.id, create=True)
            # Write-then-rename: chats are re-saved every ~1.5 s during a run
            # while other threads list/load them, so a reader must never see
            # a half-written file.
            replace_text(path, body)
        meta = chat.meta or {}
        _register_global(
            chat_id=chat.id,
            title=meta.get("title", ""),
            workspace=str(self.workspace),
            path=str(path),
            message_count=len(chat.messages),
            event="updated",
        )
        return path

    def load(self, chat_id: str) -> Chat:
        path = self._path(chat_id)
        try:
            raw = read_json(path)
        except FileNotFoundError as exc:
            raise ChatNotFoundError(chat_id) from exc
        raw["meta"] = _stored_meta(raw)
        return Chat.model_validate(raw)

    def exists(self, chat_id: str) -> bool:
        return self._path(chat_id).is_file()

    def lock(self, chat_id: str) -> threading.RLock:
        """Process-wide lock guarding read-modify-write of one chat file."""
        return _lock_for(self.root / validate_chat_id(chat_id))

    def mutate(self, chat_id: str, fn: Callable[[Chat], Chat | None]) -> Chat:
        """Atomically load ``chat_id``, apply ``fn`` and save the result.

        ``fn`` returns the new chat, or ``None`` to leave the file untouched.
        Exceptions from ``fn`` abort without writing. Raises
        :class:`ChatNotFoundError` if the chat does not exist.
        """
        with self.lock(chat_id):
            chat = self.load(chat_id)
            updated = fn(chat)
            if updated is None:
                return chat
            self.save(updated)
            return updated

    def list(self) -> list[ChatSummary]:
        # Snapshot once per listing so concurrent callers never mutate a shared cache.
        previous, current = self._summaries, {}
        remaining = 4 * 1024 * 1024
        rows = []
        for path in self._iter_chat_files():
            try:
                with path.open(encoding="utf-8") as stream:
                    st = os.fstat(stream.fileno())
                    key = (path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
                    encoded = previous.get(key)
                    if encoded is None:
                        raw = json.load(stream)
                        meta = _stored_meta(raw)
                        row = ChatSummary(
                            id=raw["id"], title=meta.get("title") or self._title_from_chat(raw),
                            path=str(path), updated_at=raw.get("updated_at", ""),
                            message_count=len(raw.get("messages", [])), workspace=str(self.workspace), meta=meta,
                        )
                        encoded = json.dumps(row.model_dump(), separators=(",", ":")).encode()
                    else:
                        row = ChatSummary(**json.loads(encoded))
            except (json.JSONDecodeError, OSError):
                continue
            if len(encoded) <= remaining:
                current[key] = encoded
                remaining -= len(encoded)
            rows.append((st.st_mtime, row))
        self._summaries = current
        rows.sort(key=lambda pair: pair[0], reverse=True)
        return [row for _, row in rows]

    def _iter_chat_files(self) -> list[Path]:
        """Yield every chat JSON, supporting both legacy flat layout (v3.0:
        ``<root>/<id>.json``) and the per-chat folder layout (v3.1+:
        ``<root>/<id>/<title-or-chat>.json``).

        Legacy files are migrated lazily on read — see :meth:`_path`.
        """
        files: list[Path] = []
        if not self.root.exists():
            return files
        for entry in self.root.iterdir():
            if entry.is_file() and entry.suffix == ".json":
                files.append(entry)  # legacy
            elif entry.is_dir():
                # New layout: one .json sitting next to a plans/ folder.
                for cand in entry.glob("*.json"):
                    if cand.is_file():
                        files.append(cand)
        return files

    def append_messages(self, chat: Chat) -> Chat:
        self.save(chat)
        return chat

    def delete(self, chat_id: str) -> bool:
        """Remove a chat. Drops the per-chat folder (and any sibling plans).

        Falls back to deleting a legacy flat file if the new folder layout is
        not present.
        """
        import shutil

        with self.lock(chat_id):
            path = self._path(chat_id)
            if path.exists():
                path.unlink()
                if path.parent != self.root and path.parent.is_dir():
                    shutil.rmtree(path.parent, ignore_errors=True)
            else:
                legacy = self.root / f"{chat_id}.json"
                if not legacy.exists():
                    return False
                legacy.unlink(missing_ok=True)
        _register_global(
            chat_id=chat_id,
            title="",
            workspace=str(self.workspace),
            path=str(path),
            message_count=0,
            event="deleted",
        )
        return True

    def update_meta(
        self,
        chat_id: str,
        *,
        title: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Chat:
        """Patch ``meta`` (and optionally ``meta.title``) without rewriting messages."""

        def _patch(chat: Chat) -> Chat:
            merged = dict(chat.meta or {})
            if meta:
                merged.update(meta)
            if title is not None:
                merged["title"] = title
            if "mode" in merged:
                merged["mode"] = normalize_mode(merged["mode"])
            return chat.model_copy(update={"meta": merged})

        return self.mutate(chat_id, _patch)

    def save_assistant_reply(self, chat: Chat, answer: str) -> Chat:
        messages = [message for message in chat.messages if not _is_placeholder_message(message)]
        saved = Chat(
            id=chat.id,
            messages=[
                *messages,
                AssistantMessage(
                    index=len(messages),
                    content=[TextContent(text=answer)],
                ),
            ],
            meta=chat.meta,
            functions=chat.functions,
        )
        self.save(saved)
        return saved

    # Filename used inside the per-chat folder. The folder itself is named by
    # chat id, so this fixed inner name keeps the layout predictable while
    # still letting the user rename the chat (title lives in meta, not in the
    # filename — title-based filenames break on every rename).
    _INNER_FILENAME = "chat.json"

    def _path(self, chat_id: str, *, create: bool = False) -> Path:
        """Resolve the on-disk path for ``chat_id``.

        New layout: ``<root>/<chat_id>/chat.json`` (with a sibling ``plans/``
        folder for any plans this chat owns).

        Backward compat: if a legacy flat file ``<root>/<chat_id>.json``
        exists and the new path doesn't, migrate it transparently so old
        installs keep working without a separate migration step.

        The chat folder is only created when ``create`` is set (saves), so
        lookups of unknown ids don't litter the library with empty dirs.
        """
        validate_chat_id(chat_id)
        new_dir = self.root / chat_id
        new_path = new_dir / self._INNER_FILENAME
        legacy_path = self.root / f"{chat_id}.json"
        if not new_path.exists() and legacy_path.exists():
            with self.lock(chat_id):
                if not new_path.exists() and legacy_path.exists():
                    new_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        legacy_path.replace(new_path)
                    except OSError:
                        # Fall back to copy if cross-device rename fails.
                        with TemporaryDirectory(dir=new_dir) as stage:
                            staged = Path(stage) / self._INNER_FILENAME
                            staged.write_bytes(legacy_path.read_bytes())
                            staged.replace(new_path)
                        legacy_path.unlink(missing_ok=True)
        if create:
            new_dir.mkdir(parents=True, exist_ok=True)
        return new_path

    @staticmethod
    def _title_from_chat(raw: dict[str, Any]) -> str:
        for message in raw.get("messages", []):
            if message.get("role") == "user":
                content = message.get("content", [])
                if content and content[0].get("type") == "text":
                    return content[0].get("text", "Chat")[:80]
        return "Chat"


def _register_global(
    *,
    chat_id: str,
    title: str,
    workspace: str,
    path: str,
    message_count: int,
    event: str,
) -> None:
    """Append a line to the global chat registry (~/.codeagents/chat_registry.jsonl)."""
    try:
        _GLOBAL_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "event": event,
            "chat_id": chat_id,
            "title": title,
            "workspace": workspace,
            "path": path,
            "message_count": message_count,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        with _GLOBAL_REGISTRY.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def list_global_chats() -> list[ChatSummary]:
    """Read the global registry and return the latest state of every chat."""
    latest = {entry["chat_id"]: entry for entry in iter_jsonl(_GLOBAL_REGISTRY, legacy_line_breaks=True)}

    summaries = []
    for entry in sorted(latest.values(), key=lambda e: e.get("timestamp", ""), reverse=True):
        summaries.append(ChatSummary(
            id=entry["chat_id"],
            title=entry.get("title") or "Chat",
            path=entry.get("path", ""),
            updated_at=entry.get("timestamp", ""),
            message_count=entry.get("message_count", 0),
            workspace=entry.get("workspace", ""),
        ))
    return summaries


def _is_placeholder_message(message: Any) -> bool:
    if getattr(message, "role", None) != "assistant":
        return False
    text = "\n".join(item.as_text() for item in getattr(message, "content", []))
    return text.strip() in {"generating", "response..."}
