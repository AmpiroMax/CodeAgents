"""Inter-session plumbing shared by the HTTP run manager and agent tools.

Two things live here so that ``codeagents.tools`` never has to import the
HTTP surface (and vice versa):

* **The inbox format.** Messages one session sends to another are stored in
  the target chat's ``meta["inbox"]`` as
  ``{from_chat_id, from_title, text, ts, read}``. All helpers below are pure
  ``meta -> meta`` transforms; callers apply them through
  :meth:`codeagents.stores.chat.ChatStore.mutate` so concurrent writers
  (a running agent persisting its turn, another agent sending mail) never
  clobber each other.

* **The session host hook.** Agent tools are plain ``(workspace, args)``
  functions with no handle on the server. A running HTTP server registers
  its run manager here via :func:`set_session_host`; tools look it up with
  :func:`get_session_host` to read live statuses or start a run in another
  session. With no server (CLI, unit tests) the hook is ``None`` and tools
  degrade gracefully.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:  # pragma: no cover
    from codeagents.stores.chat import ChatStore

INBOX_KEY = "inbox"
# Read messages are kept (for the GUI / debugging) but pruned to this many.
INBOX_KEEP_READ = 20
SESSION_STATUSES = ("idle", "running", "awaiting_approval", "error")


class ChatBusyError(RuntimeError):
    """A chat already has an active run (HTTP 409)."""

    def __init__(self, chat_id: str) -> None:
        super().__init__(f"chat {chat_id} already has an active run")
        self.chat_id = chat_id


class SessionHost(Protocol):
    """What agent tools may ask of the process that owns the runs."""

    chat_store: "ChatStore"

    def session_status(self, chat_id: str) -> str:
        """``idle`` | ``running`` | ``awaiting_approval`` | ``error``."""

    def start_inbox_run(self, chat_id: str) -> dict[str, Any]:
        """Start a run that consumes the chat's unread inbox.

        Returns ``{"run_id", "chat_id"}``; raises :class:`ChatBusyError`.
        """

    def publish_inbox(self, *, chat_id: str, from_chat_id: str, preview: str) -> None:
        """Announce a new inbox message on the global status stream."""


_host: SessionHost | None = None
_host_lock = threading.Lock()


def set_session_host(host: SessionHost | None) -> SessionHost | None:
    """Install ``host`` process-wide; returns the previous one (for tests)."""
    global _host
    with _host_lock:
        previous, _host = _host, host
    return previous


def get_session_host() -> SessionHost | None:
    return _host


# ── inbox helpers (pure) ───────────────────────────────────────────────


def inbox_items(meta: dict[str, Any] | None) -> list[dict[str, Any]]:
    raw = (meta or {}).get(INBOX_KEY)
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict)]


def unread_inbox_count(meta: dict[str, Any] | None) -> int:
    return sum(1 for item in inbox_items(meta) if not item.get("read"))


def with_inbox_message(
    meta: dict[str, Any] | None,
    *,
    from_chat_id: str,
    from_title: str,
    text: str,
) -> dict[str, Any]:
    """Return a copy of ``meta`` with one unread message appended."""
    out = dict(meta or {})
    items = inbox_items(out)
    items.append(
        {
            "from_chat_id": from_chat_id,
            "from_title": from_title,
            "text": text,
            "ts": datetime.now(UTC).isoformat(),
            "read": False,
        }
    )
    out[INBOX_KEY] = _prune(items)
    return out


def take_unread_inbox(
    meta: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Split off unread messages: ``(unread_items, meta_with_them_marked_read)``."""
    out = dict(meta or {})
    items = inbox_items(out)
    unread = [dict(item) for item in items if not item.get("read")]
    if not unread:
        return [], out
    out[INBOX_KEY] = _prune([{**item, "read": True} for item in items])
    return unread, out


def format_inbox_message(item: dict[str, Any]) -> str:
    """The user-message text an inbox item is delivered as (see the API doc)."""
    title = str(item.get("from_title") or "untitled")
    return (
        f"[Message from session «{title}» ({item.get('from_chat_id', '?')})]\n"
        f"{item.get('text', '')}"
    )


def _prune(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    read = [i for i, item in enumerate(items) if item.get("read")]
    drop = set(read[:-INBOX_KEEP_READ]) if len(read) > INBOX_KEEP_READ else set()
    return [item for i, item in enumerate(items) if i not in drop]


__all__ = [
    "INBOX_KEY",
    "SESSION_STATUSES",
    "ChatBusyError",
    "SessionHost",
    "format_inbox_message",
    "get_session_host",
    "inbox_items",
    "set_session_host",
    "take_unread_inbox",
    "unread_inbox_count",
    "with_inbox_message",
]
