"""Inter-session tools: let one agent see and message the other sessions
of its project (``docs/api-sessions-v2.md``, "Inter-session tools").

* ``list_sessions``  — the other chats of the caller's project + status.
* ``read_session``   — the last few user/assistant messages of one of them.
* ``send_to_session`` — drop a message into a chat's inbox; with
  ``start=true`` and the target idle, the server runs it right away.

Scope: a session only sees chats of its own project
(``chat.meta.project_id``). A chat without a project sees the other
project-less chats of the same workspace root — the implicit project of
chats created through the legacy API.

The calling session is ``workspace.chat_id`` (pinned by the agent loop on
every turn). Live statuses and ``start=true`` need the HTTP server's run
manager, reached through :func:`codeagents.core.sessions.get_session_host`;
without a server statuses read ``idle`` and ``start=true`` is refused.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from codeagents.core.modes import MODE_REGISTRY, allowed_permissions_for
from codeagents.core.schemas import (
    AssistantMessage,
    Chat,
    FunctionCallContent,
    TextContent,
    ThinkingFunctionCallContent,
    UserMessage,
)
from codeagents.core.sessions import (
    ChatBusyError,
    get_session_host,
    with_inbox_message,
)
from codeagents.core.workspace import Workspace
from codeagents.stores.chat import ChatNotFoundError, ChatStore, validate_chat_id

MAX_SESSIONS_LISTED = 50
PREVIEW_CHARS = 160
READ_MESSAGE_CHARS = 1_500
READ_MAX_MESSAGES = 30
SEND_MAX_CHARS = 8_000


def _store() -> ChatStore:
    host = get_session_host()
    store = getattr(host, "chat_store", None) if host is not None else None
    return store if isinstance(store, ChatStore) else ChatStore.global_default()


def _status(chat_id: str) -> str:
    host = get_session_host()
    if host is None:
        return "idle"
    try:
        return str(host.session_status(chat_id))
    except Exception:
        return "idle"


def _error(code: str, message: str) -> dict[str, Any]:
    return {"error": code, "message_to_model": message}


def _resolve_root(raw: Any) -> str:
    try:
        return str(Path(str(raw)).expanduser().resolve()) if raw else ""
    except (OSError, ValueError):
        return ""


def _run_mode(meta: dict[str, Any]) -> str:
    """The mode a run of this chat uses (same fallback as the run manager)."""
    mode = str(meta.get("mode") or "agent")
    return mode if mode in MODE_REGISTRY else "agent"


def _may_start_run_in(caller_mode: str, target_mode: str) -> bool:
    """A session may only start runs that can do no more than it can itself.

    Otherwise a plan/research session (e.g. steered by a prompt injection in
    a web page it read) could make an ``agent`` session write files or run
    shell commands on its behalf.
    """
    mine = allowed_permissions_for(caller_mode)
    if mine is None:
        return True
    theirs = allowed_permissions_for(target_mode)
    return theirs is not None and theirs <= mine


class _Scope:
    """Which chats the calling session may see."""

    def __init__(self, caller: Chat, workspace: Workspace) -> None:
        meta = caller.meta or {}
        self.caller_id = caller.id
        self.caller_title = str(meta.get("title") or "")
        self.caller_mode = _run_mode(meta)
        self.project_id = meta.get("project_id") or None
        self.root = _resolve_root(meta.get("workspace")) or str(workspace.root)

    def includes(self, meta: dict[str, Any]) -> bool:
        project_id = meta.get("project_id") or None
        if self.project_id is not None:
            return project_id == self.project_id
        return project_id is None and _resolve_root(meta.get("workspace")) == self.root


def _caller_scope(workspace: Workspace, store: ChatStore) -> _Scope | dict[str, Any]:
    chat_id = (getattr(workspace, "chat_id", "") or "").strip()
    if not chat_id:
        return _error(
            "no_session",
            "Inter-session tools only work inside a saved chat session.",
        )
    try:
        caller = store.load(chat_id)
    except (ChatNotFoundError, ValueError):
        return _error("no_session", f"Current session {chat_id} is not saved yet.")
    return _Scope(caller, workspace)


def _load_target(
    store: ChatStore, scope: _Scope, raw_id: Any
) -> Chat | dict[str, Any]:
    if not isinstance(raw_id, str) or not raw_id.strip():
        return _error("invalid_arguments", "chat_id is required (see list_sessions).")
    chat_id = raw_id.strip()
    try:
        validate_chat_id(chat_id)
        chat = store.load(chat_id)
    except (ChatNotFoundError, ValueError):
        chat = None
    # Chats of other projects are reported exactly like missing ones.
    if chat is None or not scope.includes(chat.meta or {}):
        return _error(
            "session_not_found",
            f"No session {chat_id!r} in this project. Call list_sessions for valid ids.",
        )
    return chat


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _message_text(message: Any) -> str:
    """Plain text of a user/assistant message; tool-only turns are summarised."""
    text = "\n".join(
        block.text for block in message.content if isinstance(block, TextContent)
    ).strip()
    if text or not isinstance(message, AssistantMessage):
        return text
    calls = [
        block.function_call.name
        for block in message.content
        if isinstance(block, (FunctionCallContent, ThinkingFunctionCallContent))
    ]
    return f"[called tools: {', '.join(calls)}]" if calls else ""


def _conversation(chat: Chat) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for message in chat.messages:
        if isinstance(message, (UserMessage, AssistantMessage)):
            text = _message_text(message)
            if text:
                out.append((message.role, text))
    return out


def list_sessions(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    store = _store()
    scope = _caller_scope(workspace, store)
    if isinstance(scope, dict):
        return scope
    sessions: list[dict[str, Any]] = []
    for item in store.list():
        if item.id == scope.caller_id or not scope.includes(item.meta or {}):
            continue
        try:
            conversation = _conversation(store.load(item.id))
        except (ChatNotFoundError, ValueError):
            continue
        last = conversation[-1] if conversation else None
        mode = (item.meta or {}).get("mode") or "agent"
        sessions.append(
            {
                "chat_id": item.id,
                "title": item.title,
                "status": _status(item.id),
                "mode": "agent" if mode == "general" else mode,
                "last_message_preview": (
                    f"{last[0]}: {_clip(last[1], PREVIEW_CHARS)}" if last else ""
                ),
            }
        )
        if len(sessions) >= MAX_SESSIONS_LISTED:
            break
    return {
        "current_chat_id": scope.caller_id,
        "project_id": scope.project_id,
        "sessions": sessions,
    }


def read_session(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    store = _store()
    scope = _caller_scope(workspace, store)
    if isinstance(scope, dict):
        return scope
    target = _load_target(store, scope, args.get("chat_id"))
    if isinstance(target, dict):
        return target
    try:
        last_n = int(args.get("last_n", 6))
    except (TypeError, ValueError):
        last_n = 6
    last_n = max(1, min(READ_MAX_MESSAGES, last_n))
    conversation = _conversation(target)
    return {
        "chat_id": target.id,
        "title": str((target.meta or {}).get("title") or ""),
        "status": _status(target.id),
        "total_messages": len(conversation),
        "messages": [
            {"role": role, "text": _clip(text, READ_MESSAGE_CHARS)}
            for role, text in conversation[-last_n:]
        ],
    }


def send_to_session(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    store = _store()
    scope = _caller_scope(workspace, store)
    if isinstance(scope, dict):
        return scope
    message = args.get("message")
    if not isinstance(message, str) or not message.strip():
        return _error("invalid_arguments", "message must be a non-empty string.")
    start = args.get("start", False)
    if not isinstance(start, bool):
        start = str(start).strip().lower() in {"1", "true", "yes"}
    target = _load_target(store, scope, args.get("chat_id"))
    if isinstance(target, dict):
        return target
    if target.id == scope.caller_id:
        return _error("invalid_arguments", "You cannot send a message to your own session.")
    host = get_session_host()
    if start and host is None:
        # Refuse before queueing so a retry with start=false doesn't duplicate.
        return _error(
            "no_server",
            "start=true needs the CodeAgents server, which is not running. Nothing was "
            "sent; retry with start=false to just leave the message in the inbox.",
        )

    text = _clip(message, SEND_MAX_CHARS)

    def _deliver(chat: Chat) -> Chat:
        meta = with_inbox_message(
            chat.meta,
            from_chat_id=scope.caller_id,
            from_title=scope.caller_title,
            text=text,
        )
        return Chat(id=chat.id, messages=chat.messages, meta=meta, functions=chat.functions)

    try:
        store.mutate(target.id, _deliver)
    except ChatNotFoundError:
        return _error("session_not_found", f"Session {target.id} was deleted.")
    if host is not None:
        try:
            host.publish_inbox(
                chat_id=target.id,
                from_chat_id=scope.caller_id,
                preview=_clip(text, PREVIEW_CHARS),
            )
        except Exception:
            pass

    result: dict[str, Any] = {"chat_id": target.id, "status": "queued", "started": False}
    if not start:
        result["note"] = "Delivered to the inbox; the session reads it at the start of its next run."
        return result
    target_mode = _run_mode(target.meta or {})
    if not _may_start_run_in(scope.caller_mode, target_mode):
        result["note"] = (
            f"Delivered to the inbox, but not started: a {scope.caller_mode}-mode session "
            f"cannot start a run in a more privileged session ({target_mode} mode). The "
            "session reads the message at the start of its next run, when the user starts it."
        )
        return result
    try:
        started = host.start_inbox_run(target.id)  # type: ignore[union-attr]
    except ChatBusyError:
        result["note"] = (
            "The session is busy; the message waits in its inbox and is read at the "
            "start of its next run."
        )
        return result
    except Exception as exc:
        result["note"] = f"Queued, but the run could not be started: {exc}"
        return result
    return {
        "chat_id": target.id,
        "status": "started",
        "started": True,
        "run_id": started.get("run_id"),
    }


__all__ = ["list_sessions", "read_session", "send_to_session"]
