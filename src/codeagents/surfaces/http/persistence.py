"""Turn agent stream events into persisted chat messages.

Shared by the legacy ``POST /chat/stream`` handler and the server-owned
runs of :mod:`codeagents.surfaces.http.runs`. Both persist incrementally
while the agent works, so a crash, a timeout or a closed browser tab never
loses more than ~1.5 s of a turn.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable
from typing import Any

from codeagents.core.orchestrator import TEXT_TOOL_CALL_NOTICE
from codeagents.core.schemas import (
    AssistantMessage,
    Chat,
    FunctionCall,
    FunctionCallContent,
    FunctionContent,
    FunctionMessage,
    TextContent,
    ThinkingContent,
    UserMessage,
)
from codeagents.core.sessions import INBOX_KEY
from codeagents.stores.chat import ChatNotFoundError, ChatStore

# Events after which the chat snapshot is stable enough to flush right away.
BOUNDARY_TYPES = frozenset({"tool_result", "tool_call", "notice", "done", "error", "retract"})
# Max seconds between flushes while tokens are streaming.
FLUSH_INTERVAL = 1.5


def messages_from_events(
    events: Iterable[dict[str, Any]], *, start_index: int
) -> tuple[list[Any], str | None]:
    """Build Pydantic messages from stream event rows.

    Consecutive delta tokens are merged into a single TextContent block and
    consecutive thinking tokens into a single ThinkingContent block. Returns
    ``(new_messages, model_name)``.
    """
    new_messages: list[Any] = []
    current_content: list[Any] = []
    buf_thinking = ""
    buf_text = ""
    current_model: str | None = None

    def _flush_buffers() -> None:
        nonlocal buf_thinking, buf_text
        if buf_thinking.strip():
            current_content.append(ThinkingContent(thinking=buf_thinking))
        buf_thinking = ""
        if buf_text:
            current_content.append(TextContent(text=buf_text))
        buf_text = ""

    def _flush_assistant() -> None:
        _flush_buffers()
        if current_content:
            new_messages.append(
                AssistantMessage(
                    index=start_index + len(new_messages),
                    content=list(current_content),
                    model=current_model,
                )
            )
            current_content.clear()

    for ev in events:
        etype = ev.get("type")
        if etype == "model_info":
            current_model = ev.get("model")
        elif etype == "thinking":
            if buf_text:
                current_content.append(TextContent(text=buf_text))
                buf_text = ""
            buf_thinking += ev.get("content", "")
        elif etype == "delta":
            if buf_thinking.strip():
                current_content.append(ThinkingContent(thinking=buf_thinking))
            buf_thinking = ""
            buf_text += ev.get("content", "")
        elif etype == "tool_call":
            _flush_buffers()
            try:
                args = json.loads(ev.get("arguments", "{}"))
            except (ValueError, TypeError):
                args = {}
            if not isinstance(args, dict):
                args = {}
            current_content.append(
                FunctionCallContent(
                    function_call=FunctionCall(
                        id=ev.get("_id", ""), name=ev.get("name", ""), arguments=args
                    ),
                )
            )
        elif etype == "retract":
            # A cancelled request is being re-sent: drop what it streamed,
            # the tail of this message's text and thinking.
            buf_text = _drop_tail(buf_text, current_content, TextContent, "text", ev.get("text"))
            buf_thinking = _drop_tail(
                buf_thinking, current_content, ThinkingContent, "thinking", ev.get("thinking")
            )
        elif etype == "notice" and TEXT_TOOL_CALL_NOTICE in str(ev.get("message", "")):
            # The text streamed so far was tool calls written as prose; the
            # structured calls follow, so don't keep the raw JSON as a reply.
            buf_text = ""
        elif etype == "tool_result":
            _flush_assistant()
            new_messages.append(
                FunctionMessage(
                    index=start_index + len(new_messages),
                    content=[FunctionContent(function=ev.get("result", ""))],
                    name=ev.get("name"),
                    function_call_id=ev.get("_id", ""),
                )
            )
        elif etype == "done":
            if not current_model:
                current_model = ev.get("model")

    _flush_assistant()
    return new_messages, current_model


def _drop_tail(
    buffer: str, blocks: list[Any], block_type: type, attr: str, tail: Any
) -> str:
    """Remove ``tail`` from the end of one stream (text or thinking): first
    the unflushed ``buffer``, then that type's blocks of ``blocks`` from the
    last one back. Stops at the first mismatch. Returns the new buffer."""
    left = tail if isinstance(tail, str) else ""
    if not left:
        return buffer
    if buffer.endswith(left):
        return buffer[: len(buffer) - len(left)]
    if not left.endswith(buffer):
        return buffer
    left = left[: len(left) - len(buffer)]
    for i in range(len(blocks) - 1, -1, -1):
        if not left:
            break
        block = blocks[i]
        if not isinstance(block, block_type):
            continue
        value = getattr(block, attr)
        if value.endswith(left):
            rest = value[: len(value) - len(left)]
            # Whitespace-only thinking is never kept (see _flush_buffers).
            if rest.strip() or (rest and block_type is TextContent):
                blocks[i] = block.model_copy(update={attr: rest})
            else:
                del blocks[i]
            break
        if not left.endswith(value):
            break
        left = left[: len(left) - len(value)]
        del blocks[i]
    return ""


def append_compact(events: list[dict[str, Any]], row: dict[str, Any]) -> None:
    """Append ``row`` to a persistence log, merging runs of delta/thinking.

    The log is rebuilt into messages on every flush; folding tokens keeps
    that O(blocks) instead of O(tokens) on long runs.
    """
    etype = row.get("type")
    if events and etype in ("delta", "thinking") and events[-1].get("type") == etype:
        last = events[-1]
        events[-1] = {**last, "content": last.get("content", "") + row.get("content", "")}
        return
    events.append({k: v for k, v in row.items() if k not in ("seq", "run_id")})


def run_meta(agent: Any | None, model: str | None) -> dict[str, Any]:
    """Meta keys a turn owns: where the agent ended up and which model ran."""
    meta: dict[str, Any] = {}
    if model:
        meta["last_model"] = model
    if agent is not None:
        # Remember where this chat works so the next turn (or a server
        # restart) resumes in the same workspace and directory.
        meta["workspace"] = str(agent.workspace.root)
        meta["cwd"] = str(agent.workspace.cwd)
        # The summary of older messages this turn made: later turns reuse it
        # instead of summarising the same history again.
        summary = getattr(agent, "context_summary_meta", None)
        if isinstance(summary, dict):
            meta["context_summary"] = summary
    return meta


def persist_run(
    store: ChatStore,
    base_chat: Chat,
    events: list[dict[str, Any]],
    *,
    agent: Any | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[Chat | None, list[Any]]:
    """Persist a server-owned run: ``base_chat.messages`` + messages from ``events``.

    The run owns the message list, but meta is merged onto what is on disk
    *now*, so a rename or an inbox message that landed mid-run survives.
    Returns ``(saved_chat, new_messages)``; ``saved_chat`` is ``None`` if the
    chat was deleted meanwhile (it is not resurrected).
    """
    new_messages, model = messages_from_events(events, start_index=len(base_chat.messages))
    # ``extra_meta`` wins: a run on "auto" keeps ``last_model = "auto"``
    # although its model_info names the model the router picked.
    owned = {**run_meta(agent, model), **(extra_meta or {})}

    def _apply(disk: Chat) -> Chat:
        return Chat(
            id=disk.id,
            messages=[*base_chat.messages, *new_messages],
            meta={**(disk.meta or {}), **owned},
            functions=disk.functions,
        )

    try:
        return store.mutate(base_chat.id, _apply), new_messages
    except ChatNotFoundError:
        return None, new_messages


def persist_client_chat(
    store: ChatStore,
    chat: Chat,
    events: list[dict[str, Any]],
    *,
    agent: Any | None = None,
) -> tuple[Chat | None, list[Any]]:
    """Persist a legacy ``/chat/stream`` turn where the client sent the history.

    Client meta wins over disk meta, except for server-owned keys the
    client may hold a stale copy of (the inbox).
    """
    new_messages, model = messages_from_events(events, start_index=len(chat.messages))
    if not new_messages:
        return None, new_messages
    owned = run_meta(agent, model)
    with store.lock(chat.id):
        try:
            disk_meta = dict(store.load(chat.id).meta or {})
        except ChatNotFoundError:
            disk_meta = {}
        meta = {**disk_meta, **(chat.meta or {}), **owned}
        if INBOX_KEY in disk_meta:
            meta[INBOX_KEY] = disk_meta[INBOX_KEY]
        saved = Chat(
            id=chat.id,
            messages=[*chat.messages, *new_messages],
            meta=meta,
            functions=chat.functions,
        )
        store.save(saved)
    return saved, new_messages


def index_new_messages_async(chat: Chat, new_messages: list[Any]) -> None:
    """Embed user/assistant text from ``new_messages`` into the chat RAG store.

    Fire-and-forget: a worker thread does the actual embed call so the
    stream isn't blocked. Indexing is idempotent per message index, so call
    this once per turn with the *final* messages — indexing a half-streamed
    message would pin its partial text.
    """
    if not chat.id:
        return

    def _run() -> None:
        try:
            from codeagents.core.config import load_app_config
            from codeagents.core.runtime.providers import embedding_runtime
            from codeagents.rag.chat_embeddings import index_pending_chat_messages
            from codeagents.stores.chat import default_chats_dir

            pending: list[tuple[int, str, str]] = []
            for msg in new_messages:
                if not isinstance(msg, (UserMessage, AssistantMessage)):
                    continue
                body = "\n".join(
                    block.text for block in msg.content if isinstance(block, TextContent)
                ).strip()
                if not body:
                    continue
                role = "user" if isinstance(msg, UserMessage) else "assistant"
                pending.append((msg.index, role, body))
            if not pending:
                return
            cfg = load_app_config()
            index_pending_chat_messages(
                chat_dir=default_chats_dir() / chat.id,
                messages=pending,
                embedding_client=embedding_runtime(cfg),
                embedding_model=cfg.runtime.embedding_model,
            )
        except Exception:
            # Embedding the chat is best-effort. Swallow any failure
            # (network, missing model, OOM) so the user-facing reply is
            # never delayed by a recall-only optimisation.
            return

    threading.Thread(target=_run, daemon=True).start()


__all__ = [
    "BOUNDARY_TYPES",
    "FLUSH_INTERVAL",
    "append_compact",
    "index_new_messages_async",
    "messages_from_events",
    "persist_client_chat",
    "persist_run",
    "run_meta",
]
