"""Turn agent stream events into persisted chat messages.

Shared by the legacy ``POST /chat/stream`` handler and the server-owned
runs of :mod:`codeagents.surfaces.http.runs`. Both persist incrementally
while the agent works, so a crash, a timeout or a closed browser tab never
loses more than ~1.5 s of a turn.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from codeagents.core.conversation.transcript import TurnTranscript, messages_from_events
from codeagents.core.runtime.activation_capture import CHAT_ACTIVATION_CAPTURE_KEY
from codeagents.core.schemas import (
    AssistantMessage,
    Chat,
    TextContent,
    ThinkingContent,
    UserMessage,
)
from codeagents.core.sessions import INBOX_KEY
from codeagents.core.runtime.reasoning import CHAT_REASONING_KEY
from codeagents.observability.observation_history import (
    OBSERVATION_HISTORY_KEY,
    OBSERVATION_LIMIT as OBSERVATION_LIMIT,
    ObservationHistory as ObservationHistory,
    merge_observations as _merge_observations,
)
from codeagents.observability.inference_history import INFERENCE_HISTORY_KEY, RunInference
from codeagents.stores.chat import ChatNotFoundError, ChatStore

# Events after which the chat snapshot is stable enough to flush right away.
BOUNDARY_TYPES = frozenset({"tool_result", "tool_call", "notice", "done", "error", "retract"})
IN_FLIGHT_RUN_KEY = "run_in_flight"
# Max seconds between flushes while tokens are streaming.
FLUSH_INTERVAL = 1.5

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


def mark_interrupted_thinking(messages: list[Any]) -> None:
    if messages and isinstance(messages[-1], AssistantMessage):
        blocks = messages[-1].content
        for index, block in enumerate(blocks):
            if isinstance(block, ThinkingContent):
                blocks[index] = block.model_copy(update={"meta": {**(block.meta or {}), "interrupted": True}})


def persist_run(
    store: ChatStore,
    base_chat: Chat,
    transcript: TurnTranscript,
    *,
    agent: Any | None = None,
    extra_meta: dict[str, Any] | None = None,
    in_flight: dict[str, Any] | None = None,
    inference_history: RunInference | None = None,
    observation_rows: list[dict[str, Any]] | None = None,
) -> tuple[Chat | None, list[Any]]:
    """Persist a server-owned run: ``base_chat.messages`` + messages from ``events``.

    The run owns the message list, but meta is merged onto what is on disk
    *now*, so a rename or an inbox message that landed mid-run survives.
    Returns ``(saved_chat, new_messages)``; ``saved_chat`` is ``None`` if the
    chat was deleted meanwhile (it is not resurrected).
    """
    new_messages, model = transcript.snapshot()
    if (extra_meta or {}).get("last_run", {}).get("status") == "cancelled":
        mark_interrupted_thinking(new_messages)
    owned = {**run_meta(agent, model), **(extra_meta or {})}
    profile_keys = getattr(getattr(agent, "config", None), "models", {})

    def _apply(disk: Chat) -> Chat:
        meta = dict(disk.meta or {})
        if observation_rows:
            _merge_observations(meta, observation_rows)
        if inference_history is not None:
            inference_history.merge_into(meta)
        merged = {**meta, **owned}
        if in_flight is not None:
            if "last_run" in owned:
                merged.pop(IN_FLIGHT_RUN_KEY, None)
            else:
                merged[IN_FLIGHT_RUN_KEY] = in_flight
        # Keep profile selectors distinct even after clearing their reasoning
        # override. Several profiles can share a runtime name.
        selected = base_chat.meta.get("last_model")
        if isinstance(selected, str) and (
            selected in profile_keys or meta.get(CHAT_REASONING_KEY) or base_chat.meta.get(CHAT_REASONING_KEY)
        ):
            merged["last_model"] = selected
        return Chat(
            id=disk.id,
            messages=[*base_chat.messages, *new_messages],
            meta=merged,
            functions=disk.functions,
        )

    try:
        return store.mutate(base_chat.id, _apply), new_messages
    except ChatNotFoundError:
        return None, new_messages


def persist_client_chat(
    store: ChatStore,
    chat: Chat,
    transcript: TurnTranscript,
    *,
    agent: Any | None = None,
) -> tuple[Chat | None, list[Any]]:
    """Persist a legacy ``/chat/stream`` turn where the client sent the history.

    Client meta wins over disk meta, except for server-owned keys the
    client may hold a stale copy of.
    """
    new_messages, model = transcript.snapshot()
    if not new_messages:
        return None, new_messages
    owned = run_meta(agent, model)
    with store.lock(chat.id):
        try:
            disk_meta = dict(store.load(chat.id).meta or {})
        except ChatNotFoundError:
            disk_meta = {}
        meta = {**disk_meta, **(chat.meta or {}), **owned}
        # This client supplies a replacement transcript with different run boundaries.
        meta.pop(IN_FLIGHT_RUN_KEY, None)
        for key in (INBOX_KEY, INFERENCE_HISTORY_KEY, OBSERVATION_HISTORY_KEY, CHAT_ACTIVATION_CAPTURE_KEY):
            if key in disk_meta:
                meta[key] = disk_meta[key]
        saved = Chat(
            id=chat.id,
            messages=[*chat.messages, *new_messages],
            meta=meta,
            functions=chat.functions,
        )
        store.save(saved)
    return saved, new_messages


def index_new_messages_async(chat: Chat, new_messages: list[Any], *, chats_root: Path | None = None) -> None:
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
            from codeagents.core.runtime.providers.registry import warm_embedding_runtime
            from codeagents.rag.chat_embeddings import index_pending_chat_messages
            from codeagents.stores.chat import default_chats_dir, validate_chat_id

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
                chat_dir=(chats_root or default_chats_dir()) / validate_chat_id(chat.id),
                messages=pending,
                embedding_client=warm_embedding_runtime(cfg),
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
    "index_new_messages_async",
    "messages_from_events",
    "persist_client_chat",
    "persist_run",
    "run_meta",
]
