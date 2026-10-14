"""Server-owned agent runs (Sessions API v2, ``docs/api-sessions-v2.md``).

A *run* is one agent turn executed on a background thread, independent of
any HTTP connection: clients start it with ``POST /chats/{id}/messages``,
watch it with ``GET /chats/{id}/events?after=<seq>`` (any number of
windows, reconnect at will) and stop it with ``POST /chats/{id}/cancel``.

Pieces:

* :class:`AgentPool` — one long-lived ``AgentCore`` per (workspace, chat),
  so cwd, LSP servers and tool state survive between turns. Agents in use
  by a run are pinned and never evicted.
* :class:`EventBus` — tiny pub/sub behind ``GET /sessions/stream``.
* :class:`RunManager` — per-chat run slot (at most one active run), the
  event buffer with per-chat monotonically increasing ``seq``, statuses,
  cancellation and incremental persistence.

Event buffer: every event a chat emits gets the next ``seq`` of that chat
and is appended to one list, so seqs in the buffer are contiguous and a
replay is a slice. Only the current and the previous run are kept, capped
at ``max_events`` (oldest dropped first; a run's ``run_start`` is pinned
so a replay always begins with it). ``seq`` restarts at 0 when the server
restarts; a cursor beyond the latest seq is treated as stale.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from codeagents.core.chat_attachments import (
    audio_content_from_attachment,
    chat_attachments_dir,
    load_attachment,
    public_attachment,
    save_attachment_transcript,
)
from codeagents.core.routing import submit_confirmation
from codeagents.core.runtime.router import AUTO_ALIASES
from codeagents.core.schemas import AudioContent, Chat, TextContent, UserMessage
from codeagents.core.sessions import (
    ChatBusyError,
    format_inbox_message,
    take_unread_inbox,
)
from codeagents.core.stream_events import stream_event_to_json
from codeagents.stores.chat import ChatStore, validate_chat_id
from codeagents.surfaces.http.persistence import (
    BOUNDARY_TYPES,
    FLUSH_INTERVAL,
    append_compact,
    index_new_messages_async,
    persist_run,
)

VALID_MODES = ("agent", "plan", "ask", "research")


# ── agent pool ─────────────────────────────────────────────────────────


def _default_agent_factory(root: Path) -> Any:
    from codeagents.core.orchestrator import AgentCore

    return AgentCore.from_workspace(root)


class AgentPool:
    """LRU cache of agents keyed by (resolved workspace root, chat id).

    One agent per chat because ``AgentCore`` carries per-chat state (cwd,
    ``workspace.chat_id``) and is not safe to share between concurrent
    runs. Pinned agents (an active run holds them) are skipped by eviction,
    so the pool may briefly exceed ``max_size`` under heavy parallelism.
    """

    def __init__(
        self,
        factory: Callable[[Path], Any] = _default_agent_factory,
        *,
        max_size: int = 8,
    ) -> None:
        self._factory = factory
        self._max_size = max_size
        self._agents: dict[tuple[str, str], Any] = {}
        self._pins: dict[tuple[str, str], int] = {}
        self._lock = threading.Lock()

    @staticmethod
    def key(workspace: Path, chat_id: str) -> tuple[str, str]:
        return (str(Path(workspace).expanduser().resolve()), chat_id or "")

    def get(self, workspace: Path, chat_id: str, *, pin: bool = False) -> Any:
        root = Path(workspace).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        key = (str(root), chat_id or "")
        with self._lock:
            agent = self._agents.pop(key, None)
            if agent is None:
                agent = self._factory(root)
            self._agents[key] = agent  # re-insert as most recently used
            if pin:
                self._pins[key] = self._pins.get(key, 0) + 1
            self._evict_locked()
        return agent

    def release(self, workspace: Path, chat_id: str) -> None:
        key = self.key(workspace, chat_id)
        with self._lock:
            count = self._pins.get(key, 0) - 1
            if count > 0:
                self._pins[key] = count
            else:
                self._pins.pop(key, None)
            self._evict_locked()

    def _evict_locked(self) -> None:
        while len(self._agents) > self._max_size:
            victim = next((k for k in self._agents if k not in self._pins), None)
            if victim is None:
                return
            evicted = self._agents.pop(victim)
            try:
                evicted.shutdown()
            except Exception:
                pass


_default_pool: AgentPool | None = None
_default_pool_lock = threading.Lock()


def default_agent_pool() -> AgentPool:
    global _default_pool
    with _default_pool_lock:
        if _default_pool is None:
            _default_pool = AgentPool()
        return _default_pool


# ── global status bus ──────────────────────────────────────────────────


class EventBus:
    """Fan-out of sidebar events to ``GET /sessions/stream`` subscribers.

    Each subscriber has a bounded queue; a subscriber that stops reading
    loses its oldest events instead of blocking publishers (the agent
    threads). Status events are snapshots, so dropping old ones is safe.
    """

    def __init__(self, max_queue: int = 1000) -> None:
        self._max_queue = max_queue
        self._subs: set[queue.Queue] = set()
        self._lock = threading.Lock()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=self._max_queue)
        with self._lock:
            self._subs.add(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            self._subs.discard(q)

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            while True:
                try:
                    q.put_nowait(event)
                    break
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass

    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subs)


# ── run manager ────────────────────────────────────────────────────────


def _set_should_stop(agent: Any, check: Callable[[], bool] | None) -> None:
    """Hand the run's cancel flag to the agent (``AgentCore.should_stop``).

    The run thread only sees Stop between the events the agent yields; the
    agent polls this where it can go quiet for long (``task`` sub-agents).
    """
    try:
        agent.should_stop = check
    except Exception:
        pass


class MessageNotFoundError(LookupError):
    """No stored message has that ``index`` (HTTP ``404 message_not_found``)."""

    def __str__(self) -> str:
        return "message_not_found"


def _user_message_position(chat: Chat, message_index: int) -> int:
    """Position in ``chat.messages`` of the user message with ``index``."""
    for pos, message in enumerate(chat.messages):
        if message.index == message_index:
            if not isinstance(message, UserMessage):
                raise ValueError(f"message {message_index} is not a user message")
            return pos
    raise MessageNotFoundError(message_index)


def _recording_slot(message: UserMessage, message_index: int, attachment_id: str | None) -> int:
    """Content position of the (``attachment_id``) recording of ``message``."""
    slots = [
        i
        for i, item in enumerate(message.content)
        if isinstance(item, AudioContent) and item.path
        and (attachment_id is None or item.attachment_id == attachment_id)
    ]
    if not slots:
        if attachment_id:
            raise ValueError(f"message {message_index} has no recording {attachment_id}")
        raise ValueError(f"message {message_index} has no voice recording")
    if len(slots) > 1:
        raise ValueError(f"message {message_index} has several recordings: pass attachment_id")
    return slots[0]


def _public_recording(directory: Path, content: AudioContent) -> dict[str, Any]:
    """``run_start.attachments`` row of a stored recording (its transcript
    is the message's, which may have been corrected)."""
    try:
        row = public_attachment(load_attachment(directory, str(content.attachment_id)))
    except Exception:
        row = {
            "attachment_id": content.attachment_id,
            "kind": "audio",
            "name": content.name,
            "mime": content.mime,
            "bytes": None,
            "duration_s": content.duration_s,
        }
    row.pop("transcript", None)
    if content.audio.strip():
        row["transcript"] = content.audio
    return row


_USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "context_window",
    "tokens_per_second",
    "prompt_tokens_per_second",
)


def _note_outcome(outcome: dict[str, Any], row: dict[str, Any]) -> None:
    """Remember what ``meta.last_run`` reports from one stream event."""
    etype = row.get("type")
    if etype == "model_info" and row.get("model"):
        outcome["model"] = row["model"]
    elif etype == "context_usage":
        outcome["usage"] = {k: row[k] for k in _USAGE_KEYS if row.get(k) is not None}
    elif etype == "done":
        outcome["stop_reason"] = row.get("stop_reason") or "completed"
        if row.get("model"):
            outcome.setdefault("model", row["model"])


def _last_run(run: _Run, status: str) -> dict[str, Any]:
    """``meta.last_run``: how the chat's latest run ended (GUI banner and
    speed/context line after a reload)."""
    out: dict[str, Any] = {
        "run_id": run.run_id,
        "status": status,
        "ended_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    stop_reason = run.outcome.get("stop_reason")
    if stop_reason:
        out["stop_reason"] = stop_reason
    model = run.outcome.get("model") or run.model
    if model:
        out["model"] = model
    if run.outcome.get("usage"):
        out["usage"] = run.outcome["usage"]
    return out


def _forget_embeddings(chat_dir: Path, from_index: int) -> None:
    """Drop recall chunks of messages a rerun cut off (best effort)."""
    if not (Path(chat_dir) / "embeddings.sqlite3").is_file():
        return
    try:
        from codeagents.rag.chat_embeddings import ChatEmbeddingStore

        ChatEmbeddingStore(Path(chat_dir)).forget_from(from_index)
    except Exception:
        pass


@dataclass
class _Run:
    run_id: str
    chat_id: str
    project_id: str | None
    workspace: Path
    task: str
    mode: str
    model: str | None
    user_text: str
    # Messages the chat had before this run appended its user/inbox turns.
    base_len: int = 0
    # Attachments (public metadata) of the new user message.
    attachments: list[dict[str, Any]] = field(default_factory=list)
    # Inbox mail delivered as user messages at the start of this run.
    inbox: list[dict[str, Any]] = field(default_factory=list)
    start_event: dict[str, Any] | None = None
    start_seq: int = 0
    end_seq: int | None = None
    status: str | None = None  # completed | cancelled | error, once ended
    cancel: threading.Event = field(default_factory=threading.Event)
    pending_decisions: set[str] = field(default_factory=set)
    # How the run went (model, stop_reason, last usage) → ``meta.last_run``.
    outcome: dict[str, Any] = field(default_factory=dict)

    @property
    def ended(self) -> bool:
        return self.end_seq is not None


@dataclass
class _ChatState:
    cond: threading.Condition = field(default_factory=threading.Condition)
    seq: int = 0
    # Buffered events of the last two runs; seqs are contiguous.
    events: list[dict[str, Any]] = field(default_factory=list)
    runs: list[_Run] = field(default_factory=list)  # oldest first, at most 2
    active: _Run | None = None
    starting: bool = False  # slot reserved while the run is being prepared
    status: str = "idle"
    project_id: str | None = None  # as of the latest run


class RunManager:
    """Owns every server-side run of one server process."""

    def __init__(
        self,
        *,
        chat_store: ChatStore,
        default_workspace: Path,
        projects: Any | None = None,
        agent_pool: AgentPool | None = None,
        bus: EventBus | None = None,
        indexer: Callable[[Chat, list[Any]], None] | None = index_new_messages_async,
        max_events: int = 20_000,
        max_idle_buffers: int = 32,
        flush_interval: float = FLUSH_INTERVAL,
    ) -> None:
        self.chat_store = chat_store
        self.default_workspace = Path(default_workspace)
        self.projects = projects
        self.agent_pool = agent_pool or default_agent_pool()
        self.bus = bus or EventBus()
        self.indexer = indexer
        self.max_events = max(100, int(max_events))
        # Finished runs stay replayable for the most recently active idle
        # chats only; older ones answer ``idle`` (their history is on disk),
        # so memory doesn't grow with every chat the server ever ran.
        self.max_idle_buffers = max(1, int(max_idle_buffers))
        self.flush_interval = flush_interval
        self._states: dict[str, _ChatState] = {}
        self._states_lock = threading.Lock()
        self._idle_buffers: OrderedDict[str, None] = OrderedDict()
        self._threads: dict[str, threading.Thread] = {}

    # ── public API ────────────────────────────────────────────────────

    def status(self, chat_id: str) -> str:
        state = self._states.get(chat_id)
        return state.status if state is not None else "idle"

    # SessionHost protocol (codeagents.core.sessions)
    session_status = status

    def statuses(self) -> dict[str, str]:
        with self._states_lock:
            items = list(self._states.items())
        return {chat_id: state.status for chat_id, state in items}

    def status_snapshot(self) -> list[dict[str, Any]]:
        """``session_status`` events for every chat that is not idle."""
        with self._states_lock:
            items = list(self._states.items())
        return [
            {
                "type": "session_status",
                "chat_id": chat_id,
                "project_id": state.project_id,
                "status": state.status,
            }
            for chat_id, state in items
            if state.status != "idle"
        ]

    def is_active(self, chat_id: str) -> bool:
        state = self._states.get(chat_id)
        if state is None:
            return False
        with state.cond:
            return state.active is not None or state.starting

    def start_run(
        self,
        chat_id: str,
        *,
        text: str | None = None,
        mode: str | None = None,
        model: str | None = None,
        attachments: list[str] | None = None,
        rerun_index: int | None = None,
    ) -> dict[str, str]:
        """Append the user message (plus unread inbox mail) and start a run.

        ``attachments`` are ids from ``POST /chats/{id}/attachments``; each
        becomes an :class:`~codeagents.core.schemas.AudioContent` after the
        text of the new user message.

        ``rerun_index`` instead runs the stored user message with that
        ``index`` again: every message after it is dropped and nothing is
        appended (``text``/``attachments`` are ignored; unread inbox mail
        waits for the next regular run).

        Raises :class:`ChatBusyError` if the chat has an active run,
        :class:`~codeagents.stores.chat.ChatNotFoundError` if it doesn't
        exist, :class:`MessageNotFoundError` for an unknown ``rerun_index``
        and ``ValueError`` for bad input (unknown mode or attachment,
        nothing to say, ``rerun_index`` not a user message).
        """
        validate_chat_id(chat_id)
        if mode is not None and mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {', '.join(VALID_MODES)}")
        if text is not None and not isinstance(text, str):
            raise ValueError("text must be a string")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ValueError("model must be a non-empty string")
        if attachments is not None and (
            not isinstance(attachments, list) or not all(isinstance(a, str) for a in attachments)
        ):
            raise ValueError("attachments must be a list of attachment ids")
        if rerun_index is not None and (isinstance(rerun_index, bool) or not isinstance(rerun_index, int)):
            raise ValueError("rerun_index must be an integer")
        state = self._state(chat_id)
        with state.cond:
            # Reserve the slot before any I/O so two concurrent POSTs can't
            # both get past this check.
            if state.active is not None or state.starting:
                raise ChatBusyError(chat_id)
            state.starting = True
        with self._states_lock:
            self._idle_buffers.pop(chat_id, None)  # busy chats are never retired
        try:
            if rerun_index is not None:
                chat, run = self._prepare_rerun(chat_id, rerun_index, mode=mode, model=model)
            else:
                chat, run = self._prepare(
                    chat_id, text=text, mode=mode, model=model, attachments=attachments or []
                )
            agent = self.agent_pool.get(run.workspace, chat_id, pin=True)
        except BaseException:
            with state.cond:
                state.starting = False
                state.cond.notify_all()
            raise

        start_row: dict[str, Any] = {
            "type": "run_start",
            "user_text": run.user_text,
            "mode": run.mode,
            "model": run.model,
        }
        if run.inbox:
            start_row["inbox"] = run.inbox
        if run.attachments:
            start_row["attachments"] = run.attachments
        with state.cond:
            state.starting = False
            state.active = run
            state.project_id = run.project_id
            state.runs.append(run)
            if len(state.runs) > 2:
                state.runs = state.runs[-2:]
            run.start_event = self._append_locked(state, run, start_row)
            run.start_seq = run.start_event["seq"]
            self._trim_locked(state)
            state.status = "running"
            state.cond.notify_all()
        self._publish_status(chat_id, run.project_id, "running")
        self._publish_chat_updated(chat)

        thread = threading.Thread(
            target=self._run_thread,
            args=(state, run, chat, agent),
            name=f"run-{run.run_id}",
            daemon=True,
        )
        self._threads[chat_id] = thread
        thread.start()
        return {"run_id": run.run_id, "chat_id": chat_id}

    def start_inbox_run(self, chat_id: str) -> dict[str, str]:
        """SessionHost: start a run whose only input is the unread inbox."""
        return self.start_run(chat_id, text=None)

    def set_transcript(
        self,
        chat_id: str,
        message_index: int,
        transcript: str,
        *,
        attachment_id: str | None = None,
    ) -> UserMessage:
        """Replace the transcript of a recording in a stored user message.

        The recording stays attached; the content item gets
        ``meta.transcript_edited`` (and the speech-to-text original in
        ``meta.transcript_original``), so every model gets the corrected
        text — models that listen next to the recording. The attachment's
        own metadata is updated too, so re-attaching it reuses the fix.
        ``attachment_id`` picks the recording when the message has several.

        Refused (:class:`ChatBusyError`) while a run is active: the run owns
        the message list and would write the old transcript back.
        """
        validate_chat_id(chat_id)
        if isinstance(message_index, bool) or not isinstance(message_index, int):
            raise ValueError("message index must be an integer")
        text = transcript.strip() if isinstance(transcript, str) else ""
        if not text:
            raise ValueError("transcript must be a non-empty string")
        state = self._state(chat_id)
        with state.cond:
            if state.active is not None or state.starting:
                raise ChatBusyError(chat_id)
            state.starting = True  # hold the slot: no run may start mid-edit
        edited: dict[str, Any] = {}
        try:

            def _apply(chat: Chat) -> Chat:
                pos = _user_message_position(chat, message_index)
                message = chat.messages[pos]
                slot = _recording_slot(message, message_index, attachment_id)
                content = message.content[slot]
                meta = dict(content.meta or {})
                if not meta.get("transcript_edited"):
                    meta["transcript_original"] = content.audio
                meta["transcript_edited"] = True
                items = list(message.content)
                items[slot] = content.model_copy(update={"audio": text, "meta": meta})
                messages = list(chat.messages)
                messages[pos] = message.model_copy(update={"content": items})
                edited.update(message=messages[pos], content=items[slot])
                return Chat(id=chat.id, messages=messages, meta=chat.meta, functions=chat.functions)

            chat = self.chat_store.mutate(chat_id, _apply)
        finally:
            with state.cond:
                state.starting = False
                state.cond.notify_all()
        content = edited["content"]
        if content.attachment_id and (content.base or "chat") == "chat":
            try:
                save_attachment_transcript(
                    chat_attachments_dir(self.chat_store.root, chat_id),
                    content.attachment_id,
                    {"text": text, "engine": "user"},
                )
            except Exception:
                pass  # the chat has the fix; the attachment copy is a cache
        self._publish_chat_updated(chat)
        return edited["message"]

    def publish_inbox(self, *, chat_id: str, from_chat_id: str, preview: str) -> None:
        self.bus.publish(
            {
                "type": "inbox",
                "chat_id": chat_id,
                "from_chat_id": from_chat_id,
                "preview": preview,
            }
        )

    def cancel(self, chat_id: str) -> bool:
        """Ask the active run to stop; ``True`` if there was one.

        The run stops at its next event (the generator is closed on the run
        thread). A pending tool approval is rejected so a run blocked on it
        wakes up immediately.
        """
        state = self._states.get(chat_id)
        if state is None:
            return False
        with state.cond:
            run = state.active
            if run is None or run.ended:
                return False
            run.cancel.set()
            pending = list(run.pending_decisions)
        for decision_id in pending:
            submit_confirmation(decision_id, False)
        return True

    def wait_idle(self, chat_id: str, timeout: float = 10.0) -> bool:
        """Block until ``chat_id`` has no active run (tests / shutdown)."""
        state = self._states.get(chat_id)
        if state is None:
            return True
        deadline = time.monotonic() + timeout
        with state.cond:
            while state.active is not None or state.starting:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                state.cond.wait(remaining)
        thread = self._threads.get(chat_id)
        if thread is not None:
            thread.join(max(0.0, deadline - time.monotonic()))
        return True

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._states_lock:
            chat_ids = list(self._states)
        for chat_id in chat_ids:
            self.cancel(chat_id)
        for chat_id in chat_ids:
            self.wait_idle(chat_id, timeout=timeout)

    def iter_events(
        self,
        chat_id: str,
        after: int = 0,
        *,
        should_stop: Callable[[], bool] | None = None,
        poll: float = 1.0,
    ) -> Iterator[dict[str, Any]]:
        """Replay events with ``seq > after``, then follow the run live.

        * Cursor inside the previous run (client missed its end): replay
          that run's tail and stop after its ``run_end``. If that tail was
          trimmed from the buffer, continue with the latest run instead.
        * Otherwise follow the current (or most recent) run and stop after
          its ``run_end``.
        * Nothing to replay and nothing running: a single ``idle`` event.

        ``should_stop`` is polled every ``poll`` seconds while waiting so a
        disconnected client frees its thread.
        """
        state = self._state(chat_id)
        cursor = max(0, int(after))
        with state.cond:
            while True:
                if cursor > state.seq:
                    # Stale cursor (server restarted since the client saw it).
                    cursor = 0 if (state.active is not None or state.starting) else state.seq
                target = self._pick_run_locked(state, cursor)
                if target is not None or not state.starting:
                    break
                # A run is being prepared; its run_start is moments away.
                if should_stop is not None and should_stop():
                    return
                state.cond.wait(poll)
            caught_up = target is None or (
                target.end_seq is not None and cursor >= target.end_seq
            )
            idle_seq = state.seq
        if caught_up or target is None:
            yield {"type": "idle", "seq": idle_seq}
            return

        while True:
            with state.cond:
                batch = self._slice_locked(state, target, cursor)
                while not batch and not target.ended:
                    if should_stop is not None and should_stop():
                        return
                    state.cond.wait(poll)
                    batch = self._slice_locked(state, target, cursor)
                if not batch:
                    # The rest of an ended run was trimmed away (a long newer
                    # run pushed it out, or the idle buffer was retired). Go on
                    # with the latest run; with nothing left, say idle — a
                    # stream without run_end/idle makes clients retry forever.
                    latest = state.runs[-1] if state.runs else None
                    idle_seq = state.seq
            if not batch:
                if latest is not None and latest is not target:
                    target = latest
                    continue
                yield {"type": "idle", "seq": idle_seq}
                return
            for event in batch:
                yield event
                cursor = event["seq"]
                if event.get("type") == "run_end":
                    return

    # ── internals: run lifecycle ──────────────────────────────────────

    def _state(self, chat_id: str) -> _ChatState:
        with self._states_lock:
            state = self._states.get(chat_id)
            if state is None:
                state = self._states[chat_id] = _ChatState()
            return state

    def _prepare(
        self,
        chat_id: str,
        *,
        text: str | None,
        mode: str | None,
        model: str | None,
        attachments: list[str] | None = None,
    ) -> tuple[Chat, _Run]:
        """Append inbox mail + the user message to the stored chat (atomically)."""
        resolved: dict[str, Any] = {}
        directory = chat_attachments_dir(self.chat_store.root, chat_id)

        def _apply(chat: Chat) -> Chat:
            meta = dict(chat.meta or {})
            run_mode = mode or str(meta.get("mode") or "agent")
            if run_mode == "general" or run_mode not in VALID_MODES:
                run_mode = "agent"
            run_model = model or meta.get("last_model") or None
            unread, meta = take_unread_inbox(meta)
            user_text = (text or "").strip()
            files = [load_attachment(directory, a) for a in dict.fromkeys(attachments or [])]
            if not unread and not user_text and not files:
                raise ValueError("text is required")
            messages = list(chat.messages)
            for item in unread:
                messages.append(
                    UserMessage(
                        index=len(messages),
                        content=[
                            TextContent(
                                text=format_inbox_message(item),
                                meta={
                                    "inbox": {
                                        "from_chat_id": item.get("from_chat_id"),
                                        "from_title": item.get("from_title"),
                                        "ts": item.get("ts"),
                                    }
                                },
                            )
                        ],
                    )
                )
            if user_text or files:
                content: list[Any] = [TextContent(text=text or "")] if user_text else []
                content.extend(audio_content_from_attachment(item) for item in files)
                messages.append(UserMessage(index=len(messages), content=content))
            meta["mode"] = run_mode
            if run_model:
                meta["last_model"] = run_model
            workspace = self._workspace_for(meta)
            meta.setdefault("workspace", str(workspace))
            resolved.update(
                base_len=len(chat.messages),
                mode=run_mode,
                model=run_model,
                workspace=workspace,
                user_text=(
                    (text or "") if user_text or files else format_inbox_message(unread[-1])
                ),
                attachments=[public_attachment(item) for item in files],
                inbox=[
                    {
                        "from_chat_id": item.get("from_chat_id"),
                        "from_title": item.get("from_title"),
                        "text": item.get("text"),
                    }
                    for item in unread
                ],
                project_id=meta.get("project_id") or None,
                task=run_model or str(meta.get("task") or "general"),
            )
            return Chat(id=chat.id, messages=messages, meta=meta, functions=chat.functions)

        chat = self.chat_store.mutate(chat_id, _apply)
        run = _Run(
            run_id=f"r_{uuid.uuid4().hex[:12]}",
            chat_id=chat_id,
            project_id=resolved["project_id"],
            workspace=resolved["workspace"],
            task=resolved["task"],
            mode=resolved["mode"],
            model=resolved["model"],
            user_text=resolved["user_text"],
            base_len=resolved["base_len"],
            inbox=resolved["inbox"],
            attachments=resolved["attachments"],
        )
        return chat, run

    def _prepare_rerun(
        self,
        chat_id: str,
        message_index: int,
        *,
        mode: str | None,
        model: str | None,
    ) -> tuple[Chat, _Run]:
        """Cut the stored chat right after user message ``message_index``."""
        resolved: dict[str, Any] = {}
        directory = chat_attachments_dir(self.chat_store.root, chat_id)

        def _apply(chat: Chat) -> Chat:
            pos = _user_message_position(chat, message_index)
            message = chat.messages[pos]
            meta = dict(chat.meta or {})
            run_mode = mode or str(meta.get("mode") or "agent")
            if run_mode == "general" or run_mode not in VALID_MODES:
                run_mode = "agent"
            run_model = model or meta.get("last_model") or None
            meta["mode"] = run_mode
            if run_model:
                meta["last_model"] = run_model
            workspace = self._workspace_for(meta)
            meta.setdefault("workspace", str(workspace))
            resolved.update(
                base_len=pos,
                mode=run_mode,
                model=run_model,
                workspace=workspace,
                user_text="\n\n".join(
                    c.text for c in message.content if isinstance(c, TextContent)
                ),
                attachments=[
                    _public_recording(directory, c)
                    for c in message.content
                    if isinstance(c, AudioContent) and c.path and c.attachment_id
                ],
                project_id=meta.get("project_id") or None,
                task=run_model or str(meta.get("task") or "general"),
            )
            return Chat(
                id=chat.id,
                messages=list(chat.messages[: pos + 1]),
                meta=meta,
                functions=chat.functions,
            )

        chat = self.chat_store.mutate(chat_id, _apply)
        _forget_embeddings(self.chat_store.root / chat_id, message_index + 1)
        run = _Run(
            run_id=f"r_{uuid.uuid4().hex[:12]}",
            chat_id=chat_id,
            project_id=resolved["project_id"],
            workspace=resolved["workspace"],
            task=resolved["task"],
            mode=resolved["mode"],
            model=resolved["model"],
            user_text=resolved["user_text"],
            base_len=resolved["base_len"],
            attachments=resolved["attachments"],
        )
        return chat, run

    def workspace_for_chat(self, chat_id: str) -> Path:
        """Workspace a run of ``chat_id`` would use (raises ChatNotFoundError)."""
        chat = self.chat_store.load(validate_chat_id(chat_id))
        return Path(self._workspace_for(dict(chat.meta or {}))).expanduser().resolve()

    def _workspace_for(self, meta: dict[str, Any]) -> Path:
        """Chat's own workspace → its project's root → the server's pinned root."""
        raw = meta.get("workspace")
        if isinstance(raw, str) and raw:
            return Path(raw)
        project_id = meta.get("project_id")
        if project_id and self.projects is not None:
            project = self.projects.find(str(project_id))
            if project is not None:
                return Path(project.root)
        return self.default_workspace

    def _run_thread(self, state: _ChatState, run: _Run, chat: Chat, agent: Any) -> None:
        status = "completed"
        log: list[dict[str, Any]] = []  # compacted events for persistence
        last_flush = time.monotonic()
        gen = None
        _set_should_stop(agent, run.cancel.is_set)
        try:
            if run.cancel.is_set():
                status = "cancelled"
            else:
                gen = agent.complete_chat_stream(chat, task=run.task)
                for event in gen:
                    row = event if isinstance(event, dict) else stream_event_to_json(event)
                    append_compact(log, row)
                    self._emit(state, run, row)
                    _note_outcome(run.outcome, row)
                    etype = row.get("type")
                    if etype == "done" and row.get("stop_reason") in ("error", "stalled"):
                        status = "error"
                    if run.cancel.is_set():
                        status = "cancelled"
                        break
                    now = time.monotonic()
                    if etype in BOUNDARY_TYPES or now - last_flush >= self.flush_interval:
                        self._persist(run, chat, log, agent)
                        last_flush = now
        except Exception as exc:  # the agent loop itself blew up
            status = "error"
            row = {"type": "error", "message": str(exc) or exc.__class__.__name__}
            append_compact(log, row)
            self._emit(state, run, row)
        finally:
            if gen is not None:
                try:
                    gen.close()  # GeneratorExit inside the agent loop
                except Exception:
                    pass
            _set_should_stop(agent, None)
            saved = self._persist(
                run, chat, log, agent, final=True, last_run=_last_run(run, status)
            )
            try:
                self.agent_pool.release(run.workspace, run.chat_id)
            except Exception:
                pass
            self._finish(state, run, status, saved)

    def _persist(
        self,
        run: _Run,
        chat: Chat,
        log: list[dict[str, Any]],
        agent: Any,
        *,
        final: bool = False,
        last_run: dict[str, Any] | None = None,
    ) -> Chat | None:
        extra: dict[str, Any] = {"mode": run.mode}
        if run.model and run.model.strip().lower() in AUTO_ALIASES:
            extra["last_model"] = run.model  # the chat stays on "auto"
        if last_run:
            extra["last_run"] = last_run
        try:
            saved, new_messages = persist_run(
                self.chat_store, chat, log, agent=agent, extra_meta=extra
            )
        except Exception:
            # Persistence must never kill a run; the next flush retries.
            return None
        if final and saved is not None and self.indexer is not None:
            try:
                self.indexer(saved, [*chat.messages[run.base_len :], *new_messages])
            except Exception:
                pass
        return saved

    def _finish(self, state: _ChatState, run: _Run, status: str, saved: Chat | None) -> None:
        new_status = "error" if status == "error" else "idle"
        with state.cond:
            run.status = status
            event = self._append_locked(state, run, {"type": "run_end", "status": status})
            run.end_seq = event["seq"]
            run.pending_decisions.clear()
            if state.active is run:
                state.active = None
            state.status = new_status
            self._trim_locked(state)
            state.cond.notify_all()
        self._retire_idle_buffers(run.chat_id)
        self._publish_status(run.chat_id, run.project_id, new_status)
        if saved is not None:
            self._publish_chat_updated(saved)

    def _retire_idle_buffers(self, chat_id: str) -> None:
        """Mark ``chat_id`` most recently idle; drop the oldest idle buffers."""
        with self._states_lock:
            self._idle_buffers.pop(chat_id, None)
            self._idle_buffers[chat_id] = None
            while len(self._idle_buffers) > self.max_idle_buffers:
                old_id, _ = self._idle_buffers.popitem(last=False)
                old = self._states.get(old_id)
                if old is None:
                    continue
                with old.cond:
                    if old.active is None and not old.starting:
                        old.events.clear()
                        old.runs.clear()

    # ── internals: event buffer ───────────────────────────────────────

    def _emit(self, state: _ChatState, run: _Run, row: dict[str, Any]) -> None:
        etype = row.get("type")
        reject = ""
        with state.cond:
            self._append_locked(state, run, row)
            previous = state.status
            if etype == "tool_pending":
                state.status = "awaiting_approval"
                decision_id = str(row.get("decision_id") or "")
                if run.cancel.is_set():
                    # cancel() already ran and could not see this prompt:
                    # answer it ourselves. Decided under the same lock as
                    # cancel() snapshots pending_decisions, so exactly one
                    # of the two answers it.
                    reject = decision_id
                elif decision_id:
                    run.pending_decisions.add(decision_id)
            elif previous == "awaiting_approval":
                state.status = "running"
                run.pending_decisions.clear()
            current = state.status
            self._trim_locked(state)
            state.cond.notify_all()
        if reject:
            submit_confirmation(reject, False)
        if current != previous:
            self._publish_status(run.chat_id, run.project_id, current)

    def _append_locked(
        self, state: _ChatState, run: _Run, row: dict[str, Any]
    ) -> dict[str, Any]:
        state.seq += 1
        event = {"seq": state.seq, "run_id": run.run_id, **row}
        state.events.append(event)
        return event

    def _trim_locked(self, state: _ChatState) -> None:
        # Drop everything older than the oldest retained run…
        if state.runs and state.events:
            floor = state.runs[0].start_seq
            if state.events[0]["seq"] < floor:
                cut = min(floor - state.events[0]["seq"], len(state.events))
                del state.events[:cut]
        # …then enforce the cap in chunks so trimming stays amortised O(1).
        if len(state.events) > self.max_events:
            excess = len(state.events) - self.max_events + max(1, self.max_events // 20)
            del state.events[:excess]

    def _pick_run_locked(self, state: _ChatState, cursor: int) -> _Run | None:
        if not state.runs:
            return None
        for run in state.runs[:-1]:
            if run.ended and run.start_seq <= cursor < (run.end_seq or 0):
                return run
        return state.runs[-1]

    def _slice_locked(
        self, state: _ChatState, run: _Run, cursor: int
    ) -> list[dict[str, Any]]:
        hi = run.end_seq if run.end_seq is not None else state.seq
        lo = max(cursor + 1, run.start_seq)
        if lo > hi:
            return []
        out: list[dict[str, Any]] = []
        first = state.events[0]["seq"] if state.events else state.seq + 1
        if lo == run.start_seq and run.start_event is not None and first > run.start_seq:
            # run_start was trimmed from the buffer; it is pinned on the run.
            out.append(run.start_event)
            lo += 1
        lo = max(lo, first)
        if lo <= hi:
            out.extend(state.events[lo - first : hi - first + 1])
        return out

    # ── internals: status bus ─────────────────────────────────────────

    def _publish_status(self, chat_id: str, project_id: str | None, status: str) -> None:
        self.bus.publish(
            {
                "type": "session_status",
                "chat_id": chat_id,
                "project_id": project_id,
                "status": status,
            }
        )

    def _publish_chat_updated(self, chat: Chat) -> None:
        meta = chat.meta or {}
        self.bus.publish(
            {
                "type": "chat_updated",
                "chat_id": chat.id,
                "project_id": meta.get("project_id") or None,
                "title": meta.get("title") or "",
            }
        )


__all__ = [
    "AgentPool",
    "EventBus",
    "MessageNotFoundError",
    "RunManager",
    "VALID_MODES",
    "default_agent_pool",
]
