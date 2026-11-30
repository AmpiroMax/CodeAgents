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

from concurrent.futures import CancelledError

import logging
import queue
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from codeagents.core.chat_attachments import (
    audio_content_from_attachment,
    chat_attachments_dir,
    load_attachment,
    public_attachment,
    save_attachment_transcript,
)
from codeagents.core.permissions import LivePermissions, PermissionLevel
from codeagents.core.routing import cancel_confirmation
from codeagents.core.cancellation import run_cancelled
from codeagents.core.loop.driver import handoff_after_step
from codeagents.core.runtime.activation_capture import (
    CHAT_ACTIVATION_CAPTURE_KEY,
    ActivationCapture,
    read_activation_capture,
)
from codeagents.core.runtime.reasoning import CHAT_REASONING_KEY, live_reasoning
from codeagents.core.runtime.router import AUTO_ALIASES
from codeagents.core.modes import PUBLIC_MODES, normalize_mode
from codeagents.observability.inference_progress import publish_inference_progress
from codeagents.observability.observation_history import ObservationHistory
from codeagents.core.conversation.written_plan import save_written_plan
from codeagents.tools.plans import PLAN_MUTATIONS
from codeagents.stores.plan import PlanStore, default_plans_dir
from codeagents.core.schemas import AssistantMessage, AudioContent, Chat, TextContent, UserMessage
from codeagents.core.sessions import (
    ChatBusyError,
    format_inbox_message,
    take_unread_inbox,
)
from codeagents.core.stream_events import stream_event_to_json
from codeagents.platform.filelock import LockBusyError, try_lock
from codeagents.core.workspace import Workspace
from codeagents.stores.chat import ChatNotFoundError, ChatStore, validate_chat_id
from codeagents.surfaces.http.followups import fork_chat
from codeagents.surfaces.http.persistence import (
    drop_previous_schema_names,
    messages_from_events,
    BOUNDARY_TYPES,
    FLUSH_INTERVAL,
    IN_FLIGHT_RUN_KEY,
    INFERENCE_NOTICE_LIMIT,
    INFERENCE_USAGE_LIMIT,
    append_compact,
    first_tool_timing,
    index_new_messages_async,
    inference_notice,
    inference_usage,
    mark_interrupted_thinking,
    persist_run,
)

VALID_MODES = PUBLIC_MODES


def _load_submitted_audio(directory: Path, attachment_id: str) -> dict[str, Any]:
    meta = load_attachment(directory, attachment_id)
    if meta.get("kind", "audio") != "audio":
        raise ValueError("Only audio attachments can be submitted with a message.")
    return meta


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


class StaleRunError(RuntimeError):
    """The run selected by a conditional submission no longer owns the slot."""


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


def _remember_usage(run: _Run, seq: int, usage: dict[str, Any]) -> None:
    run.outcome["usage"] = usage
    model = run.inference_model or run.model
    drop_previous_schema_names(run.inference_usage)
    run.inference_usage.append({
        "run_id": run.run_id, "seq": seq,
        "model": model[:512] if isinstance(model, str) else None,
        "usage": usage,
    })


def _note_outcome(run: _Run, row: dict[str, Any]) -> None:
    """Collect the run outcome and bounded inference events for the next save."""
    outcome = run.outcome
    etype = row.get("type")
    if etype == "model_info" and row.get("model"):
        outcome["model"] = row["model"]
        run.inference_model = row["model"]
    elif etype == "inference_progress" and row.get("model"):
        previous = run.inference_pending
        phase = row.get("phase")
        if phase in ("waiting", "preparing"):
            run.inference_tool_sample_seq = None
        run.inference_model = row["model"]
        started = row.get("request_started_epoch_ms")
        if (phase == "decoding" and started is not None and previous
                and previous.get("request_started_epoch_ms") == started and previous.get("model") == row["model"]
                and previous.get("tool_schema_names")):
            row = {**row, "tool_schema_names": previous["tool_schema_names"]}
        timing = first_tool_timing(row)
        if phase == "decoding" and timing and run.inference_tool_sample_seq is None:
            # Save the observed timing before arguments or usage arrive.
            # Provider usage will replace this sample for the same request.
            prompt = row.get("estimated_prompt_tokens", 0)
            output = row.get("estimated_output_tokens", 0)
            run.inference_tool_sample_seq = row["seq"]
            _remember_usage(run, row["seq"], inference_usage({
                **timing, "estimated": True,
                "prompt_tokens": prompt, "completion_tokens": output,
                "total_tokens": prompt + output, "context_window": row.get("context_window"),
            }))
        run.inference_pending = row if (
            phase in ("waiting", "decoding")
            and (row.get("estimated_prompt_tokens") or row.get("tool_schema_names") or timing)
        ) else None
    elif etype == "error" and row.get("message"):
        outcome["error_message"] = str(row["message"])[:2000]
    elif etype == "context_usage":
        if run.inference_pending and (names := run.inference_pending.get("tool_schema_names")):
            row = {**row, "tool_schema_names": names}
        run.inference_pending = None
        usage = inference_usage(row)
        if usage:
            if run.inference_tool_sample_seq is not None:
                run.inference_usage.pop()
                run.inference_tool_sample_seq = None
            _remember_usage(run, row["seq"], usage)
    elif etype == "notice":
        message = inference_notice(row)
        if message:
            run.inference_notices.append({
                "run_id": run.run_id, "seq": row["seq"], "message": message,
            })
    elif etype == "done":
        outcome["stop_reason"] = row.get("stop_reason") or "completed"
        if row.get("model"):
            outcome.setdefault("model", row["model"])


def _in_flight(
    run_id: str, output_start: int, permission_level: str, model: str | None = None
) -> dict[str, Any]:
    return {
        "run_id": run_id, "model": model, "output_start": output_start,
        "permission_level": permission_level,
    }


def _effective_permission(level: str | None, mode: str) -> str:
    return (level or "default") if mode == "agent" else "default"


def _previous_minimal(meta: dict[str, Any], *, output_start: int | None = None) -> bool:
    previous = meta.get(IN_FLIGHT_RUN_KEY, meta.get("last_run"))
    return (
        isinstance(previous, dict)
        and previous.get("permission_level") == "minimal"
        and (output_start is None or previous.get("output_start") == output_start)
    )


def _last_run(run: _Run, status: str) -> dict[str, Any]:
    """``meta.last_run``: how the chat's latest run ended (GUI banner and
    speed/context line after a reload)."""
    out: dict[str, Any] = {
        "run_id": run.run_id,
        "status": status,
        "permission_level": run.permissions.level,
        "output_start": run.output_start,
        "ended_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if status == "error" and run.outcome.get("error_message"):
        out["error_message"] = run.outcome["error_message"]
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
    reasoning_updates: dict[str, str | None] = field(default_factory=dict)
    activation_capture: ActivationCapture = field(default_factory=ActivationCapture)
    permissions: LivePermissions = field(default_factory=lambda: LivePermissions("default"))
    output_start: int = 0
    # Messages the chat had before this run appended its user/inbox turns.
    base_len: int = 0
    interrupted_run: dict[str, Any] | None = None
    # Attachments (public metadata) of the new user message.
    attachments: list[dict[str, Any]] = field(default_factory=list)
    # Inbox mail delivered as user messages at the start of this run.
    inbox: list[dict[str, Any]] = field(default_factory=list)
    start_event: dict[str, Any] | None = None
    history: Chat | None = None
    log: list[dict[str, Any]] = field(default_factory=list)
    start_seq: int = 0
    end_seq: int | None = None
    status: str | None = None  # completed | cancelled | error, once ended
    cancel: threading.Event = field(default_factory=threading.Event)
    pending_decisions: set[str] = field(default_factory=set)
    # How the run went (model, stop_reason, last usage) → ``meta.last_run``.
    outcome: dict[str, Any] = field(default_factory=dict)
    observations: ObservationHistory = field(default_factory=ObservationHistory)
    inference_model: str | None = None
    inference_pending: dict[str, Any] | None = None
    inference_tool_sample_seq: int | None = None
    inference_usage: deque[dict[str, Any]] = field(
        default_factory=lambda: deque(maxlen=INFERENCE_USAGE_LIMIT)
    )
    inference_notices: deque[dict[str, Any]] = field(
        default_factory=lambda: deque(maxlen=INFERENCE_NOTICE_LIMIT)
    )

    @property
    def ended(self) -> bool:
        return self.end_seq is not None


@dataclass
class _Submission:
    text: str | None
    mode: str | None
    model: str | None
    attachments: list[str]
    permission_level: str | None = None
    after_step_of: str | None = None
    run_id: str = field(default_factory=lambda: f"r_{uuid.uuid4().hex[:12]}")
    cancel: threading.Event = field(default_factory=threading.Event)
    reasoning_updates: dict[str, str | None] = field(default_factory=dict)
    activation_capture: ActivationCapture | None = None


@dataclass
class _ChatState:
    cond: threading.Condition = field(default_factory=threading.Condition)
    seq: int = 0
    # Buffered events of the last two runs; seqs are contiguous.
    events: list[dict[str, Any]] = field(default_factory=list)
    runs: list[_Run] = field(default_factory=list)  # oldest first, at most 2
    active: _Run | None = None
    queued: deque[_Submission] = field(default_factory=deque)
    preparing: _Submission | None = None
    editing: bool = False
    status: str = "idle"
    project_id: str | None = None  # as of the latest run

    @property
    def starting(self) -> bool:
        return self.preparing is not None or self.editing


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
        self._stopping = threading.Event()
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

    def update_reasoning(self, chat_id: str, key: str, effort: str | None, *, default: str | None) -> None:
        state = self._state(validate_chat_id(chat_id))

        def apply(chat: Chat) -> Chat:
            meta = dict(chat.meta)
            preferences = meta.get(CHAT_REASONING_KEY)
            preferences = dict(preferences) if isinstance(preferences, dict) else {}
            if effort is None:
                preferences.pop(key, None)
            else:
                preferences[key] = effort
            if preferences:
                meta[CHAT_REASONING_KEY] = preferences
            else:
                meta.pop(CHAT_REASONING_KEY, None)
            return chat.model_copy(update={"meta": meta})

        with state.cond:
            chat = self.chat_store.mutate(chat_id, apply)
            for target in (state.preparing, state.active):
                if target is not None:
                    target.reasoning_updates[key] = effort if effort is not None else default
            self._publish_chat_updated(chat)

    def update_activation_capture(self, chat_id: str, **changes: Any) -> Chat:
        if not self.chat_store.exists(chat_id):
            raise ChatNotFoundError(chat_id)
        state = self._state(chat_id)

        def apply(chat: Chat) -> Chat:
            preference = replace(ActivationCapture.from_meta(chat.meta), **changes)
            meta = {
                **chat.meta,
                CHAT_ACTIVATION_CAPTURE_KEY: {"enabled": preference.enabled, "layer": preference.layer},
            }
            return chat.model_copy(update={"meta": meta})

        with state.cond:
            chat = self.chat_store.mutate(chat_id, apply)
            preference = ActivationCapture.from_meta(chat.meta)
            if state.preparing is not None:
                state.preparing.activation_capture = preference
            if state.active is not None:
                state.active.activation_capture = preference
            self._publish_chat_updated(chat)
        return chat

    def start_run(
        self,
        chat_id: str,
        *,
        text: str | None = None,
        mode: str | None = None,
        model: str | None = None,
        attachments: list[str] | None = None,
        rerun_index: int | None = None,
        when_busy: str = "reject",
        expected_run_id: str | None = None,
        permission_level: str | None = None,
    ) -> dict[str, Any]:
        """Append the user message (plus unread inbox mail) and start a run.

        ``attachments`` are ids from ``POST /chats/{id}/attachments``; each
        becomes an :class:`~codeagents.core.schemas.AudioContent` after the
        text of the new user message.

        ``rerun_index`` instead runs the stored user message with that
        ``index`` again: every message after it is dropped and nothing is
        appended (``text``/``attachments`` are ignored; unread inbox mail
        waits for the next regular run).

        A busy chat queues ``interrupt`` and stops the current turn,
        queues ``after_step`` for a tool-batch boundary, accepts ``after``
        into its in-memory FIFO, or forks a live snapshot for ``parallel``.
        A mismatched ``expected_run_id`` raises :class:`StaleRunError`.

        Raises :class:`ChatBusyError` for a conflicting request,
        :class:`~codeagents.stores.chat.ChatNotFoundError` if it doesn't
        exist, :class:`MessageNotFoundError` for an unknown ``rerun_index``
        and ``ValueError`` for bad input (unknown mode or attachment,
        nothing to say, ``rerun_index`` not a user message).
        """
        validate_chat_id(chat_id)
        if mode is not None:
            mode = normalize_mode(mode)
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
        if expected_run_id is not None and (not isinstance(expected_run_id, str) or not expected_run_id.strip()):
            raise ValueError("expected_run_id must be a non-empty string")
        if when_busy not in ("parallel", "after", "reject", "interrupt", "after_step"):
            raise ValueError("unknown when_busy option")
        if permission_level not in (None, "minimal", "default", "full_access"):
            raise ValueError("unknown permission_level option")
        state = self._state(chat_id)
        message = _Submission(text, mode, model, list(attachments or []),
                              permission_level=permission_level)
        snapshot = None
        with state.cond:
            if state.editing or self._stopping.is_set():
                raise ChatBusyError(chat_id)
            active = state.active
            current = active or state.preparing
            if expected_run_id is not None and (current is None or current.run_id != expected_run_id):
                raise StaleRunError(expected_run_id)
            if current is None:
                state.preparing = message
            elif when_busy in {"after", "interrupt", "after_step"} and rerun_index is None:
                if not (text or "").strip() and not message.attachments:
                    raise ValueError("text is required")
                if not self.chat_store.exists(chat_id):
                    raise ChatNotFoundError(chat_id)
                directory = chat_attachments_dir(self.chat_store.root, chat_id)
                for key in dict.fromkeys(message.attachments):
                    _load_submitted_audio(directory, key)
                if when_busy == "after_step":
                    message.after_step_of = current.run_id
                state.queued.append(message)
                if when_busy == "interrupt":
                    # Target the run observed during admission, never its successor.
                    self.cancel(chat_id, current.run_id)
                return {"run_id": message.run_id, "chat_id": chat_id, "queued": True}
            elif when_busy == "parallel" and active and active.history and rerun_index is None:
                snapshot = active.history, list(active.log)
            else:
                raise ChatBusyError(chat_id)
        if snapshot is None:
            with self._states_lock:
                self._idle_buffers.pop(chat_id, None)
            try:
                self._start_reserved(state, chat_id, message, rerun_index)
            except BaseException:
                with state.cond:
                    next_message = self._reserve_next_locked(state)
                self._start_queued(state, chat_id, next_message)
                raise
            return {"run_id": message.run_id, "chat_id": chat_id}

        base, rows = snapshot
        partial, _ = messages_from_events(rows, start_index=len(base.messages))
        source = base.model_copy(update={"messages": [*base.messages, *partial]})
        child = fork_chat(self.chat_store, source, text or "", message.attachments)
        try:
            return self.start_run(child.id, text=text, mode=mode, model=model, attachments=attachments,
                                  permission_level=permission_level)
        except Exception:
            self.chat_store.delete(child.id)
            raise

    def _start_reserved(
        self, state: _ChatState, chat_id: str, message: _Submission, rerun_index: int | None = None
    ) -> None:
        lease = ExitStack()
        try:
            lease.enter_context(self.lock_chat_run(chat_id))
            self._launch_reserved(state, chat_id, message, rerun_index, lease)
        except BaseException:
            lease.close()
            raise

    @contextmanager
    def lock_chat_run(self, chat_id: str) -> Iterator[None]:
        # Keep the lock inode outside the deletable per-chat directory.
        # Every API using this store must lock before looking for an orphan.
        path = self.chat_store.root / ".run-locks" / validate_chat_id(chat_id)
        with ExitStack() as stack:
            try:
                stack.enter_context(try_lock(path))
            except LockBusyError as exc:
                raise ChatBusyError(chat_id) from exc
            yield

    def _launch_reserved(
        self, state: _ChatState, chat_id: str, message: _Submission,
        rerun_index: int | None, lease: ExitStack,
    ) -> None:
        if rerun_index is not None:
            chat, run = self._prepare_rerun(chat_id, rerun_index, message)
        else:
            chat, run = self._prepare(chat_id, message)
        if self._stopping.is_set():
            raise ChatBusyError(chat_id)
        agent = self.agent_pool.get(run.workspace, chat_id, pin=True)
        start_row: dict[str, Any] = {
            "type": "run_start",
            "user_text": run.user_text,
            "mode": run.mode,
            "model": run.model,
            "permission_level": run.permissions.level,
        }
        if run.inbox:
            start_row["inbox"] = run.inbox
        if run.attachments:
            start_row["attachments"] = run.attachments
        run.history = chat
        run.cancel = message.cancel
        with state.cond:
            run.reasoning_updates = message.reasoning_updates
            run.activation_capture = message.activation_capture or ActivationCapture.from_meta(chat.meta)
            state.preparing = None
            self._record_start_locked(state, run, start_row)
            self._publish_chat_updated(chat)

            thread = threading.Thread(
                target=self._run_thread,
                args=(state, run, chat, agent, lease),
                name=f"run-{run.run_id}",
                daemon=True,
            )
            self._threads[chat_id] = thread
            thread.start()

    def _record_start_locked(self, state: _ChatState, run: _Run, start_row: dict[str, Any]) -> None:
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
        self._publish_status(run.chat_id, run.project_id, "running")

    def set_run_permissions(self, chat_id: str, run_id: str, level: PermissionLevel) -> None:
        if level not in ("minimal", "default", "full_access"):
            raise ValueError("unknown permission_level option")
        state = self._state(validate_chat_id(chat_id))
        with state.cond:
            run = state.active
            if not run or run.run_id != run_id or run.cancel.is_set():
                raise StaleRunError(chat_id)
            if run.mode != "agent":
                raise ValueError("Only Agent runs have adjustable permissions")
            run.permissions.set(level)
            self._append_locked(state, run, {"type": "permissions_changed", "permission_level": level})
            if run.start_event:
                run.start_event = {**run.start_event, "permission_level": level}
            self._trim_locked(state)
            state.cond.notify_all()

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
            state.editing = True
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

            with self.lock_chat_run(chat_id):
                chat = self.chat_store.mutate(chat_id, _apply)
        finally:
            with state.cond:
                state.editing = False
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

    def cancel(self, chat_id: str, run_id: str | None = None, *, discard_queue: bool = False) -> bool:
        """Remove the specified waiting message or ask the selected run to stop.

        The run stops at its next event (the generator is closed on the run
        thread). A pending tool approval is rejected so a run blocked on it
        wakes up immediately.
        """
        state = self._states.get(chat_id)
        if state is None:
            return False
        with state.cond:
            if discard_queue:
                state.queued.clear()
            elif run_id is not None:
                for message in state.queued:
                    if message.run_id == run_id:
                        state.queued.remove(message)
                        return True
            preparing = state.preparing
            if preparing and (run_id is None or preparing.run_id == run_id):
                preparing.cancel.set()
                return True
            run = state.active
            if run is None or run.ended or (run_id is not None and run.run_id != run_id):
                return False
            run.cancel.set()
            pending = list(run.pending_decisions)
        for decision_id in pending:
            cancel_confirmation(decision_id)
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

    def begin_shutdown(self) -> None:
        """Close admission and stop queue promotion as soon as the app quits."""
        self._stopping.set()

    def shutdown(self, timeout: float = 5.0) -> None:
        self.begin_shutdown()
        with self._states_lock:
            chat_ids = list(self._states)
        for chat_id in chat_ids:
            self.cancel(chat_id, discard_queue=True)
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
                caught_up = target is None or (target.end_seq is not None and cursor >= target.end_seq)
                if not caught_up or not state.starting:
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

    def _prepare(self, chat_id: str, submission: _Submission) -> tuple[Chat, _Run]:
        """Append inbox mail + the user message to the stored chat (atomically)."""
        resolved: dict[str, Any] = {}
        directory = chat_attachments_dir(self.chat_store.root, chat_id)

        def _apply(chat: Chat) -> Chat:
            meta = dict(chat.meta or {})
            run_mode = submission.mode or normalize_mode(meta.get("mode", "agent"))
            run_model = submission.model or meta.get("last_model") or None
            unread, meta = take_unread_inbox(meta)
            text = submission.text or ""
            user_text = text.strip()
            files = [_load_submitted_audio(directory, a) for a in dict.fromkeys(submission.attachments)]
            if not unread and not user_text and not files:
                raise ValueError("text is required")
            messages = list(chat.messages)
            previous = meta.get(IN_FLIGHT_RUN_KEY)
            # This mutation runs under the run lock. A marker left by its
            # previous holder was never retired by a final history save.
            if isinstance(previous, dict) and isinstance(previous.get("run_id"), str):
                resolved["interrupted_run"] = {
                    "run_id": previous["run_id"], "model": previous.get("model"), "status": "cancelled",
                }
                start = previous.get("output_start")
                if type(start) is int and 0 <= start <= len(messages):
                    mark_interrupted_thinking(messages[start:])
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
                content: list[Any] = [TextContent(text=text)] if user_text else []
                content.extend(audio_content_from_attachment(item) for item in files)
                messages.append(UserMessage(index=len(messages), content=content))
            meta["mode"] = run_mode
            if run_model:
                meta["last_model"] = run_model
            workspace = self._workspace_for(meta)
            meta.setdefault("workspace", str(workspace))
            requested = submission.permission_level
            # An inbox-only wake-up has no caller selecting permissions.
            if requested is None and not user_text and not files and _previous_minimal(meta):
                requested = "minimal"
            level = _effective_permission(requested, run_mode)
            meta[IN_FLIGHT_RUN_KEY] = _in_flight(submission.run_id, len(messages), level)
            resolved.update(
                permission_level=level,
                output_start=len(messages),
                base_len=len(chat.messages),
                mode=run_mode,
                model=run_model,
                workspace=workspace,
                user_text=(
                    text if user_text or files else format_inbox_message(unread[-1])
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
            run_id=submission.run_id,
            chat_id=chat_id,
            project_id=resolved["project_id"],
            workspace=resolved["workspace"],
            task=resolved["task"],
            mode=resolved["mode"],
            permissions=LivePermissions(resolved["permission_level"]),
            output_start=resolved["output_start"],
            model=resolved["model"],
            user_text=resolved["user_text"],
            base_len=resolved["base_len"],
            interrupted_run=resolved.get("interrupted_run"),
            inbox=resolved["inbox"],
            attachments=resolved["attachments"],
        )
        return chat, run

    def _prepare_rerun(
        self,
        chat_id: str,
        message_index: int,
        submission: _Submission,
    ) -> tuple[Chat, _Run]:
        """Cut the stored chat right after user message ``message_index``."""
        resolved: dict[str, Any] = {}
        directory = chat_attachments_dir(self.chat_store.root, chat_id)

        def _apply(chat: Chat) -> Chat:
            pos = _user_message_position(chat, message_index)
            message = chat.messages[pos]
            meta = dict(chat.meta or {})
            run_mode = submission.mode or normalize_mode(meta.get("mode", "agent"))
            run_model = submission.model or meta.get("last_model") or None
            meta["mode"] = run_mode
            if run_model:
                meta["last_model"] = run_model
            workspace = self._workspace_for(meta)
            meta.setdefault("workspace", str(workspace))
            requested = submission.permission_level
            # An implicit retry of the same input must retain its restriction.
            if requested is None and _previous_minimal(meta, output_start=pos + 1):
                requested = "minimal"
            level = _effective_permission(requested, run_mode)
            meta[IN_FLIGHT_RUN_KEY] = _in_flight(submission.run_id, pos + 1, level)
            resolved.update(
                permission_level=level,
                output_start=pos + 1,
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
            run_id=submission.run_id,
            chat_id=chat_id,
            project_id=resolved["project_id"],
            workspace=resolved["workspace"],
            task=resolved["task"],
            mode=resolved["mode"],
            permissions=LivePermissions(resolved["permission_level"]),
            output_start=resolved["output_start"],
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

    def _run_thread(
        self, state: _ChatState, run: _Run, chat: Chat, agent: Any, lease: ExitStack
    ) -> None:
        status = "completed"
        log = run.log
        last_flush = time.monotonic()
        gen = None

        def handoff_requested() -> bool:
            with state.cond:
                return any(message.after_step_of == run.run_id for message in state.queued)

        handoff = handoff_after_step.set(handoff_requested)
        cancellation = run_cancelled.set(run.cancel.is_set)
        telemetry = publish_inference_progress.set(True)
        reasoning = live_reasoning.set(run.reasoning_updates)
        capture = read_activation_capture.set(lambda: run.activation_capture)
        _set_should_stop(agent, run.cancel.is_set)
        try:
            if run.cancel.is_set() or self._stopping.is_set():
                status = "cancelled"
            else:
                grants = {}
                if run.permissions.level == "minimal":
                    grants["minimal_access"] = True
                elif run.permissions.level == "full_access":
                    grants["full_access"] = True
                agent_chat = chat
                if run.interrupted_run is not None:
                    # Feed the existing cancellation-aware prompt path without
                    # replacing the last finalized run in stored metadata.
                    agent_chat = chat.model_copy(
                        update={"meta": {**chat.meta, "last_run": run.interrupted_run}}
                    )
                if isinstance(getattr(agent, "workspace", None), Workspace):
                    agent.workspace.chat_store_root = self.chat_store.root
                    if run.mode == "agent":
                        agent.workspace.live_permissions = run.permissions
                gen = agent.complete_chat_stream(agent_chat, task=run.task, **grants)
                for event in gen:
                    row = event if isinstance(event, dict) else stream_event_to_json(event)
                    self._emit(state, run, row)
                    etype = row.get("type")
                    if etype == "done" and row.get("stop_reason") in ("error", "stalled"):
                        status = "error"
                    if run.cancel.is_set():
                        status = "cancelled"
                        break
                    now = time.monotonic()
                    if (
                        etype in BOUNDARY_TYPES
                        or etype in ("context_usage", "model_info")
                        or (etype == "inference_progress" and run.inference_tool_sample_seq == state.seq)
                        or now - last_flush >= self.flush_interval
                    ):
                        self._persist(run, chat, log, agent)
                        last_flush = now
        except CancelledError:
            status = "cancelled"
        except Exception as exc:  # the agent loop itself blew up
            status = "error"
            row = {"type": "error", "message": str(exc) or exc.__class__.__name__}
            self._emit(state, run, row)
        finally:
            if gen is not None:
                try:
                    gen.close()  # GeneratorExit inside the agent loop
                except Exception:
                    pass
            if run.cancel.is_set():
                status = "cancelled"
            if status != "completed" and (pending := run.inference_pending) is not None:
                prompt = pending["estimated_prompt_tokens"]
                output = pending.get("estimated_output_tokens", 0)
                started_ms = pending.get("request_started_epoch_ms")
                self._emit(state, run, {
                    "type": "context_usage", "estimated": True,
                    **first_tool_timing(pending),
                    "prompt_tokens": prompt, "completion_tokens": output,
                    "total_tokens": prompt + output,
                    "context_window": pending.get("context_window"),
                    "request_seconds": max(0, (time.time() * 1000 - started_ms) / 1000) if started_ms else None,
                    "prompt_breakdown": pending.get("prompt_breakdown"),
                    "prompt_change": pending.get("prompt_change"),
                })
            if isinstance(getattr(agent, "workspace", None), Workspace):
                agent.workspace.live_permissions = None
            handoff_after_step.reset(handoff)
            run_cancelled.reset(cancellation)
            publish_inference_progress.reset(telemetry)
            live_reasoning.reset(reasoning)
            read_activation_capture.reset(capture)
            _set_should_stop(agent, None)
            saved = self._persist(
                run, chat, log, agent, final=True, last_run=_last_run(run, status)
            )
            try:
                self.agent_pool.release(run.workspace, run.chat_id)
            except Exception:
                pass
            lease.close()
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
                self.chat_store, chat, log, agent=agent, extra_meta=extra,
                in_flight=_in_flight(
                    run.run_id, run.output_start, run.permissions.level, run.outcome.get("model")
                ),
                observation_rows=list(run.observations.rows),
                inference_history={
                    "usage": list(run.inference_usage),
                    "notices": list(run.inference_notices),
                },
            )
        except Exception:
            # Persistence must never kill a run; the next flush retries.
            return None
        if (final and saved and last_run and last_run["status"] == "completed" and run.mode == "agent"
                and new_messages and isinstance(new_messages[-1], AssistantMessage)
                and not any(e.get("type") == "tool_call" and e.get("name") in PLAN_MUTATIONS
                            for e in log)):
            try:
                flat = default_plans_dir()
                store = PlanStore(root=flat) if flat else PlanStore(chats_dir=self.chat_store.root)
                save_written_plan(new_messages[-1], store, chat_id=saved.id, workspace=str(run.workspace))
            except (OSError, ValueError, RuntimeError) as exc:
                logging.getLogger(__name__).warning("Could not save working steps from chat %s: %s", saved.id, exc)
        if final and saved is not None and self.indexer is not None and not self._stopping.is_set():
            try:
                self.indexer(saved, [*chat.messages[run.base_len :], *new_messages])
            except Exception:
                pass
        return saved

    def _record_end_locked(self, state: _ChatState, run: _Run, status: str) -> None:
        run.status = status
        event = self._append_locked(state, run, {"type": "run_end", "status": status})
        run.end_seq = event["seq"]
        run.pending_decisions.clear()
        run.history = None
        run.log.clear()
        run.observations.rows.clear()
        run.inference_usage.clear()
        run.inference_notices.clear()
        state.active = None
        state.status = "error" if status == "error" else "idle"
        self._trim_locked(state)
        state.cond.notify_all()
        self._publish_status(run.chat_id, run.project_id, state.status)

    def _finish(self, state: _ChatState, run: _Run, status: str, saved: Chat | None) -> None:
        with state.cond:
            self._record_end_locked(state, run, status)
            if saved is not None:
                self._publish_chat_updated(saved)
            next_message = self._reserve_next_locked(state)
        self._start_queued(state, run.chat_id, next_message, history_saved=saved is not None)

    def _reserve_next_locked(self, state: _ChatState) -> _Submission | None:
        """Transfer the slot under the same lock that ended the previous turn."""
        if self._stopping.is_set():
            state.queued.clear()
        state.preparing = state.queued.popleft() if state.queued else None
        state.cond.notify_all()
        return state.preparing

    def _start_queued(
        self, state: _ChatState, chat_id: str, message: _Submission | None, *, history_saved: bool = True
    ) -> None:
        while message is not None:
            if self._stopping.is_set():
                with state.cond:
                    self._reserve_next_locked(state)
                break
            try:
                if not history_saved:
                    raise RuntimeError("Could not save the previous turn")
                self._start_reserved(state, chat_id, message)
                return
            except Exception as exc:
                # The POST was acknowledged. Report failure under its receipt
                # and release the slot even if its attachment disappeared.
                failed = _Run(
                    run_id=message.run_id, chat_id=chat_id, project_id=state.project_id,
                    workspace=self.default_workspace, task="general", mode=message.mode or "agent",
                    model=message.model, user_text=message.text or "",
                )
                with state.cond:
                    self._record_start_locked(state, failed, {
                        "type": "run_start", "user_text": failed.user_text,
                        "mode": failed.mode, "model": failed.model,
                        "permission_level": failed.permissions.level,
                    })
                    self._append_locked(state, failed, {"type": "error", "message": str(exc)})
                    self._record_end_locked(state, failed, "error")
                    message = self._reserve_next_locked(state)
        self._retire_idle_buffers(chat_id)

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
            if etype not in ("inference_progress", "context_usage", "activation_sample"):
                append_compact(run.log, row)
            event = self._append_locked(state, run, row)
            _note_outcome(run, event)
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
            cancel_confirmation(reject)
        if current != previous:
            self._publish_status(run.chat_id, run.project_id, current)

    def _append_locked(
        self, state: _ChatState, run: _Run, row: dict[str, Any]
    ) -> dict[str, Any]:
        state.seq += 1
        event = {**row, "seq": state.seq, "run_id": run.run_id}
        run.observations.observe(event)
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
