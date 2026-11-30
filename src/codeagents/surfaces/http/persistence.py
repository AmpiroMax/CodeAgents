"""Turn agent stream events into persisted chat messages.

Shared by the legacy ``POST /chat/stream`` handler and the server-owned
runs of :mod:`codeagents.surfaces.http.runs`. Both persist incrementally
while the agent works, so a crash, a timeout or a closed browser tab never
loses more than ~1.5 s of a turn.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import deque
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from codeagents.core.orchestrator import TEXT_TOOL_CALL_NOTICE
from codeagents.core.runtime.activation_capture import CHAT_ACTIVATION_CAPTURE_KEY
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
from codeagents.core.runtime.reasoning import CHAT_REASONING_KEY
from codeagents.observability.observation_history import (
    OBSERVATION_HISTORY_KEY,
    OBSERVATION_LIMIT as OBSERVATION_LIMIT,
    ObservationHistory as ObservationHistory,
)
from codeagents.observability.prompt_metrics import MAX_TOOL_NAME_LENGTH, MAX_TOOL_SCHEMA_NAMES
from codeagents.stores.chat import ChatNotFoundError, ChatStore

# Events after which the chat snapshot is stable enough to flush right away.
BOUNDARY_TYPES = frozenset({"tool_result", "tool_call", "notice", "done", "error", "retract"})
IN_FLIGHT_RUN_KEY = "run_in_flight"
# Max seconds between flushes while tokens are streaming.
FLUSH_INTERVAL = 1.5

INFERENCE_HISTORY_KEY = "inference_history"
INFERENCE_USAGE_LIMIT = 512
INFERENCE_NOTICE_LIMIT = 32
INFERENCE_NOTICE_LENGTH = 512
_USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "context_window",
    "tokens_per_second",
    "prompt_tokens_per_second",
    "first_token_seconds",
    "first_text_seconds",
    "request_seconds",
    "context_fit_seconds",
    "model_prepare_seconds",
    "prompt_processed_tokens",
    "cached_prompt_tokens",
    "prefill_seconds",
    "model_load_seconds",
    "prompt_breakdown",
    "prompt_change",
)
_USAGE_MAP_KEYS = {"prompt_breakdown", "prompt_change"}
_METRIC_NAME = re.compile(r"[a-zA-Z_][a-zA-Z_0-9-]{0,63}")
_INFERENCE_NOTICE = re.compile(
    r"^(?:context(?:\s+\d|:| cap hit)|generation slowed|"
    r"model (?:is |still )?(?:thinking|loading|writing))",
    re.IGNORECASE,
)


def first_tool_timing(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("first_tool_seconds")
    if type(value) not in (int, float) or not 0 <= value < 2**53:
        return {}
    timing = {"first_tool_seconds": value}
    if row.get("first_tool_event_only") is True:
        timing["first_tool_event_only"] = True
    return timing


def estimated_usage(
    progress: dict[str, Any], prompt: int, timing: dict[str, Any]
) -> dict[str, Any]:
    output = progress.get("estimated_output_tokens", 0)
    return {
        "estimated": True,
        **timing,
        "prompt_tokens": prompt,
        "completion_tokens": output,
        "total_tokens": prompt + output,
        "context_window": progress.get("context_window"),
    }


def inference_usage(row: dict[str, Any]) -> dict[str, Any]:
    """Project a usage row onto bounded telemetry fields."""
    usage: dict[str, Any] = {"estimated": True} if row.get("estimated") is True else {}
    usage.update(first_tool_timing(row))
    if isinstance(names := row.get("tool_schema_names"), list):
        bounded = [n for n in names[:MAX_TOOL_SCHEMA_NAMES] if isinstance(n, str)
                   and 0 < len(n) <= MAX_TOOL_NAME_LENGTH and n.isprintable()]
        if bounded:
            usage["tool_schema_names"] = bounded
    for key in _USAGE_KEYS:
        value = row.get(key)
        if key in _USAGE_MAP_KEYS:
            if isinstance(value, dict):
                counts: dict[str, int] = {}
                for name, count in value.items():
                    if (
                        isinstance(name, str)
                        and _METRIC_NAME.fullmatch(name)
                        and type(count) is int
                        and abs(count) < 2**53
                    ):
                        counts[name] = count
                        if len(counts) == 32:
                            break
                usage[key] = counts
        elif (type(value) is int and abs(value) < 2**53) or (
            isinstance(value, float) and math.isfinite(value)
        ):
            usage[key] = value
    return usage


def inference_notice(row: dict[str, Any]) -> str | None:
    """Match the inference panel's categorized and legacy notices."""
    message = row.get("message")
    if isinstance(message, str) and message.strip() and (
        row.get("category") == "inference" or _INFERENCE_NOTICE.match(message)
    ):
        return message[:INFERENCE_NOTICE_LENGTH]
    return None


def _merge_observations(meta: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    saved = meta.get(OBSERVATION_HISTORY_KEY)
    previous = saved[-OBSERVATION_LIMIT:] if isinstance(saved, list) else []
    # The current run contributes its entire retained window at each flush.
    # Sequence numbers may restart in another process. Run IDs remain distinct.
    run_id = rows[0]["run_id"]
    keep = [r for r in previous if isinstance(r, dict) and r.get("run_id") != run_id]
    current = {r["seq"]: r for r in rows}
    meta[OBSERVATION_HISTORY_KEY] = (keep + list(current.values()))[-OBSERVATION_LIMIT:]


def drop_previous_schema_names(rows: list | deque) -> None:
    """The latest usage owns the disclosure. Keep older rows for numeric history only."""
    if rows and isinstance(usage := rows[-1].get("usage"), dict) and "tool_schema_names" in usage:
        counts = usage.copy()
        del counts["tool_schema_names"]
        rows[-1] = {**rows[-1], "usage": counts}


def _merge_inference_history(
    meta: dict[str, Any], observed: dict[str, list[dict[str, Any]]]
) -> None:
    stored = meta.get(INFERENCE_HISTORY_KEY)
    stored = stored if isinstance(stored, dict) else {}
    history: dict[str, list[dict[str, Any]]] = {}
    for kind, limit in (("usage", INFERENCE_USAGE_LIMIT), ("notices", INFERENCE_NOTICE_LIMIT)):
        raw = stored.get(kind)
        rows = [row for row in raw[-limit:] if isinstance(row, dict)] if isinstance(raw, list) else []
        if kind == "usage" and not rows:
            # Older chats have one completed usage snapshot. Preserve it before
            # this run's final save replaces last_run.
            previous = meta.get("last_run")
            if isinstance(previous, dict) and isinstance(previous.get("usage"), dict):
                usage = inference_usage(previous["usage"])
                if usage:
                    run_id, model = previous.get("run_id"), previous.get("model")
                    rows = [{
                        "run_id": run_id[:64] if isinstance(run_id, str) else "",
                        "seq": 0,
                        "model": model[:512] if isinstance(model, str) else None,
                        "usage": usage,
                    }]
        current = observed[kind]
        if current:
            # Every flush has a bounded snapshot of the current run's rows.
            # Replace its previous contribution so repeats never add duplicates.
            run_id = current[0]["run_id"]
            rows = [row for row in rows if row.get("run_id") != run_id]
            if kind == "usage":
                drop_previous_schema_names(rows)
            rows.extend(current)
        history[kind] = rows[-limit:]
    if any(history.values()):
        meta[INFERENCE_HISTORY_KEY] = history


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
                _flush_buffers()
            buf_thinking += ev.get("content", "")
        elif etype == "delta":
            if buf_thinking:
                _flush_buffers()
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
            if ev.get("parent_tool_call_id"):
                # Delegated decisions have their own UI cards. The parent's
                # model history contains only its call to task and its answer.
                continue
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


def mark_interrupted_thinking(messages: list[Any]) -> None:
    if messages and isinstance(messages[-1], AssistantMessage):
        for block in messages[-1].content:
            if isinstance(block, ThinkingContent):
                block.meta = {**(block.meta or {}), "interrupted": True}


def persist_run(
    store: ChatStore,
    base_chat: Chat,
    events: list[dict[str, Any]],
    *,
    agent: Any | None = None,
    extra_meta: dict[str, Any] | None = None,
    in_flight: dict[str, Any] | None = None,
    inference_history: dict[str, list[dict[str, Any]]] | None = None,
    observation_rows: list[dict[str, Any]] | None = None,
) -> tuple[Chat | None, list[Any]]:
    """Persist a server-owned run: ``base_chat.messages`` + messages from ``events``.

    The run owns the message list, but meta is merged onto what is on disk
    *now*, so a rename or an inbox message that landed mid-run survives.
    Returns ``(saved_chat, new_messages)``; ``saved_chat`` is ``None`` if the
    chat was deleted meanwhile (it is not resurrected).
    """
    new_messages, model = messages_from_events(events, start_index=len(base_chat.messages))
    if (extra_meta or {}).get("last_run", {}).get("status") == "cancelled":
        mark_interrupted_thinking(new_messages)
    owned = {**run_meta(agent, model), **(extra_meta or {})}
    profile_keys = getattr(getattr(agent, "config", None), "models", {})

    def _apply(disk: Chat) -> Chat:
        meta = dict(disk.meta or {})
        if observation_rows:
            _merge_observations(meta, observation_rows)
        if inference_history is not None:
            _merge_inference_history(meta, inference_history)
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
    events: list[dict[str, Any]],
    *,
    agent: Any | None = None,
) -> tuple[Chat | None, list[Any]]:
    """Persist a legacy ``/chat/stream`` turn where the client sent the history.

    Client meta wins over disk meta, except for server-owned keys the
    client may hold a stale copy of.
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
    "append_compact",
    "index_new_messages_async",
    "messages_from_events",
    "persist_client_chat",
    "persist_run",
    "run_meta",
]
