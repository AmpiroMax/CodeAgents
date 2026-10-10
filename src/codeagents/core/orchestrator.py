from __future__ import annotations

import functools
import json
import platform
import queue
import re
import shlex
import shutil
import subprocess
import time
import uuid
from collections.abc import Callable, Generator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from codeagents.core.routing import (
    CODING_TASKS,
    RESEARCH_STAGE_BY_TOOL as _RESEARCH_STAGE_BY_TOOL,
    ConfirmationDecision,
    ToolCallResult,
    _PENDING_DECISIONS,
    allowed_permissions_for_mode as _allowed_permissions_for_mode,
    has_shell_metacharacters as _has_shell_metacharacters,
    submit_confirmation,
    summarize_result as _summarize_result,
)
from codeagents.observability.audit import AuditLog
from codeagents.core.config import PROJECT_ROOT, AppConfig, load_app_config
from codeagents.core.runtime.router import ModelRouter
from codeagents.core.permissions import (
    Permission,
    PermissionPolicy,
    WorkspaceApprovalStore,
    load_permission_policy,
    network_target,
)
from codeagents.core.command_policy import destructive_reason, pattern_problem, suggest_pattern
from codeagents.core.runtime.providers import RoutedRuntime
from codeagents.core.runtime.providers.base import OUTPUT_LIMIT_MESSAGE
from codeagents.core.schemas import (
    Chat,
    FunctionParameter,
    FunctionSpec,
    function_parameters_from_json_schema,
    merge_chat_meta,
    SystemMessage,
    TextContent,
)
from codeagents.core.stream_events import (
    AgentStreamEvent,
    StreamDeltaEvent,
    StreamDoneEvent,
    StreamErrorEvent,
    StreamModelInfoEvent,
    StreamNoticeEvent,
    StreamContextUsageEvent,
    StreamThinkingEvent,
    StreamToolCallDeltaEvent,
    StreamToolCallEvent,
    StreamToolCallStartEvent,
    StreamToolPendingEvent,
    StreamToolResultEvent,
    StreamResearchProgressEvent,
)


from codeagents.capabilities import capability_prompt_sections
from codeagents.capabilities.subagents import run_task
from codeagents.core.conversation.auto_recall import maybe_recall
from codeagents.surfaces.mcp.bridge import register_mcp_tools
from codeagents.core.modes import filter_for_mode
from codeagents.core.pending_edits import decisions_note
from codeagents.core.conversation.loop_guard import LoopGuard
from codeagents.core.conversation.tool_repair import (
    REASK_MAX_CHARS,
    coerce_arguments,
    example_call,
    parse_arguments,
    reask_messages,
    schema_problems,
    tool_json_schema,
    tool_parameters,
)
from codeagents.core.conversation.compaction import (
    apply_saved_summary,
    goal_note,
    spill,
    spill_dir,
    spill_pointer,
    summary_record,
    user_requests,
    with_goal_note,
)
from codeagents.core.conversation.summarisation import (
    collapse_messages,
    needs_summary,
    summary_kind,
    summary_prompt,
    summary_target_tokens,
)
from codeagents.core.budget.params import configured_output_cap, output_room, prompt_budget
from codeagents.core.budget.token_counter import TokenBudget
from codeagents.tools import (
    NATIVE_TOOL_SPECS,
    ToolRegistry,
    ToolSpec,
    register_all_native_tools,
    register_native_specs,
)
from codeagents.core.workspace import Workspace
from codeagents.rag.workspace_index import build_index, index_summary, search_index


# ─── System prompt ───────────────────────────────────────────────────
# The base prompt and per-mode addendums moved to
# ``registry/prompts/modes/<mode>.json`` (Stage 3); see
# :func:`codeagents.core.modes.prompts.resolve_prompt`. Only the
# situational plan-execution addendum is still defined in code.

from codeagents.core.conversation.policies import EXECUTE_PLAN_SYSTEM_ADDENDUM

# ─── Context hygiene ─────────────────────────────────────────────────
# Every tool result is appended to the prompt of every later request, so
# one unbounded result (a 2k-line file, a raw web page) can eat the whole
# window of a local model. 12k chars (~3.5k tokens) is ~10% of a 32k
# window; bigger windows get proportionally more (tool_result_max_chars).
TOOL_RESULT_MAX_CHARS = 12_000
_TOOL_RESULT_CHARS_PER_CTX_TOKEN = 0.375
_TOOL_RESULT_MAX_CHARS_CEILING = 48_000
# Start eliding old tool output / big tool-call arguments above this share
# of the prompt budget (window minus the output reserve: ~18k tokens of a
# 32k window); the LLM summary (needs_summary, 0.85) is the second, more
# expensive line of defence.
ELIDE_FRACTION = 0.75
ELIDE_KEEP_LAST_TOOL_RESULTS = 4
_ELIDE_MIN_CHARS = 600
_ELIDE_ARG_MIN_CHARS = 400

_SHELL_TOOL_NAMES = frozenset({"bash"})

# ─── Stall watchdog / speed ──────────────────────────────────────────
# A request the provider cancelled for silence is re-sent this many times
# before the run ends with stop_reason "stalled".
MAX_STALL_RETRIES = 1
# Runtime events that mean the model produced a token.
_TOKEN_EVENT_TYPES = frozenset(
    {"delta", "thinking", "tool_call_start", "tool_call_delta", "tool_call"}
)
# Decode speed below this share of the model's usual speed is reported.
SPEED_DROP_FRACTION = 0.5
_SPEED_MIN_TOKENS = 32  # shorter replies time too noisily
_SPEED_MIN_SAMPLES = 3
_SPEED_EMA_ALPHA = 0.3


def _rate_since(tokens: int, since: float | None) -> float | None:
    """Tokens per second from ``since`` (monotonic) until now."""
    if since is None or tokens <= 0:
        return None
    elapsed = time.monotonic() - since
    return round(tokens / elapsed, 2) if elapsed > 0 else None


def _stall_stop_notice(last: str) -> str:
    return (
        f"{last} The model stalled twice in a row, so the run was stopped. The model "
        "server may be overloaded, swapping or hung: check `ollama ps`, memory pressure "
        "and the Mac's thermal state, then send the message again. (The silence limit is "
        "`stall_timeout` in config/models.toml, or CODEAGENTS_STALL_TIMEOUT.)"
    )

# Marker in the notice emitted when tool calls are recovered from plain text;
# persistence uses it to drop that JSON from the saved assistant reply.
TEXT_TOOL_CALL_NOTICE = "tool call(s) as text"

_LSP_TOOL_NAMES = frozenset(
    {
        "lsp_definition",
        "lsp_references",
        "lsp_hover",
        "lsp_workspace_symbol",
        "lsp_diagnostics",
        "code_context",
    }
)


def tool_result_max_chars(ctx_window: int) -> int:
    """Per-result cap for a model with ``ctx_window`` tokens (~10% of it)."""
    scaled = int(max(0, ctx_window) * _TOOL_RESULT_CHARS_PER_CTX_TOKEN)
    return max(TOOL_RESULT_MAX_CHARS, min(_TOOL_RESULT_MAX_CHARS_CEILING, scaled))


def _cap_tool_text(text: str, limit: int = TOOL_RESULT_MAX_CHARS, *, spill_note: str = "") -> str:
    """Head+tail truncation of a tool result with an actionable marker.

    ``spill_note`` points at a file holding the full text (see
    :mod:`codeagents.core.conversation.compaction`).
    """
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    omitted = len(text) - head - tail
    how = spill_note or (
        "Re-run with a narrower scope (offset/limit, a more specific pattern or path) "
        "to see the rest."
    )
    return (
        f"{text[:head]}\n…[{omitted} chars omitted from this tool result. {how}]…\n"
        f"{text[-tail:]}"
    )


# Identity fields worth keeping when a stale result is elided: losing a
# paper's title/authors/id is what makes models invent them later. cite_as
# is the evidence-ledger key (S3) the model must cite the source by.
_STUB_KEYS = ("status", "error", "source", "url", "path", "title", "authors", "year",
              "arxiv_id", "doi", "cite_as", "header", "exit_code")
# The bulk of a result; its first lines stay in the stub as a preview.
_STUB_BODY_KEYS = ("text", "content", "markdown", "stdout", "output", "body", "result")
_ELIDED_MARK = "…[older tool output elided"
# A pointer a capped result already carries (no need to spill it twice).
_SPILL_POINTER_RE = re.compile(r"Full text saved: read_file \{[^}]*\} \(use offset/limit[^)]*\)\.")


def _stub_head(content: str) -> str:
    """The part of an elided tool result to keep: identity fields if JSON."""
    try:
        value = json.loads(content)
    except (ValueError, TypeError):
        return content[:300]
    if not isinstance(value, dict):
        return content[:300]
    kept: dict[str, Any] = {}
    for key in _STUB_KEYS:
        v = value.get(key)
        if isinstance(v, (str, int, float)) and v != "":
            kept[key] = v[:300] if isinstance(v, str) else v
    for key in _STUB_BODY_KEYS:
        v = value.get(key)
        if isinstance(v, str) and v.strip():
            kept["preview"] = v[:300]
            break
    results = value.get("results")
    if isinstance(results, list):
        kept["results"] = [
            {k: r[k] for k in ("title", "authors", "year", "arxiv_id", "url") if k in r}
            for r in results[:10]
            if isinstance(r, dict)
        ]
    return json.dumps(kept, ensure_ascii=False)[:1500] if kept else content[:300]


def _elide_old_context(
    messages: list[dict[str, Any]],
    *,
    keep_last: int = ELIDE_KEEP_LAST_TOOL_RESULTS,
    spill: Callable[[dict[str, Any]], str] | None = None,
) -> int:
    """Shrink stale bulk in place without an LLM call; returns chars saved.

    Old tool results become a short stub, and long string arguments of old
    tool calls (e.g. the full body passed to write_file) are cut — the
    model can always re-read a file it needs again. ``spill(message)``
    saves a result's full text first and returns a pointer for the stub.
    Results after the last assistant message are never stubbed: the model
    has not seen them yet (one turn may make more than ``keep_last``
    parallel calls).
    """
    last_assistant = max(
        (i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1
    )
    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    stale = {
        i for i in (tool_idx[:-keep_last] if keep_last else tool_idx) if i < last_assistant
    }
    saved = 0
    for i in stale:
        content = messages[i].get("content")
        if (
            isinstance(content, str)
            and len(content) > _ELIDE_MIN_CHARS
            and _ELIDED_MARK not in content
        ):
            already = _SPILL_POINTER_RE.search(content)
            pointer = already.group(0) if already else (spill(messages[i]) if spill else "")
            stub = (
                f"{_stub_head(content)}\n{_ELIDED_MARK} ({len(content)} chars) to "
                f"free context. {pointer or 'Re-run the tool if you need it again.'}]"
            )
            saved += len(content) - len(stub)
            messages[i] = {**messages[i], "content": stub}
    if not stale:
        return saved
    last_stale = max(stale)
    for i, m in enumerate(messages[:last_stale]):
        calls = m.get("tool_calls") if m.get("role") == "assistant" else None
        if not calls:
            continue
        new_calls = []
        for call in calls:
            fn = call.get("function", {})
            raw = fn.get("arguments", "")
            if not isinstance(raw, str) or len(raw) <= _ELIDE_ARG_MIN_CHARS:
                new_calls.append(call)
                continue
            try:
                args = json.loads(raw)
            except (ValueError, TypeError):
                args = None
            if isinstance(args, dict):
                short = {
                    k: (
                        v[:200] + f"…[{len(v) - 200} chars elided]"
                        if isinstance(v, str) and len(v) > _ELIDE_ARG_MIN_CHARS
                        else v
                    )
                    for k, v in args.items()
                }
                new_raw = json.dumps(short, ensure_ascii=False)
            else:
                new_raw = "{}"
            saved += len(raw) - len(new_raw)
            new_calls.append({**call, "function": {**fn, "arguments": new_raw}})
        messages[i] = {**m, "tool_calls": new_calls}
    return saved


def _tool_message_content(messages: list[dict[str, Any]], tool_call_id: str) -> str | None:
    """Current prompt content of the result of ``tool_call_id`` (None if gone)."""
    if not tool_call_id:
        return None
    for message in reversed(messages):
        if message.get("role") == "tool" and message.get("tool_call_id") == tool_call_id:
            content = message.get("content")
            return content if isinstance(content, str) else None
    return None


def _replay_arguments(raw: Any) -> str:
    """Tool-call arguments serialized the way a replay of the saved chat
    renders them (``AssistantMessage.to_openai``), so the next request's
    history is a byte-for-byte prefix extension of this one."""
    if isinstance(raw, dict):
        return json.dumps(raw, ensure_ascii=False)
    if not isinstance(raw, str):
        return str(raw)
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return raw
    return json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else raw


def _parse_text_tool_calls(text: str, allowed: set[str]) -> list[dict[str, str]]:
    """Recover tool calls a model wrote as plain text.

    Smaller local models (and some chat templates) emit
    ``{"name": "write_file", "arguments": {...}}`` — bare, in ```json fences
    or inside ``<tool_call>`` tags — instead of structured ``tool_calls``.
    Only objects naming an allowed tool are accepted.
    """
    decoder = json.JSONDecoder()
    calls: list[dict[str, str]] = []
    pos = 0
    while True:
        start = text.find("{", pos)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except ValueError:
            pos = start + 1
            continue
        pos = end
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                continue
        if isinstance(name, str) and name in allowed and isinstance(args, dict):
            calls.append({"name": name, "arguments": json.dumps(args, ensure_ascii=False)})
    return calls


@functools.lru_cache(maxsize=1)
def _toolchain_summary() -> str:
    """Versions of common dev tools, probed once per process."""
    probes = (
        ("python3", ["python3", "--version"]),
        ("node", ["node", "--version"]),
        ("npm", ["npm", "--version"]),
        ("git", ["git", "--version"]),
        ("cargo", ["cargo", "--version"]),
    )
    found: list[str] = []
    for name, argv in probes:
        if shutil.which(argv[0]) is None:
            continue
        try:
            out = subprocess.run(argv, capture_output=True, text=True, timeout=5)
            version = (out.stdout or out.stderr).strip().splitlines()[0]
        except Exception:
            version = name
        found.append(version if name in version.lower() else f"{name} {version}")
    return ", ".join(found)


def _directory_listing(path: Path, limit: int = 40) -> str:
    try:
        entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except OSError:
        return "(unreadable)"
    names = [f"{p.name}/" if p.is_dir() else p.name for p in entries if p.name != ".DS_Store"]
    if not names:
        return "(empty)"
    shown = ", ".join(names[:limit])
    return shown + (f", … (+{len(names) - limit} more)" if len(names) > limit else "")

# TODO(stage-5 follow-up): the body of :meth:`AgentCore.complete_chat_stream`
# is still ~700 LOC. The natural next move is to extract it into
# ``core/conversation/loop.py`` with a small ``ConversationContext``
# dataclass capturing the per-turn state (chat, mode, model, audit,
# token budget, runtime). Skipped here because the method threads
# dozens of ``self.*`` references and a safe carve-out warrants its
# own focused PR.

class AgentCore:
    def __init__(
        self,
        *,
        workspace: Workspace,
        config: AppConfig | None = None,
        policy: PermissionPolicy | None = None,
    ) -> None:
        self.workspace = workspace
        self.config = config or load_app_config()
        self.policy = policy or load_permission_policy(
            PROJECT_ROOT / "registry" / "permissions.toml"
        )
        self.approvals = WorkspaceApprovalStore(workspace.root)
        # Dispatches every call to the provider of the model it is for.
        self.runtime = RoutedRuntime(self.config)
        self.router = ModelRouter(self.config, runtime=self.runtime)
        self.audit = AuditLog(workspace.root / ".codeagents" / "audit.jsonl")
        self.lsp = self._build_lsp_manager(workspace)
        self.tools = ToolRegistry()
        register_native_specs(self.tools, NATIVE_TOOL_SPECS)
        register_all_native_tools(self.tools, workspace, lsp=self.lsp)
        register_mcp_tools(self.tools, PROJECT_ROOT / "registry" / "mcp.toml")
        self._tool_specs_cache: dict[str | None, list[FunctionSpec]] = {}
        self.token_budget = TokenBudget.for_workspace(workspace.root)
        # Last observed real prompt_tokens, surfaced via /budget/preview
        # so the GUI can show "tokens: last X · next ~Y / ctx".
        self._last_prompt_tokens: int = 0
        self._last_context_window: int = 0
        self._last_estimate: int = 0
        self._last_raw_estimate: int = 0
        self._last_model: str = ""
        # max_tokens for the next request when the window is tighter than
        # the per-turn output cap (set by _fit_context).
        self._turn_max_tokens: int | None = None
        # Usual decode speed per model: (EMA tokens/s, samples).
        self._speed_baseline: dict[str, tuple[float, int]] = {}
        # Compaction state of the current request (_start_compaction_state).
        self._saved_summary: dict[str, Any] | None = None
        self._active_summary: dict[str, Any] | None = None
        self.context_summary_meta: dict[str, Any] | None = None
        self._compacted = False
        self._turn_mode = "agent"
        self._goal_users: list[str] = []
        # Set by whoever drives a turn (the server's run: its Stop button) so
        # work that streams nothing to the caller for a long time — a ``task``
        # sub-agent generating — can still stop early. None = never asked.
        self.should_stop: Callable[[], bool] | None = None
        # React to change_workspace tool calls: refresh per-workspace state.
        workspace.on_root_change.append(self._on_workspace_root_change)

    def _on_workspace_root_change(self, workspace: Workspace) -> None:
        """Refresh per-workspace state after change_workspace."""
        self.approvals = WorkspaceApprovalStore(workspace.root)
        self.audit = AuditLog(workspace.root / ".codeagents" / "audit.jsonl")
        self._tool_specs_cache.clear()
        try:
            old = getattr(self, "lsp", None)
            if old is not None:
                old.shutdown_all()
        except Exception:
            pass
        self.lsp = self._build_lsp_manager(workspace)

    @staticmethod
    def _build_lsp_manager(workspace: Workspace):
        """Construct an :class:`LspManager` for ``workspace`` (None on failure)."""
        try:
            from codeagents.lsp import LspManager, load_lsp_servers_for_project
            from codeagents.lsp.config import filter_enabled

            entries = load_lsp_servers_for_project(PROJECT_ROOT)
            # No server enabled (none on PATH for "auto"): no manager, so the
            # LSP tools aren't advertised just to fail.
            if not filter_enabled(entries):
                return None
            return LspManager(workspace.root, entries)
        except Exception:
            return None

    def shutdown(self) -> None:
        """Best-effort cleanup; safe to call multiple times."""
        try:
            if getattr(self, "lsp", None) is not None:
                self.lsp.shutdown_all()
        except Exception:
            pass
        # Background processes (bash background=true) end with their chat.
        try:
            from codeagents.tools.processes import kill_chat_processes

            kill_chat_processes(self.workspace.chat_id)
        except Exception:
            pass

    def reroot(self, path: Path | str) -> Workspace:
        """Public helper to switch the workspace root programmatically."""
        self.workspace.change_root(path)
        return self.workspace

    @classmethod
    def from_workspace(cls, path: Path | str = ".") -> "AgentCore":
        return cls(workspace=Workspace.from_path(path))

    def chat(self, prompt: str, *, task: str | None = "general") -> str:
        from codeagents.core.modes.prompts import resolve_prompt

        model = self.router.for_task(task)
        enriched_prompt = self._with_workspace_context(prompt, task=task)
        chat = Chat.from_prompt(
            enriched_prompt,
            system=resolve_prompt("agent", getattr(model, "name", None)),
            meta={"task": task or "general"},
        )
        return self.runtime.chat(model=model, chat=chat)

    def infer_chat(
        self,
        chat: Chat,
        *,
        task: str | None = "general",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        model = self.router.for_task(task)
        return self.runtime.infer(
            model=model,
            chat=chat,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def complete_chat(self, chat: Chat, *, task: str | None = "general") -> str:
        model = self.router.for_task(task)
        if task in CODING_TASKS:
            chat = self._chat_with_workspace_context(chat)
        return self.runtime.chat(model=model, chat=chat)

    def complete_chat_stream(
        self, chat: Chat, *, task: str | None = "general"
    ) -> Generator[AgentStreamEvent, None, None]:
        """Stream tokens with automatic tool-calling loop.

        Events are forwarded in real-time for responsive streaming.
        If the turn ends with tool calls, we execute them and continue.
        The TUI handles visual reclassification of deltas as thinking
        when tool_calls follow.
        """
        import json as _json

        from codeagents.core.stt import transcribe_turn

        # Voice messages become text first, so "auto" routing and the model
        # see the transcript; an explicit model choice always wins.
        self.router.runtime = self.runtime
        yield from transcribe_turn(
            chat, task=task, config=self.config, runtime=self.runtime, router=self.router
        )
        route = self.router.route(task, chat=chat)
        model = route.profile
        model_name = model.name
        # Pin the active chat id onto the workspace so plan tools (and any
        # future per-chat side-effects) write into <chats_dir>/<chat_id>/plans/
        # without forcing the model to thread chat_id through every call.
        self.workspace.chat_id = chat.id or ""
        self.workspace.chat_model = model  # research sub-calls reuse it
        self._restore_cwd(chat)
        meta = merge_chat_meta(chat.meta)
        mode = meta.mode
        if mode == "general":
            mode = "agent"
        allowed = _allowed_permissions_for_mode(mode)
        # The mode decides what the model may call; a client-supplied
        # ``chat.functions`` list must not widen it.
        tools = self._agent_tools_as_specs(allowed_permissions=allowed, mode=mode)
        allowed_tool_names = {t.name for t in tools}
        chat = self._ensure_system_prompt(chat, mode=mode, model_name=model_name)

        messages = chat.to_openai_messages()
        tool_schemas = [t.to_json_schema() for t in tools] if tools else None

        # ── Auto chat-RAG (Phase 2.A.3) ──
        # On every turn, if history is long enough, ask the per-chat
        # embedding store for relevant earlier messages and inject them
        # as a hidden ``system`` block right before the latest user msg.
        try:
            self._inject_auto_recall(messages)
        except Exception:
            pass
        # After recall, which searches with the user's own words.
        self._append_environment_note(messages)
        self._start_compaction_state(chat, messages, mode)

        yield StreamModelInfoEvent(model=model_name, **route.event_fields())

        # Cloud / non-Ollama providers cannot be asked what window they
        # allocated; budget with the configured one from the first turn.
        try:
            hinted_ctx = self.runtime.context_window_hint(model)
            if hinted_ctx:
                self.token_budget.observe_context_window(model_name, hinted_ctx)
        except Exception:
            pass

        max_turns = 1000
        # Consecutive empty/errored turns tolerated before giving up; reset
        # whenever the model makes progress.
        max_auto_continues = 3
        auto_continues_used = 0
        # Provider notices (e.g. "audio sent as a placeholder") repeat on
        # every tool turn; surface each one once per request.
        runtime_notices: set[str] = set()
        # Requests in a row the stall watchdog cancelled (see base.py).
        stalls_in_row = 0
        speed_warned = False
        # Repeated identical tool calls since the user's message (stuck loops).
        guard = LoopGuard()
        for turn in range(max_turns):
            full_content = ""
            had_thinking = False
            thinking_parts: list[str] = []
            collected_tool_calls: list[dict[str, Any]] = []
            # Captured runtime error (e.g. HTTP 500 "invalid JSON in tool
            # call"). When set, we feed it back to the model as a
            # corrective nudge instead of stalling the chat.
            stream_error_msg: str | None = None
            stall_msg: str | None = None
            first_token_at: float | None = None

            # Keep the prompt inside the window the runtime really has —
            # otherwise Ollama silently drops the head (system prompt and
            # the user's request) once it overflows.
            try:
                messages, notices = self._fit_context(
                    messages, tool_schemas=tool_schemas, model=model, model_name=model_name
                )
                for notice in notices:
                    yield StreamNoticeEvent(level="info", message=notice)
            except Exception as exc:
                yield StreamNoticeEvent(level="warn", message=f"context check failed: {exc}")

            for event in self.runtime.chat_stream(
                model=model,
                messages=self._request_messages(messages),
                tool_schemas=tool_schemas,
                **self._turn_limits(),
            ):
                etype = event.get("type")
                if first_token_at is None and etype in _TOKEN_EVENT_TYPES:
                    first_token_at = time.monotonic()
                if etype == "delta":
                    full_content += event.get("content", "")
                    yield StreamDeltaEvent(content=event.get("content", ""))
                elif etype == "thinking":
                    had_thinking = True
                    thinking_parts.append(str(event.get("content", "")))
                    yield StreamThinkingEvent(content=event.get("content", ""))
                elif etype == "tool_call":
                    # Assign the id before announcing the call so clients,
                    # the persisted chat and the tool result all agree.
                    event["_id"] = f"call_{uuid.uuid4().hex[:16]}"
                    collected_tool_calls.append(event)
                    # Repair first, so the announced, persisted and executed
                    # arguments are the same; unparsable ones are announced
                    # after the re-ask below.
                    repaired = self._repair_call_arguments(event)
                    if repaired:
                        yield StreamNoticeEvent(level="info", message=repaired)
                    if not event.get("_unparsable"):
                        yield StreamToolCallEvent(
                            name=str(event.get("name", "")),
                            arguments=str(event.get("arguments", "")),
                            tool_call_id=str(event.get("_id", "")),
                        )
                elif etype == "tool_call_start":
                    yield StreamToolCallStartEvent(
                        index=int(event.get("index", 0)),
                        name=str(event.get("name", "")),
                    )
                elif etype == "tool_call_delta":
                    yield StreamToolCallDeltaEvent(
                        index=int(event.get("index", 0)),
                        delta=str(event.get("delta", "")),
                        name=str(event.get("name", "")),
                    )
                elif etype == "context_usage":
                    real_pt = int(event.get("prompt_tokens", 0) or 0)
                    cw = int(event.get("context_window", 0) or 0)
                    observed_ctx = self.runtime.loaded_context_length(model)
                    if observed_ctx:
                        self.token_budget.observe_context_window(model_name, observed_ctx)
                        cw = observed_ctx
                    if real_pt > 0:
                        self._last_prompt_tokens = real_pt
                        if cw > 0:
                            self._last_context_window = cw
                        # Calibrate the local TokenBudget against the real
                        # prompt_eval_count reported by the runtime.
                        if self._last_raw_estimate > 0:
                            self.token_budget.record(
                                model=self._last_model or model_name,
                                predicted=self._last_raw_estimate,
                                actual=real_pt,
                            )
                    completion = int(event.get("completion_tokens", 0) or 0)
                    tps = event.get("tokens_per_second") or _rate_since(completion, first_token_at)
                    yield StreamContextUsageEvent(
                        prompt_tokens=real_pt,
                        completion_tokens=completion,
                        total_tokens=int(event.get("total_tokens", 0) or 0),
                        context_window=cw,
                        tokens_per_second=tps,
                        prompt_tokens_per_second=event.get("prompt_tokens_per_second"),
                    )
                    slow = self._speed_drop_notice(model_name, tps, completion)
                    if slow and not speed_warned:
                        speed_warned = True
                        yield StreamNoticeEvent(level="warn", message=slow)
                elif etype == "error" and event.get("stalled"):
                    # Not an error yet: the loop below retries once.
                    stall_msg = str(event.get("message", "")) or "Model stalled."
                elif etype == "error":
                    msg = str(event.get("message", ""))
                    stream_error_msg = msg
                    yield StreamErrorEvent(message=msg)
                elif etype == "notice":
                    msg = str(event.get("message", ""))
                    if msg and msg not in runtime_notices:
                        runtime_notices.add(msg)
                        level = event.get("level")
                        yield StreamNoticeEvent(
                            level=level if level in {"info", "warn", "error"} else "info",
                            message=msg,
                        )

            # Stall watchdog: the provider closed a request that went silent.
            # Re-send it once; a second silence in a row ends the run.
            if stall_msg and not collected_tool_calls:
                stalls_in_row += 1
                if stalls_in_row > MAX_STALL_RETRIES:
                    yield StreamNoticeEvent(level="error", message=_stall_stop_notice(stall_msg))
                    yield StreamDoneEvent(model=model_name, stop_reason="stalled")
                    return
                yield StreamNoticeEvent(level="warn", message=f"{stall_msg} Retrying once.")
                continue
            stalls_in_row = 0

            if not collected_tool_calls and full_content and '"name"' in full_content:
                recovered = _parse_text_tool_calls(full_content, allowed_tool_names)
                if recovered:
                    yield StreamNoticeEvent(
                        level="info",
                        message=(
                            f"model wrote {len(recovered)} {TEXT_TOOL_CALL_NOTICE} — "
                            "executing them as structured calls."
                        ),
                    )
                    for call in recovered:
                        call["_id"] = f"call_{uuid.uuid4().hex[:16]}"
                        collected_tool_calls.append(call)
                        self._repair_call_arguments(call)
                        yield StreamToolCallEvent(
                            name=call["name"],
                            arguments=call["arguments"],
                            tool_call_id=call["_id"],
                        )
                    # The JSON was the call, not prose for the transcript.
                    full_content = ""

            # Arguments json_repair could not save: one schema-constrained
            # re-ask per call (skipped when the reply was cut off — that
            # would just regenerate a too-long body).
            for call in collected_tool_calls:
                if call.get("_unparsable"):
                    if stream_error_msg != OUTPUT_LIMIT_MESSAGE:
                        yield from self._reask_call_arguments(call, model=model)
                    yield StreamToolCallEvent(
                        name=str(call.get("name", "")),
                        arguments=str(call.get("arguments", "")),
                        tool_call_id=str(call["_id"]),
                    )

            # Recover from runtime-level errors (most importantly HTTP 500
            # "model produced invalid JSON in a tool call") by feeding the
            # error message back to the model as a corrective nudge so the
            # chat doesn't simply stall with a red banner.
            if stream_error_msg and not collected_tool_calls and not full_content.strip():
                if auto_continues_used >= max_auto_continues:
                    yield StreamDoneEvent(model=model_name, stop_reason="error")
                    return
                auto_continues_used += 1
                is_tool_json_error = "invalid JSON in a tool call" in stream_error_msg
                if is_tool_json_error:
                    nudge = (
                        "Your previous tool call failed because its JSON "
                        "arguments were malformed. Runtime said: "
                        f"{stream_error_msg}\n\n"
                        "RETRY the same tool call, but make sure every "
                        "string argument is valid JSON:\n"
                        "  - backslashes must be doubled (\\\\)\n"
                        "  - double quotes must be escaped (\\\")\n"
                        "  - newlines must be \\n, tabs \\t.\n"
                        "Do NOT change the tool name or the intent — just "
                        "fix the escaping and call it again."
                    )
                else:
                    nudge = (
                        "Your previous turn errored out at the runtime level: "
                        f"{stream_error_msg}\n\nRetry the action."
                    )
                yield StreamNoticeEvent(
                    level="info",
                    message=(
                        f"Auto-continue ({auto_continues_used}/{max_auto_continues}): "
                        f"{'tool-call JSON error' if is_tool_json_error else 'runtime error'}"
                    ),
                )
                messages.append({"role": "assistant", "content": ""})
                messages.append({"role": "user", "content": nudge})
                continue

            # Auto-continue when the model produced an empty turn (no text and
            # no tool calls). This happens with reasoning models that "think"
            # but forget to emit a final answer or tool call. Inject a nudge
            # and retry, capped to avoid infinite loops.
            if not collected_tool_calls and not full_content.strip():
                if auto_continues_used >= max_auto_continues:
                    reason = (
                        "Stopped: model produced empty responses for "
                        f"{max_auto_continues + 1} turns in a row "
                        f"(thinking only={had_thinking})."
                    )
                    yield StreamNoticeEvent(level="warn", message=reason)
                    yield StreamDoneEvent(model=model_name, stop_reason="empty_turns")
                    return
                auto_continues_used += 1
                nudge = (
                    "Your previous turn was empty (no text, no tool calls). "
                    "Continue the user's task. If you finished, say so explicitly. "
                    "If you need to call a tool, do it now."
                )
                yield StreamNoticeEvent(
                    level="info",
                    message=(
                        f"Auto-continue ({auto_continues_used}/{max_auto_continues}): empty turn"
                    ),
                )
                messages.append({"role": "assistant", "content": ""})
                messages.append({"role": "user", "content": nudge})
                continue

            if not collected_tool_calls:
                yield StreamDoneEvent(model=model_name, stop_reason="completed")
                return
            auto_continues_used = 0

            # Intermediate turn with tool calls — execute every one of them.
            # Each call produces its own tool_result (success or error JSON),
            # so the model can see exactly which ones worked and which failed
            # before deciding the next turn.
            tc_openai = []
            for tc in collected_tool_calls:
                tc_openai.append(
                    {
                        "id": tc["_id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": _replay_arguments(tc["arguments"]),
                        },
                    }
                )

            assistant_msg: dict[str, Any] = {"role": "assistant"}
            if full_content:
                assistant_msg["content"] = full_content
            if tc_openai:
                assistant_msg["tool_calls"] = tc_openai
            if thinking_parts:
                # Providers drop this unless they need it back
                # (``quirks.send_back_reasoning``, e.g. DeepSeek + tools).
                assistant_msg["reasoning_content"] = "".join(thinking_parts)
            messages.append(assistant_msg)

            for tc in collected_tool_calls:
                name = tc["name"]
                result_value: Any = None
                try:
                    args = _json.loads(tc["arguments"])
                except (ValueError, TypeError):
                    args = None  # rejected below with an example call

                # Authorise at execution time, not only when listing tools:
                # hidden or other-mode tools must not run just because the
                # model guessed their name.
                if name not in allowed_tool_names:
                    result_text = _json.dumps(
                        {
                            "error": "unknown_tool",
                            "message_to_model": (
                                f"Tool '{name}' does not exist or is not available in "
                                f"{mode} mode. Use only these tools: "
                                f"{', '.join(sorted(allowed_tool_names))}."
                            ),
                        },
                        ensure_ascii=False,
                    )
                    stuck = yield from self._emit_tool_result(
                        guard, messages, name=name, args=args, result_text=result_text, tc=tc
                    )
                    if stuck:
                        yield from self._stop_stuck(stuck, model_name)
                        return
                    continue

                needs_confirm = False
                confirm_warning = ""
                try:
                    spec = self.tools.get(name)
                    invalid_args = self._invalid_tool_arguments(name, args, spec, strict=True)
                    if invalid_args is not None:
                        result_text = _json.dumps(invalid_args, ensure_ascii=False)
                        stuck = yield from self._emit_tool_result(
                            guard, messages, name=name, args=args, result_text=result_text, tc=tc
                        )
                        if stuck:
                            yield from self._stop_stuck(stuck, model_name)
                            return
                        continue
                    needs_confirm, confirm_warning = self._confirmation_requirements(
                        name, args, spec
                    )
                except Exception:
                    pass

                if needs_confirm:
                    decision_id = uuid.uuid4().hex
                    decision_q: queue.Queue = queue.Queue(maxsize=1)
                    _PENDING_DECISIONS[decision_id] = decision_q
                    yield StreamToolPendingEvent(
                        decision_id=decision_id,
                        name=name,
                        arguments=str(tc["arguments"]),
                        remember_supported=self._remember_supported(name, args),
                        remember_pattern=self._suggested_remember_pattern(name, args),
                        warning=confirm_warning,
                        tool_call_id=tc["_id"],
                    )
                    try:
                        decision = decision_q.get(timeout=300)
                    except queue.Empty:
                        decision = ConfirmationDecision(approved=False)
                    finally:
                        _PENDING_DECISIONS.pop(decision_id, None)
                    if not decision.approved:
                        result_text = _json.dumps(
                            {"status": "rejected_by_user", "tool": name}
                        )
                        yield StreamToolResultEvent(
                            name=name,
                            result=result_text,
                            tool_call_id=tc["_id"],
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["_id"],
                                "content": result_text,
                            }
                        )
                        continue
                    if decision.remember and self._remember_supported(name, args):
                        try:
                            approval_label = self._persist_remembered_approval(
                                name, args, spec, pattern=decision.remember_pattern
                            )
                            yield StreamNoticeEvent(
                                level="info",
                                message=(
                                    f"Approved {approval_label} for future use in workspace "
                                    f"{self.workspace.root}."
                                ),
                            )
                        except Exception as exc:
                            yield StreamNoticeEvent(
                                level="warn",
                                message=f"Failed to persist approval for {name}: {exc}",
                            )

                try:
                    if name == "task":
                        # The sub-agent loop runs here, not in a tool handler, so
                        # its progress streams as notices; only its final answer
                        # becomes the tool result.
                        result_value = yield from run_task(self, args, model=model)
                    elif needs_confirm:
                        # User-approved: execute directly to bypass policy gate.
                        spec = self.tools.get(name)
                        invalid_args = self._invalid_tool_arguments(name, args, spec)
                        if invalid_args is not None:
                            result_value = invalid_args
                            result_text = _json.dumps(result_value, ensure_ascii=False)
                            yield StreamToolResultEvent(
                                name=name,
                                result=result_text,
                                tool_call_id=tc["_id"],
                            )
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc["_id"],
                                    "content": result_text,
                                }
                            )
                            continue
                        handler = self.tools.handler(name)
                        result_value = handler(args)
                        self.audit.record(
                            tool_name=name,
                            permission=spec.permission.value,
                            arguments=args,
                            result_summary=_summarize_result(result_value),
                            confirmation_required=True,
                        )
                    else:
                        call_result = self.call_tool(name, args)
                        result_value = call_result.result
                    result_text = _json.dumps(result_value, ensure_ascii=False, default=str)
                except Exception as exc:
                    result_text = _json.dumps({"error": str(exc)}, ensure_ascii=False)
                # The client sees exactly what the model sees, so a replayed
                # history is byte-identical to the in-flight one.
                result_text = self._cap_result(result_text, str(tc["_id"]), model_name)

                stuck = yield from self._emit_tool_result(
                    guard, messages, name=name, args=args, result_text=result_text, tc=tc
                )
                if stuck:
                    yield from self._stop_stuck(stuck, model_name)
                    return
                # Phase 2.B.3: surface research progress to the GUI without
                # making it parse tool result JSON.
                stage = _RESEARCH_STAGE_BY_TOOL.get(name)
                if stage and isinstance(result_value, dict):
                    if "error" not in result_value:
                        try:
                            yield StreamResearchProgressEvent(
                                chat_id=self.workspace.chat_id or "",
                                report_id=str(result_value.get("report_id", "")),
                                stage=stage,
                                section_idx=(
                                    int(result_value["section_idx"])
                                    if isinstance(result_value.get("section_idx"), int)
                                    else None
                                ),
                                detail={
                                    k: v
                                    for k, v in result_value.items()
                                    if k in {"status", "title", "count", "sections", "sources"}
                                },
                            )
                        except Exception:
                            pass

        # Reached max_turns without a clean text answer. Tell the user why so
        # they don't see a silent stop, and ask the model for a final summary.
        yield StreamNoticeEvent(
            level="warn",
            message=(
                f"Reached the {max_turns}-turn tool-calling limit. "
                "Asking the model to summarize progress and what is left."
            ),
        )
        messages.append(
            {
                "role": "user",
                "content": (
                    "You've reached the maximum number of tool-call iterations for this "
                    "request. Stop calling tools now. In plain text, summarize: (1) what "
                    "you did, (2) what is still left, (3) any blockers."
                ),
            }
        )
        try:
            for event in self.runtime.chat_stream(
                model=model, messages=messages, tool_schemas=None
            ):
                etype = event.get("type")
                if etype == "delta":
                    yield StreamDeltaEvent(content=event.get("content", ""))
                elif etype == "thinking":
                    yield StreamThinkingEvent(content=event.get("content", ""))
                elif etype == "context_usage":
                    yield StreamContextUsageEvent(
                        prompt_tokens=int(event.get("prompt_tokens", 0) or 0),
                        completion_tokens=int(event.get("completion_tokens", 0) or 0),
                        total_tokens=int(event.get("total_tokens", 0) or 0),
                        context_window=int(event.get("context_window", 0) or 0),
                    )
                elif etype == "error":
                    yield StreamErrorEvent(message=str(event.get("message", "")))
        except Exception as exc:
            yield StreamErrorEvent(message=f"Summary turn failed: {exc}")
        yield StreamDoneEvent(model=model_name, stop_reason="max_turns")

    def _ensure_system_prompt(
        self,
        chat: Chat,
        *,
        mode: str = "agent",
        model_name: str | None = None,
    ) -> Chat:
        """Prepend the system prompt if the chat doesn't already have one.

        The resolved prompt is the FULL system message for the active
        ``(mode, model)`` pair (see
        :func:`codeagents.core.modes.prompts.resolve_prompt`). The only
        thing layered on top is the plan-execution addendum, which is
        situational.
        """
        from codeagents.core.modes.prompts import resolve_prompt

        base_prompt = resolve_prompt(mode, model_name)
        situational = ""
        # Only agent mode has the tools the addendum asks for (mark_step,
        # bash, edit_file); plans are built there.
        if mode == "agent" and self._has_active_plan_for_chat(chat):
            situational += EXECUTE_PLAN_SYSTEM_ADDENDUM
        # Everything here must stay byte-identical between the turns of a
        # session (it is the cached prompt prefix): skills and AGENTS.md
        # change only when files on disk do, the environment block is
        # static; the current directory, its listing and the date go into
        # the latest user message instead (``_append_environment_note``).
        capabilities = capability_prompt_sections(self.workspace)
        # The mode prompt is always first; a client-supplied system message
        # (if any) stays right after it instead of replacing it.
        sys_msg = SystemMessage(
            index=0,
            content=[
                TextContent(
                    text=(
                        f"{base_prompt.rstrip()}\n\n{capabilities}"
                        f"{self._environment_block()}{situational}"
                    )
                )
            ],
        )
        return Chat(
            id=chat.id,
            messages=[sys_msg, *chat.messages],
            meta=chat.meta,
            functions=chat.functions,
        )

    def _environment_block(self) -> str:
        """What the agent has — static for a session, because it sits in
        system message 0: any byte that changes there invalidates the whole
        cached prompt on every turn. The volatile part (current directory,
        its listing, the date) travels in :meth:`_environment_note`."""
        ws = self.workspace
        lines = [
            "## Environment",
            f"- Workspace root: {ws.root} — files you create or edit must stay inside it.",
            "- Relative paths in every tool resolve against the current directory; change "
            "it with the cd tool or `cd` in bash. The current directory, its contents and "
            "today's date are in the <environment> note at the end of the latest user message.",
            f"- OS: {platform.system()} {platform.release()} ({platform.machine()}); "
            "the bash tool runs /bin/bash.",
        ]
        toolchain = _toolchain_summary()
        if toolchain:
            lines.append(f"- Installed: {toolchain}")
        head = ws.root / ".git" / "HEAD"
        if head.is_file():
            try:
                ref = head.read_text(encoding="utf-8").strip()
                lines.append(f"- Git branch: {ref.rsplit('/', 1)[-1]}")
            except OSError:
                pass
        return "\n".join(lines)

    def _environment_note(self) -> str:
        """Where the agent is right now (changes between turns)."""
        ws = self.workspace
        cwd_note = " (outside the workspace: read-only)" if ws.read_only else ""
        # Accepted / rejected edits from the GUI or the diff extension (once).
        edits_note = decisions_note(ws.root)
        return "\n".join(
            [
                "<environment>",
                f"Current directory: {ws.cwd}{cwd_note}",
                f"Contents of the current directory: {_directory_listing(ws.cwd)}",
                f"Date: {date.today().isoformat()}",
                *([edits_note] if edits_note else []),
                "</environment>",
            ]
        )

    def _append_environment_note(self, messages: list[dict[str, Any]]) -> None:
        """Attach :meth:`_environment_note` to the latest user message.

        For this request only — never persisted, so a replay of the history
        is byte-identical to what earlier requests sent and the next turn
        re-prefills only from the previous turn's user message on.
        """
        for i in range(len(messages) - 1, -1, -1):
            message = messages[i]
            if message.get("role") != "user":
                continue
            note = self._environment_note()
            content = message.get("content")
            if isinstance(content, list):
                content = [*content, {"type": "text", "text": note}]
            elif isinstance(content, str) and content:
                content = f"{content}\n\n{note}"
            else:
                content = note
            messages[i] = {**message, "content": content}
            return

    def _restore_cwd(self, chat: Chat) -> None:
        """Resume the directory this chat was in at the end of its last turn."""
        raw = (chat.meta or {}).get("cwd")
        target = Path(raw) if isinstance(raw, str) and raw else self.workspace.root
        try:
            self.workspace.change_cwd(target)
        except Exception:
            self.workspace.cwd = self.workspace.root

    def _fit_context(
        self,
        messages: list[dict[str, Any]],
        *,
        tool_schemas: list[dict[str, Any]] | None,
        model: Any,
        model_name: str,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Keep the next request inside the real context window.

        The prompt is budgeted against the window minus an output reserve
        (:func:`~codeagents.core.budget.params.output_reserve`), so prompt +
        reply always fit. Cheap first: stub out stale tool output and big
        tool-call arguments. Only if that is not enough, fall back to an LLM
        summary.
        """
        notices: list[str] = []
        self._turn_max_tokens = None
        ctx_window = self.token_budget.context_window(model_name)
        output_cap = configured_output_cap(model_name)
        budget = prompt_budget(ctx_window, output_cap)
        estimate = self.token_budget.estimate(
            model=model_name, messages=messages, tools=tool_schemas
        )
        over_elide = bool(ctx_window) and estimate > int(budget * ELIDE_FRACTION)
        if over_elide and self._saved_summary is not None:
            # The summary an earlier request made of these same messages.
            reused = apply_saved_summary(messages, self._saved_summary)
            if reused is not None:
                messages = reused
                self._active_summary = self._saved_summary
                self._compacted = True
                notices.append("context: reused the saved summary of older messages.")
                estimate = self.token_budget.estimate(
                    model=model_name, messages=messages, tools=tool_schemas
                )
            self._saved_summary = None
        if ctx_window and estimate > int(budget * ELIDE_FRACTION):
            saved = _elide_old_context(messages, spill=self._spill_tool_message)
            if saved:
                self._compacted = True
                notices.append(
                    f"context {estimate}/{ctx_window} tokens — elided ~{saved} chars of "
                    "stale tool output (full text saved to files)."
                )
                estimate = self.token_budget.estimate(
                    model=model_name, messages=messages, tools=tool_schemas
                )
        if needs_summary(estimated_tokens=estimate, ctx_window=budget):
            kind = summary_kind(self._turn_mode, messages)
            produced: list[bool] = []

            def summarise(corpus: str) -> str:
                text = self._summarise_corpus(
                    corpus, model=model, kind=kind, target=summary_target_tokens(ctx_window)
                )
                produced.append(bool(text.strip()))
                return text

            result = collapse_messages(messages, summarise=summarise)
            if result.applied:
                if produced and produced[-1]:  # never persist the lossy fallback
                    record = summary_record(
                        messages[result.head_idx : result.tail_start],
                        str(result.new_messages[result.head_idx].get("content", "")),
                        previous=self._active_summary,
                        kind=kind,
                    )
                    if record is not None:
                        self._active_summary = self.context_summary_meta = record
                messages = result.new_messages
                self._compacted = True
                notices.append(
                    f"context cap hit ({estimate}/{ctx_window} tokens) — collapsed "
                    f"{result.dropped} older messages into a {kind} summary."
                )
                estimate = self.token_budget.estimate(
                    model=model_name, messages=messages, tools=tool_schemas
                )
        self._last_estimate = estimate
        self._last_raw_estimate = self.token_budget.estimate_raw(
            messages=messages, tools=tool_schemas
        )
        self._last_context_window = ctx_window
        self._last_model = model_name
        if ctx_window:
            room = output_room(ctx_window, estimate, output_cap)
            # Only override the adapters' default cap when the window, not
            # the per-turn cap, is what limits this reply.
            if room < output_cap:
                self._turn_max_tokens = room
        return messages, notices

    def _cap_result(self, result_text: str, call_id: str, model_name: str) -> str:
        """Cap a tool result to the model's share; the full text is spilled
        to a file the model can page through with read_file."""
        limit = tool_result_max_chars(self.token_budget.context_window(model_name))
        if len(result_text) <= limit:
            return result_text
        path = spill(spill_dir(self.workspace.root, self.workspace.chat_id), call_id, result_text)
        return _cap_tool_text(result_text, limit, spill_note=spill_pointer(path) if path else "")

    def _spill_tool_message(self, message: dict[str, Any]) -> str:
        """Save an old tool result before it is stubbed; returns the pointer."""
        content = message.get("content")
        if not isinstance(content, str):
            return ""
        key = str(message.get("tool_call_id") or "")
        path = spill(spill_dir(self.workspace.root, self.workspace.chat_id), key, content)
        return spill_pointer(path) if path else ""

    def _start_compaction_state(self, chat: Chat, messages: list[dict[str, Any]], mode: str) -> None:
        """Per-request state of _fit_context (saved summary, pinned goal)."""
        saved = (chat.meta or {}).get("context_summary")
        self._saved_summary = saved if isinstance(saved, dict) else None
        self._active_summary = None
        # Persisted into chat meta by the run (surfaces/http/persistence.run_meta).
        self.context_summary_meta = None
        self._compacted = False
        self._turn_mode = mode
        self._goal_users = user_requests(messages)

    def _request_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """What to send: after compaction, the task is repeated at the end."""
        if not self._compacted:
            return messages
        first, latest = (self._goal_users + ["", ""])[:2]
        return with_goal_note(messages, goal_note(first, latest, self._active_plan_digest()))

    def _active_plan_digest(self) -> str:
        """Title and step checklist of this chat's active plan ("" if none)."""
        chat_id = self.workspace.chat_id
        if not chat_id:
            return ""
        try:
            from codeagents.stores.plan import ACTIVE_STATUSES, PlanStore

            for plan in PlanStore.global_default().list():
                if plan.status in ACTIVE_STATUSES and plan.chat_id == chat_id:
                    marks = {"done": "x", "skipped": "~", "in_progress": ">"}
                    steps = "\n".join(
                        f"{s.n}. [{marks.get(s.status, ' ')}] {s.title}" for s in plan.steps
                    )
                    return f"{plan.title} ({plan.done_steps}/{plan.total_steps} done)\n{steps}"
        except Exception:
            return ""
        return ""

    def _emit_tool_result(
        self,
        guard: LoopGuard,
        messages: list[dict[str, Any]],
        *,
        name: str,
        args: Any,
        result_text: str,
        tc: dict[str, Any],
    ) -> Generator[AgentStreamEvent, None, str]:
        """Yield a tool result as the loop guard lets the model see it.

        Appends the ``tool`` message; returns a non-empty explanation when
        the turn must stop (the model is going in circles).
        """
        call_id = str(tc["_id"])
        verdict = guard.observe(
            name=name,
            args=args,
            result_text=result_text,
            read_only=self._is_read_only_tool(name),
            tool_call_id=call_id,
            visible=lambda ref: _tool_message_content(messages, ref),
        )
        yield StreamToolResultEvent(name=name, result=verdict.result_text, tool_call_id=call_id)
        messages.append({"role": "tool", "tool_call_id": call_id, "content": verdict.result_text})
        if verdict.notice:
            yield StreamNoticeEvent(level="warn", message=verdict.notice)
        return verdict.stop

    @staticmethod
    def _stop_stuck(reason: str, model_name: str) -> Generator[AgentStreamEvent, None, None]:
        yield StreamNoticeEvent(level="warn", message=reason)
        yield StreamDoneEvent(model=model_name, stop_reason="stuck")

    def _is_read_only_tool(self, name: str) -> bool:
        try:
            return self.tools.get(name).permission == Permission.READ_ONLY
        except Exception:
            return False

    def _speed_drop_notice(self, model_name: str, tps: float | None, tokens: int) -> str:
        """Track the model's usual decode speed; describe a sharp drop.

        A dense 27–31B model decodes at a steady rate on a given Mac, so a
        turn at half of it points at thermal throttling, swap, or a second
        model competing for the GPU.
        """
        if not tps or tokens < _SPEED_MIN_TOKENS:
            return ""
        baseline, samples = self._speed_baseline.get(model_name, (0.0, 0))
        slow = samples >= _SPEED_MIN_SAMPLES and tps < baseline * SPEED_DROP_FRACTION
        ema = tps if not samples else (1 - _SPEED_EMA_ALPHA) * baseline + _SPEED_EMA_ALPHA * tps
        self._speed_baseline[model_name] = (ema, samples + 1)
        if not slow:
            return ""
        return (
            f"Generation slowed to {tps:.1f} tok/s (usually ~{baseline:.0f} tok/s for "
            f"{model_name}). The Mac may be thermally throttling, swapping, or running "
            "another model at the same time."
        )

    def _turn_limits(self) -> dict[str, Any]:
        """Extra ``chat_stream`` kwargs for the next request (see _fit_context)."""
        if self._turn_max_tokens:
            return {"max_tokens": self._turn_max_tokens}
        return {}

    def _has_active_plan_for_chat(self, chat: Chat) -> bool:
        """Whether the chat has any plan that's still draft/building."""
        try:
            from codeagents.stores.plan import ACTIVE_STATUSES, PlanStore

            store = PlanStore.global_default()
            chat_id = chat.id or ""
            for plan in store.list():
                if plan.status not in ACTIVE_STATUSES:
                    continue
                if not chat_id or plan.chat_id == chat_id:
                    return True
        except Exception:
            return False
        return False

    def _summarise_corpus(
        self, corpus: str, *, model: Any, kind: str = "code", target: int = 400
    ) -> str:
        """Run a short non-streaming summary call. Used by collapse_messages."""
        msgs = [
            {"role": "system", "content": summary_prompt(kind, target)},
            {"role": "user", "content": corpus},
        ]
        try:
            stream = self.runtime.chat_stream(model=model, messages=msgs)
            buf: list[str] = []
            for ev in stream:
                if ev.get("type") == "delta":
                    buf.append(str(ev.get("content", "")))
            return "".join(buf).strip()
        except Exception:
            return ""

    def _inject_auto_recall(self, messages: list[dict[str, Any]]) -> None:
        """Insert a hidden auto-recall system block before the last user msg.

        No-op when:
          * the chat is too short (< auto_recall.MIN_HISTORY messages),
          * there's no active chat folder yet,
          * the embedding client is unavailable / offline,
          * no message scored above the threshold.
        """
        # Find the latest user message text.
        last_user: str = ""
        last_user_idx: int = -1
        for i in range(len(messages) - 1, -1, -1):
            m = messages[i]
            if m.get("role") == "user":
                content = m.get("content")
                if isinstance(content, str):
                    last_user = content
                elif isinstance(content, list):
                    parts: list[str] = []
                    for c in content:
                        if isinstance(c, dict) and isinstance(c.get("text"), str):
                            parts.append(c["text"])
                        elif isinstance(c, str):
                            parts.append(c)
                    last_user = "\n".join(parts)
                last_user_idx = i
                break
        if last_user_idx < 0 or not last_user.strip():
            return

        chat_id = (self.workspace.chat_id or "").strip()
        chat_dir: Path | None = None
        if chat_id:
            try:
                from codeagents.stores.chat import default_chats_dir

                chat_dir = default_chats_dir() / chat_id
            except Exception:
                chat_dir = None

        result = maybe_recall(
            chat_dir=chat_dir,
            history_len=len(messages),
            last_user_text=last_user,
            embedding_client=self.runtime,
            embedding_model=self.config.runtime.embedding_model or None,
        )
        if not result.system_text:
            return

        # NOTE: keep keys to {role, content} only - some OpenAI-compatible
        # backends reject unknown fields. Track auto-recall in the audit log
        # below rather than annotating the message itself.
        messages.insert(last_user_idx, {"role": "system", "content": result.system_text})
        try:
            self.audit.record(
                tool_name="auto_recall",
                permission="read_only",
                arguments={"hit_count": result.hit_count, "top_score": result.top_score},
                result_summary=f"injected {result.hit_count} hits ({result.estimate_chars} chars)",
                confirmation_required=False,
            )
        except Exception:
            pass

    def _agent_tools_as_specs(
        self,
        *,
        allowed_permissions: set[Permission] | None = None,
        mode: str | None = None,
    ) -> list[FunctionSpec]:
        """Convert registered tools into FunctionSpec with proper JSON Schema parameters.

        ``mode`` (Phase 2.A.2) further trims the visible toolbox via
        ``mode_tools.filter_for_mode``. ``allowed_permissions`` is the
        permission-level filter that already existed.
        """
        cache_key = (
            "__all__"
            if allowed_permissions is None
            else ",".join(sorted(p.value for p in allowed_permissions))
        )
        if mode:
            cache_key = f"{cache_key}|mode={mode}"
        cached = self._tool_specs_cache.get(cache_key)
        if cached is not None:
            return cached

        specs: list[FunctionSpec] = []
        for ts in self.tools.list():
            if allowed_permissions is not None and ts.permission not in allowed_permissions:
                continue
            # Without a running language server these tools can only fail;
            # don't spend prompt tokens advertising them.
            if self.lsp is None and ts.name in _LSP_TOOL_NAMES:
                continue
            if ts.mcp_input_schema:
                params = function_parameters_from_json_schema(ts.mcp_input_schema)
            else:
                params = []
                for p in ts.params:
                    schema: dict[str, Any] = {"type": p.type}
                    if p.enum:
                        schema["enum"] = list(p.enum)
                    params.append(
                        FunctionParameter(
                            name=p.name,
                            schema=schema,
                            description=p.description,
                            required=p.required,
                        )
                    )
            specs.append(
                FunctionSpec(
                    name=ts.name,
                    description=ts.description or "",
                    parameters=params,
                )
            )
        if mode:
            specs = filter_for_mode(mode, specs)
        self._tool_specs_cache[cache_key] = specs
        return specs

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> ToolCallResult:
        spec = self.tools.get(tool_name)
        invalid_args = self._invalid_tool_arguments(tool_name, arguments, spec)
        if invalid_args is not None:
            self.audit.record(
                tool_name=tool_name,
                permission=spec.permission.value,
                arguments=arguments,
                result_summary=_summarize_result(invalid_args),
                confirmation_required=False,
            )
            return ToolCallResult(
                tool_name=tool_name,
                result=invalid_args,
                confirmation_required=False,
            )
        confirmation_required, _warning = self._confirmation_requirements(
            tool_name, arguments, spec
        )
        blocked = self._network_block(tool_name, arguments, spec)
        if blocked is not None:
            result = blocked
        elif confirmation_required:
            result = {"status": "confirmation_required", "tool": tool_name}
        else:
            handler = self.tools.handler(tool_name)
            result = handler(arguments)

        self.audit.record(
            tool_name=tool_name,
            permission=spec.permission.value,
            arguments=arguments,
            result_summary=_summarize_result(result),
            confirmation_required=confirmation_required,
        )
        return ToolCallResult(
            tool_name=tool_name,
            result=result,
            confirmation_required=confirmation_required,
        )

    def _invalid_tool_arguments(
        self, tool_name: str, arguments: Any, spec: ToolSpec, *, strict: bool = False
    ) -> dict[str, Any] | None:
        """Error payload for arguments that do not fit the tool, else None.

        Every error carries a correct ``example`` call. ``strict`` (the
        agent loop) also rejects missing required parameters and wrong
        types before the tool runs; other callers keep the handlers' own
        defaults.
        """
        types, _required = tool_parameters(spec)
        allowed = set(types)
        example = example_call(spec, arguments)
        if not isinstance(arguments, dict):
            reason = (
                "The arguments are not valid JSON."
                if arguments is None
                else "Tool arguments must be a JSON object."
            )
            return {
                "error": "invalid_tool_arguments",
                "status": "rejected_invalid_arguments",
                "tool": tool_name,
                "reason": reason,
                "allowed_arguments": sorted(allowed),
                "example": example,
                "message_to_model": (
                    f"{reason} Retry {tool_name} with one JSON object matching the tool "
                    f"schema, for example: {example}"
                ),
            }
        extra = sorted(key for key in arguments if key not in allowed)
        if extra:
            return {
                "error": "invalid_tool_arguments",
                "status": "rejected_invalid_arguments",
                "tool": tool_name,
                "reason": "The model passed unsupported extra arguments to the tool.",
                "extra_arguments": extra,
                "allowed_arguments": sorted(allowed),
                "example": example,
                "message_to_model": (
                    f"Do not call {tool_name} with unsupported arguments: {', '.join(extra)}. "
                    f"Allowed arguments are: {', '.join(sorted(allowed)) or '(none)'}. "
                    f"Retry the tool call using only the declared schema fields, for "
                    f"example: {example}"
                ),
            }
        if not strict:
            return None
        missing, wrong = schema_problems(spec, arguments)
        if not missing and not wrong:
            return None
        problems = [f"missing required: {', '.join(missing)}"] if missing else []
        problems += wrong
        return {
            "error": "invalid_tool_arguments",
            "status": "rejected_invalid_arguments",
            "tool": tool_name,
            "reason": "; ".join(problems),
            "missing_arguments": missing,
            "wrong_types": wrong,
            "example": example,
            "message_to_model": (
                f"The {tool_name} call does not match its schema ({'; '.join(problems)}). "
                f"Retry with all required arguments at the top level, for example: {example}"
            ),
        }

    def _repair_call_arguments(self, call: dict[str, Any]) -> str:
        """Repair a tool call's arguments in place (see tool_repair).

        Sets ``call["_unparsable"]`` when no JSON could be recovered; returns
        a notice naming the fixes, or "" when nothing changed.
        """
        name = str(call.get("name", ""))
        raw = call.get("arguments")
        args, repaired = parse_arguments(raw)
        if args is None:
            call["_unparsable"] = True
            return ""
        if not isinstance(raw, str) or not raw.strip():
            call["arguments"] = json.dumps(args, ensure_ascii=False)  # "" → "{}"
        fixes = ["fixed malformed JSON"] if repaired else []
        if isinstance(args, dict):
            try:
                spec = self.tools.get(name)
            except Exception:
                spec = None
            if spec is not None:
                args, coerced = coerce_arguments(spec, args)
                fixes += coerced
        if not fixes:
            return ""
        call["arguments"] = json.dumps(args, ensure_ascii=False)
        return f"Repaired {name} arguments: {', '.join(fixes)}."

    def _reask_call_arguments(
        self, call: dict[str, Any], *, model: Any
    ) -> Generator[AgentStreamEvent, None, None]:
        """One schema-constrained request for just this call's arguments."""
        raw = call.get("arguments")
        complete = getattr(self.runtime, "complete_json", None)
        if complete is None or not isinstance(raw, str) or len(raw) > REASK_MAX_CHARS:
            return
        try:
            spec = self.tools.get(str(call.get("name", "")))
            text = complete(
                model=model, messages=reask_messages(spec, raw), schema=tool_json_schema(spec)
            )
        except Exception:
            return
        args, _ = parse_arguments(text) if text else (None, False)
        if not isinstance(args, dict):
            return
        args, _ = coerce_arguments(spec, args)
        call["arguments"] = json.dumps(args, ensure_ascii=False)
        call.pop("_unparsable", None)
        yield StreamNoticeEvent(
            level="info",
            message=(
                f"{spec.name} arguments were not valid JSON; re-asked the model for them "
                "with the tool's schema enforced."
            ),
        )

    def _confirmation_requirements(
        self, tool_name: str, arguments: dict[str, Any], spec: ToolSpec
    ) -> tuple[bool, str]:
        if spec.permission == Permission.NETWORK:
            return self._network_confirmation(tool_name, arguments, spec)
        if tool_name in _SHELL_TOOL_NAMES:
            forced = self._shell_forced_confirmation(arguments)
            if forced is not None:
                return forced
        if not self.policy.requires_confirmation(spec.permission):
            return False, ""
        warning = self._confirmation_warning(tool_name, arguments)
        argv = self._shell_argv(tool_name, arguments)
        if (
            argv
            and not warning
            and self.approvals.is_shell_command_approved(argv, spec.permission)
        ):
            return False, ""
        if tool_name in _SHELL_TOOL_NAMES:
            return True, warning
        if not warning and self.approvals.is_tool_approved(tool_name, spec.permission):
            return False, ""
        return True, warning

    def _shell_forced_confirmation(self, arguments: dict[str, Any]) -> tuple[bool, str] | None:
        """Shell decisions that no policy or remembered approval can change.

        A command the bash tool refuses anyway (``rm``) needs no prompt; a
        destructive one (``find -delete``, ``git clean -f`` …) or a run
        outside the sandbox always asks, and is never remembered.
        """
        from codeagents.tools.shell import bash_refusal, wants_unsandboxed

        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return None
        if bash_refusal(command):
            return False, ""
        reason = destructive_reason(command)
        if reason:
            return True, (
                f"BIG WARNING: this command looks destructive ({reason}) — it can delete or "
                "discard data. Approve only if that is intended; it cannot be remembered."
            )
        if wants_unsandboxed(arguments):
            return True, (
                "BIG WARNING: this command asks to run OUTSIDE the bash sandbox, with write "
                "access to everything your user can write. Approve once only if needed; it "
                "cannot be remembered."
            )
        return None

    def _network_confirmation(
        self, tool_name: str, arguments: dict[str, Any], spec: ToolSpec
    ) -> tuple[bool, str]:
        goes_online, host = network_target(tool_name, arguments)
        if not goes_online or self.policy.network.decide(host) != "ask":
            # "deny" is refused by call_tool, not prompted.
            return False, ""
        if host and self.approvals.is_network_host_approved(host):
            return False, ""
        if not host and self.approvals.is_tool_approved(tool_name, spec.permission):
            return False, ""
        return True, ""

    def _network_block(
        self, tool_name: str, arguments: dict[str, Any], spec: ToolSpec
    ) -> dict[str, Any] | None:
        if spec.permission != Permission.NETWORK:
            return None
        goes_online, host = network_target(tool_name, arguments)
        if not goes_online or self.policy.network.decide(host) != "deny":
            return None
        allowed = ", ".join(self.policy.network.allow_domains) or "none"
        return {
            "error": "network_disabled",
            "status": "blocked_by_policy",
            "tool": tool_name,
            "host": host,
            "message_to_model": (
                "Network access is turned off by the user's policy ([network] policy = "
                f"\"never\" in registry/permissions.toml). Reachable hosts: {allowed}. Do not "
                "retry; answer from what you already know or tell the user what you need."
            ),
        }

    def _remember_supported(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        if tool_name in _SHELL_TOOL_NAMES:
            if self._shell_forced_confirmation(arguments) is not None:
                return False
            return self._shell_argv(tool_name, arguments) is not None
        return not self._confirmation_warning(tool_name, arguments)

    def _suggested_remember_pattern(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> str | None:
        """A broader "remember" offer for shell commands (``python3 -m pytest *``)."""
        if not self._remember_supported(tool_name, arguments):
            return None
        argv = self._shell_argv(tool_name, arguments)
        return suggest_pattern(argv) if argv else None

    def _persist_remembered_approval(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        spec: ToolSpec,
        *,
        pattern: str | None = None,
    ) -> str:
        from codeagents.core.command_policy import canonical_command, pattern_matches

        argv = self._shell_argv(tool_name, arguments)
        if argv:
            # A pattern is remembered only if it covers this very command
            # and is not too broad (``python3 *``); otherwise the exact line.
            if pattern and pattern_problem(pattern) is None and pattern_matches(pattern, argv):
                self.approvals.approve_shell_pattern(pattern, spec.permission)
                return f"shell commands matching `{pattern}`"
            self.approvals.approve_shell_command(argv, spec.permission)
            return f"shell command `{canonical_command(argv)}`"
        if spec.permission == Permission.NETWORK:
            _online, host = network_target(tool_name, arguments)
            if host:
                self.approvals.approve_network_host(host)
                return f"network access to {host}"
        self.approvals.approve_tool(tool_name, spec.permission)
        return tool_name

    def _confirmation_warning(self, tool_name: str, arguments: dict[str, Any]) -> str:
        if tool_name in _SHELL_TOOL_NAMES:
            command = arguments.get("command")
            if not isinstance(command, str) or not command.strip():
                return ""
            if self._shell_argv(tool_name, arguments) is None:
                return (
                    "BIG WARNING: this shell command uses shell syntax such as pipes, "
                    "redirects, variables, subcommands, or command chaining. Persistent "
                    "approval will NOT apply; this requires a one-time decision."
                )
            return ""
        if tool_name != "rm":
            return ""
        raw_path = arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            return "BIG WARNING: rm requested without a valid path. Persistent approval will not apply."
        try:
            resolved = self.workspace.resolve_inside(raw_path)
        except Exception:
            return (
                "BIG WARNING: rm requested a path outside the current workspace. "
                "Persistent approval will NOT apply; this requires a one-time decision "
                "and the workspace-scoped rm tool will reject paths outside the workspace."
            )
        if resolved == self.workspace.root:
            return (
                "BIG WARNING: rm requested the workspace root. Persistent approval will "
                "NOT apply and the rm tool will refuse to delete it."
            )
        try:
            rel = resolved.relative_to(self.workspace.root)
        except ValueError:
            return (
                "BIG WARNING: rm requested a path outside the current workspace. "
                "Persistent approval will NOT apply."
            )
        if rel.parts and rel.parts[0] == ".codeagents":
            return (
                "BIG WARNING: rm requested CodeAgents internal state. Persistent "
                "approval will NOT apply and the rm tool will refuse to delete it."
            )
        return ""

    def _shell_argv(self, tool_name: str, arguments: dict[str, Any]) -> list[str] | None:
        """argv of a plain shell command (no pipes, ``;``, ``$``…), else None.

        Only such commands can be covered by a remembered approval.
        """
        if tool_name not in _SHELL_TOOL_NAMES:
            return None
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return None
        if _has_shell_metacharacters(command):
            return None
        try:
            argv = shlex.split(command)
        except ValueError:
            return None
        # A remembered approval for `git` must not also cover `./evil/git`.
        if not argv or "/" in argv[0]:
            return None
        return argv

    def _with_workspace_context(self, prompt: str, *, task: str | None) -> str:
        if task not in CODING_TASKS:
            return prompt
        context = self._workspace_context_text(prompt)
        return f"{context}\n\nUser request:\n{prompt}"

    def _chat_with_workspace_context(self, chat: Chat) -> Chat:
        latest_prompt = ""
        for message in reversed(chat.messages):
            if message.role == "user":
                latest_prompt = message.text()
                break
        context = self._workspace_context_text(latest_prompt)
        context_message = SystemMessage(
            index=0,
            content=[
                TextContent(
                    text=(
                        "Use this as the current working directory context for the "
                        f"conversation:\n{context}"
                    )
                )
            ],
        )
        return Chat(
            messages=[context_message, *chat.messages],
            meta={**chat.meta, "workspace": str(self.workspace.root)},
            functions=chat.functions,
        )

    def _workspace_context_text(self, prompt: str = "") -> str:
        build_index(self.workspace.root)
        summary = index_summary(self.workspace.root)
        languages = summary.get("languages", {})
        top_dirs = summary.get("top_dirs", {})
        language_text = (
            ", ".join(f"{name}={count}" for name, count in languages.items()) or "none"
        )
        dir_text = (
            ", ".join(f"{name}={count}" for name, count in top_dirs.items()) or "none"
        )
        relevant_text = ""
        if prompt.strip():
            semantic = int(summary.get("embedded_chunks", 0) or 0) > 0
            try:
                results = search_index(
                    self.workspace.root,
                    prompt,
                    semantic=semantic,
                    embedding_client=self.runtime if semantic else None,
                    embedding_model=(
                        self.config.runtime.embedding_model if semantic else None
                    ),
                    limit=8,
                )
            except Exception:
                results = search_index(
                    self.workspace.root, prompt, semantic=False, limit=8
                )
            if results:
                relevant_text = "\nRelevant indexed matches:\n" + "\n".join(
                    f"- {result.path}:{result.start_line}-{result.end_line} "
                    f"({result.kind}, score={result.score:.2f}) {result.preview}"
                    for result in results
                )
        return (
            f"Current workspace: {self.workspace.root}\n"
            f"Indexed files: {summary.get('files', 0)}\n"
            f"Indexed symbols: {summary.get('symbols', 0)}\n"
            f"Indexed chunks: {summary.get('chunks', 0)}\n"
            f"Embedded chunks: {summary.get('embedded_chunks', 0)}\n"
            f"Languages: {language_text}\n"
            f"Top paths: {dir_text}"
            f"{relevant_text}"
        )


