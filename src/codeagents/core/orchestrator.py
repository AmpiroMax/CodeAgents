from __future__ import annotations

import functools
import json
import platform
import re
import shlex
import shutil
import subprocess
import time
from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import CancelledError
from datetime import date
from pathlib import Path
from typing import Any

from codeagents.core.routing import (
    CODING_TASKS,
    ToolCallResult,
    allowed_permissions_for_mode as _allowed_permissions_for_mode,  # noqa: F401 (re-exported)
    has_shell_metacharacters as _has_shell_metacharacters,
    submit_confirmation,
    summarize_result as _summarize_result,
)
from codeagents.observability.audit import AuditLog
from codeagents.core.config import PROJECT_ROOT, AppConfig, ModelProfile, load_app_config
from codeagents.core.runtime.router import ModelRouter
from codeagents.core.model_confirmation import ASK_USER_REASON, reason_parameter
from codeagents.core.permissions import (
    Permission,
    PermissionPolicy,
    WorkspaceApprovalStore,
    load_permission_policy,
    network_targets,
)
from codeagents.core.shell_inspection import inspection_script
from codeagents.core.command_policy import destructive_reason, pattern_problem, suggest_pattern
from codeagents.core.runtime.providers import RoutedRuntime
from codeagents.core.runtime.providers.base import pop_reasoning
from codeagents.core.runtime.providers.openai_compat import can_start_local
from codeagents.core.runtime.providers.registry import configured_reasoning_replay
from codeagents.core.runtime.reasoning import OLLAMA_PREVIOUS_REASONING, ReasoningReplay
from codeagents.core.schemas import (
    AssistantMessage,
    Chat,
    FunctionParameter,
    FunctionSpec,
    function_parameters_from_json_schema,
    latest_assistant_reasoning,
    SystemMessage,
    TextContent,
    ThinkingContent,
)
from codeagents.core.stream_events import (
    AgentStreamEvent,
    StreamDoneEvent,
    StreamErrorEvent,
    StreamNoticeEvent,
    StreamToolResultEvent,
)


from codeagents.capabilities import capability_prompt_sections
from codeagents.core.conversation.auto_recall import inject_auto_recall
from codeagents.surfaces.mcp.bridge import Catalog, MCPToolRegistry
from codeagents.core.modes import filter_for_mode, mcp_visible, normalize_mode
from codeagents.tools.filesystem import FileTool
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
    FittedHistory,
    PromptTooLarge,
    active_tool_tail,
    apply_saved_summary,
    archive_history,
    goal_note,
    history_pointer,
    render_compacted_prompt,
    shell_prompt_result,
    smaller_prompts,
    spill,
    spill_dir,
    spill_exact,
    spill_pointer,
    checkpoint_record,
    first_user_request,
)
from codeagents.core.conversation.context_fitting import (
    ELIDE_FRACTION,
    OTHER_PROMPT_TARGET,
    START_PROMPT_TARGET,
    TOOL_PROMPT_TARGET,
    ContextFitPolicy,
)
from codeagents.core.conversation.summarisation import (
    KEEP_TAIL,
    collapse_messages,
    is_summary_block,
    recent_file_changes,
    summary_kind,
    summary_prompt,
    summary_target_tokens,
    tool_preview,
    tool_result_digest,
)
from codeagents.core.budget.context_overrides import context_preferences
from codeagents.core.budget.params import configured_output_cap, output_room, prompt_budget
from codeagents.core.loop import run_agent_loop
# Re-exported: persistence, sub-agents and tests import these from here.
from codeagents.core.loop.model_call import MAX_STALL_RETRIES  # noqa: F401
from codeagents.core.loop.tool_calls import (  # noqa: F401
    TEXT_TOOL_CALL_NOTICE,
    parse_text_tool_calls as _parse_text_tool_calls,
)
from codeagents.core.budget.token_counter import TokenBudget
from codeagents.tools import (
    NATIVE_TOOL_SPECS,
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

from codeagents.core.conversation.policies import WORKING_CHECKLIST_ADDENDUM

# ─── Context hygiene ─────────────────────────────────────────────────
# Every tool result is appended to the prompt of every later request, so
# one unbounded result (a 2k-line file, a raw web page) can eat the whole
# window of a local model. 12k chars (~3.5k tokens) is ~10% of a 32k
# window; bigger windows get proportionally more (tool_result_max_chars).
TOOL_RESULT_MAX_CHARS = 12_000
_TOOL_RESULT_CHARS_PER_CTX_TOKEN = 0.375
_TOOL_RESULT_MAX_CHARS_CEILING = 48_000
ELIDE_KEEP_LAST_TOOL_RESULTS = 4
ACTIVE_TOOL_BATCHES = 2
ROLLING_TOOL_BATCHES = 5
_ELIDE_MIN_CHARS = 600
_ELIDE_ARG_MIN_CHARS = 400

_SHELL_TOOL_NAMES = frozenset({"bash"})

# ─── Speed ───────────────────────────────────────────────────────────
# (The stall watchdog lives in codeagents.core.loop.model_call.)
# Decode speed below this share of the model's usual speed is reported.
SPEED_DROP_FRACTION = 0.5
_SPEED_MIN_TOKENS = 32  # shorter replies time too noisily
_SPEED_MIN_SAMPLES = 3
_SPEED_EMA_ALPHA = 0.3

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
    if ctx_window <= 0:
        return TOOL_RESULT_MAX_CHARS
    return max(512, min(_TOOL_RESULT_MAX_CHARS_CEILING, scaled))


def _cap_tool_text(
    text: str, limit: int = TOOL_RESULT_MAX_CHARS, *, spill_note: str = "", kind: str = "this tool result",
) -> str:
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
        f"{text[:head]}\n…[{omitted} chars omitted from {kind}. {how}]…\n"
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
    keep_arguments: bool = False,
    enough: Callable[[str, str], bool] | None = None,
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
    stale = [
        i for i in (tool_idx[:-keep_last] if keep_last else tool_idx) if i < last_assistant
    ]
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
            if enough is not None and enough(content, stub):
                break
    if not stale or keep_arguments:
        return saved
    for i, m in enumerate(messages[:stale[-1]]):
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

class AgentCore:
    def __init__(
        self,
        *,
        workspace: Workspace,
        config: AppConfig | None = None,
        policy: PermissionPolicy | None = None,
        prepare_model: Callable[[ModelProfile], None] | None = None,
    ) -> None:
        self.workspace = workspace
        self.prepare_model = prepare_model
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
        self.tools = MCPToolRegistry(PROJECT_ROOT / "registry" / "mcp.toml")
        register_native_specs(self.tools, NATIVE_TOOL_SPECS)
        register_all_native_tools(self.tools, workspace, lsp=self.lsp)
        self._tool_specs_cache: dict[str | None, list[FunctionSpec]] = {}
        # Model-only text of recent user turns, keyed by their raw history prefix.
        self.user_prompt_cache: deque[tuple[str, str]] = deque(maxlen=16)
        self.token_budget = TokenBudget.for_workspace(workspace.root)
        # Last observed real prompt_tokens, surfaced via /budget/preview
        # so the GUI can show "tokens: last X · next ~Y / ctx".
        self._last_prompt_tokens: int = 0
        self._cached_prompt_tokens = 0
        self.last_prompt_snapshot: tuple[str, bytes, list[Any]] | None = None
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
        self._resuming_interruption = False
        self._steering_cancelled_run = False
        self._start_fit_pending = False
        self._full_fit_history: list[dict[str, Any]] | None = None
        self._fit_retained_count = 0
        self._last_fit: FittedHistory | None = None
        self._last_discovery_focus: tuple[tuple[Any, ...], tuple[str, ...] | None] | None = None
        self._active_summary: dict[str, Any] | None = None
        self._history_evidence: Path | None = None
        self._history_sources: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
        self._restore_latest_reasoning = False
        self._keep_tool_reasoning = False
        self._ollama_previous_reasoning: tuple[
            Path | None, dict[str, Any], dict[str, Any], dict[str, Any]
        ] | None = None
        self._pruned_tool_digest = ""
        self._latest_instruction: dict[str, Any] | None = None
        self._summary_attempted = False
        self.context_summary_meta: dict[str, Any] | None = None
        self._compacted = False
        self._turn_goal_note = ""
        self._turn_mode = "agent"
        self._original_request = ""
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
        if self.prepare_model:
            self.prepare_model(model)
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
        if self.prepare_model:
            self.prepare_model(model)
        if task in CODING_TASKS:
            chat = self._chat_with_workspace_context(chat)
        return self.runtime.chat(model=model, chat=chat)

    def complete_chat_stream(
        self, chat: Chat, *, task: str | None = "general", full_access: bool = False,
        minimal_access: bool = False,
    ) -> Generator[AgentStreamEvent, None, None]:
        """Stream tokens with automatic tool-calling loop.

        Events are forwarded in real-time for responsive streaming.
        If the turn ends with tool calls, we execute them and continue.
        The TUI handles visual reclassification of deltas as thinking
        when tool_calls follow.

        The loop runs as stages in :mod:`codeagents.core.loop` (prepare,
        call the model, parse tool calls, run tools, continue or stop);
        they call back into this object for routing, context fitting,
        tool policy and execution.
        """
        self.workspace.permission_level = "default"
        if normalize_mode(chat.meta.get("mode", "agent")) == "agent":
            if minimal_access:
                self.workspace.permission_level = "minimal"
            elif full_access:
                self.workspace.permission_level = "full_access"
        try:
            yield from run_agent_loop(self, chat, task=task)
        except PromptTooLarge as exc:
            yield StreamErrorEvent(message=str(exc))
            yield StreamDoneEvent(model=self._last_model, stop_reason="error")
        finally:
            self.workspace.permission_level = "default"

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
        :func:`codeagents.core.modes.prompts.resolve_prompt`). In Agent mode,
        explain how to use the per-turn checklist snapshot.
        """
        from codeagents.core.modes.prompts import resolve_prompt

        base_prompt = resolve_prompt(mode, model_name, permission_level=self.workspace.permission_level)
        checklist_guidance = WORKING_CHECKLIST_ADDENDUM if mode == "agent" else ""
        # Everything here must stay byte-identical between the turns of a
        # session (it is the cached prompt prefix): skills and AGENTS.md
        # change only when files on disk do, the environment block is
        # static; the current directory, its listing and the date go into
        # the latest user message instead (``_append_environment_note``).
        include_skills = mode != "agent" or chat.functions is None or any(
            tool.name == "use_skill" for tool in chat.functions
        )
        capabilities = capability_prompt_sections(self.workspace, include_skills=include_skills)
        # The mode prompt is always first; a client-supplied system message
        # (if any) stays right after it instead of replacing it.
        sys_msg = SystemMessage(
            index=0,
            content=[
                TextContent(
                    text=(
                        f"{base_prompt.rstrip()}\n\n{capabilities}"
                        f"{self._environment_block()}{checklist_guidance}"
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
            "- Chat replies support Markdown. To show a screenshot or render, embed its actual "
            "workspace file in the reply: ![Short description](<path/to/frame.png>). "
            "For a clickable image link use [Open image](<path/to/frame.png>). "
            "Use the real path relative to the workspace root, or an absolute path inside it. "
            "Angle brackets allow spaces. Write the Markdown directly outside code blocks.",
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

    def _append_environment_note(self, messages: list[dict[str, Any]], *, mode: str = "",
                                 plan_checklist: str | None = None) -> None:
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
            if mode == "agent" and plan_checklist is None:
                plan_checklist = self._active_plan_digest()
            if plan_checklist:
                note += f"\n\nSaved working steps at turn start (later tool results supersede this snapshot):\n{plan_checklist}"
            if mode in {"agent", "plan"}:
                from codeagents.core.conversation.file_mentions import file_mention_note

                text = content if isinstance(content, str) else " ".join(
                    part["text"] for part in content or []
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                )
                excerpts = file_mention_note(self.workspace, text)
                if excerpts:
                    note = f"{note}\n\n{excerpts}"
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

    def _start_schema_pressure(
        self, messages: list[dict[str, Any]], *, model: Any, tool_schemas: list[dict[str, Any]] | None,
    ) -> bool:
        if self._resuming_interruption:
            return False
        return self._over_start_schema_budget(messages, model=model, tool_schemas=tool_schemas)

    def _over_start_schema_budget(
        self, messages: list[dict[str, Any]], *, model: Any, tool_schemas: list[dict[str, Any]] | None,
    ) -> bool:
        """Check whether the schemas fit alongside the input compaction must keep."""
        latest = self._latest_instruction
        if latest is None:
            latest = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        required = [
            m for m in messages if m is latest
            or (m.get("role") in {"system", "developer"} and not is_summary_block(m))
        ]
        tool_tokens, other_tokens = self.token_budget.estimate_raw_parts(
            messages=required, tools=tool_schemas,
        )
        if self.token_budget.calibrated(model.name, tool_tokens) > TOOL_PROMPT_TARGET:
            return True
        estimate = self.token_budget.calibrated(model.name, tool_tokens + other_tokens)
        window = self._effective_context_window(model)
        budget = prompt_budget(window, configured_output_cap(model.name))
        target = min(START_PROMPT_TARGET, budget or START_PROMPT_TARGET)
        if estimate <= int(target * ELIDE_FRACTION):
            return False
        exact = self.runtime.count_prompt_tokens(model, messages=required, tool_schemas=tool_schemas)
        return (exact if exact is not None else estimate) > target

    def _context_scope(self, model: Any) -> tuple[Any, ...]:
        provider = self.config.provider_for(model)
        return (self.workspace.chat_id, self.workspace.root, self.workspace.permission_level, self._turn_mode,
                model.key, model.name, provider.id, provider.kind, provider.base_url)

    def _restore_discovery_focus(self, model: Any) -> tuple[str, ...] | None:
        previous = self._last_discovery_focus
        if self._resuming_interruption and previous is not None and previous[0] == self._context_scope(model):
            return previous[1]
        return None

    def _effective_context_window(self, model: Any) -> int:
        provider = self.config.provider_for(model)
        ctx_window = self.token_budget.context_window(model.name)
        if can_start_local(provider) or (
            provider.kind == "ollama" and provider.locality == "local" and not model.name.lower().endswith("-cloud")
        ):
            ctx_window = context_preferences(model.key).clamp(ctx_window)
        return ctx_window

    def _reasoning_replay(self, model: ModelProfile) -> ReasoningReplay:
        resolve = getattr(self.runtime, "reasoning_replay", None)
        if resolve is not None:
            return resolve(model)
        return configured_reasoning_replay(self.config.provider_for(model), model)

    def _fit_context(
        self,
        messages: list[dict[str, Any]],
        *,
        tool_schemas: list[dict[str, Any]] | None,
        model: Any,
        model_name: str,
        recovering: bool = False,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Keep the next request inside the real context window.

        Budget against the window minus an output reserve. Archive before
        replacing stale results or completed history.
        """
        notices: list[str] = []
        self._turn_max_tokens = None
        provider = self.config.provider_for(model)
        ctx_window = self._effective_context_window(model)
        output_cap = configured_output_cap(model_name)
        budget = prompt_budget(ctx_window, output_cap)
        first_fit = self._start_fit_pending
        interrupted = self._resuming_interruption
        self._start_fit_pending = False
        self._resuming_interruption = False
        if first_fit:
            self._full_fit_history = messages.copy()
        elif self._full_fit_history is not None:
            self._full_fit_history.extend(messages[self._fit_retained_count:])
        replay = self._reasoning_replay(model)
        self._keep_tool_reasoning = replay.qwen_variant is not None
        self._restore_latest_reasoning = replay.latest
        replay_thinking = replay.latest or replay.history_model is not None
        scope = self._context_scope(model)
        preserved = False
        reused_summary = False
        prior = self._last_fit
        if first_fit and prior is not None and (
            interrupted or (
                prior.evidence is not None and self._saved_summary == prior.summary
                and (prior.summary is not None or budget > START_PROMPT_TARGET)
            )
        ):
            restored = prior.extend(messages, scope=scope, source=self._history_source)
            if restored is not None:
                messages = restored
                self._compacted = prior.evidence is not None
                self._history_evidence = prior.evidence
                self._active_summary = prior.summary
                self._turn_goal_note = prior.goal
                self._pruned_tool_digest = prior.tool_digest
                self._history_sources.update(prior.sources)
                preserved = True
                if prior.summary is not None and self._saved_summary == prior.summary:
                    self._saved_summary = None
                    reused_summary = True
                    if not interrupted:
                        notices.append("context: reused the saved summary of older messages.")

        starting = first_fit and not preserved
        continuing = not first_fit and self._full_fit_history is not None and not recovering
        tool_tokens = other_tokens = 0
        schema_raw, _ = self.token_budget.estimate_raw_parts(tools=tool_schemas)
        schema_tokens = self.token_budget.calibrated(model_name, schema_raw)
        latest = self._latest_instruction
        if latest is None:
            latest = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        required = [m for m in messages if m is latest or (
            m.get("role") in {"system", "developer"} and not is_summary_block(m)
        )]
        required_tokens = self.token_budget.estimate(model=model_name, messages=required)
        hot_tail = active_tool_tail(messages, batches=ACTIVE_TOOL_BATCHES)
        hot_raw, _ = self.token_budget.estimate_raw_parts(messages=hot_tail)
        policy = ContextFitPolicy.for_request(
            budget, preserved=preserved, continuing=continuing, recovering=recovering,
            has_hot_tail=bool(hot_tail),
            active_tool_tokens=schema_tokens + self.token_budget.calibrated(model_name, hot_raw),
            required_tokens=required_tokens, last_estimate=self._last_estimate,
        )
        rolling, target, warm_limit = policy.rolling, policy.target, policy.warm_limit
        working_tail = active_tool_tail(messages, batches=ROLLING_TOOL_BATCHES) if rolling else hot_tail
        keep_tool_results = max(ELIDE_KEEP_LAST_TOOL_RESULTS, sum(m.get("role") == "tool" for m in working_tail))

        def prompt_size(request: list[dict[str, Any]]) -> tuple[int, int]:
            nonlocal tool_tokens, other_tokens
            thinking = ""
            if replay_thinking or self._ollama_previous_reasoning is not None:
                thinking = "\n".join(reason for m in request if m.get("role") == "assistant"
                                     and (reason := pop_reasoning(m)[1]))
            tool_raw, other_raw = self.token_budget.estimate_raw_parts(
                messages=request, tools=tool_schemas, extra_text=thinking,
            )
            tool_tokens = self.token_budget.calibrated(model_name, tool_raw)
            other_tokens = self.token_budget.calibrated(model_name, other_raw)
            raw = tool_raw + other_raw
            return self.token_budget.calibrated(model_name, raw), raw

        def over_share() -> bool:
            return policy.over_share(tool_tokens, other_tokens)

        def measure(candidate: list[dict[str, Any]]) -> tuple[int, int, bool]:
            request = self._request_messages(candidate)
            predicted, raw = prompt_size(request)
            exact = self.runtime.count_prompt_tokens(model, messages=request, tool_schemas=tool_schemas)
            return (exact if exact is not None else predicted), raw, exact is not None

        estimate, raw_estimate = prompt_size(self._request_messages(messages))
        exact = False
        if policy.needs_exact_count(estimate, first_fit=first_fit, recovering=recovering):
            estimate, raw_estimate, exact = measure(messages)
        original = messages
        original_size = (estimate, raw_estimate, exact)
        over_elide = policy.exceeds_initial_target(estimate, over_share=over_share())
        if (starting or over_elide) and self._saved_summary is not None:
            reference = self._saved_summary.get("evidence")
            evidence = Path(reference) if isinstance(reference, str) else None
            directory = spill_dir(self.workspace.root, self.workspace.chat_id)
            reused = None
            if evidence is not None and evidence.parent == directory and evidence.is_file():
                reused = apply_saved_summary(
                    messages, self._saved_summary, pinned_user=latest, source=self._history_source,
                )
            if reused is not None:
                reused_summary = True
                messages = reused
                self._history_evidence = evidence
                self._active_summary = self._saved_summary
                self._compacted = True
                notices.append("context: reused the saved summary of older messages.")
                estimate, raw_estimate = prompt_size(self._request_messages(messages))
            self._saved_summary = None
        tool_room = max(512, TOOL_PROMPT_TARGET - schema_tokens)
        protected_prefix = 0
        if rolling or (warm_limit and estimate <= warm_limit):
            protected_prefix = len(prior.retained) if preserved and prior is not None else self._fit_retained_count
        if provider.kind != "anthropic":
            messages = self._compact_call_arguments(
                messages, model_name=model_name, limit=tool_room, stale_limit=tool_room,
                start=protected_prefix,
            )
        if replay_thinking:
            live_tool_step = rolling and continuing and bool(hot_tail)
            if live_tool_step and messages is not original:
                estimate, raw_estimate = prompt_size(self._request_messages(messages))
            # The full rendered prompt already includes the latest tool
            # reasoning. Let it use the rolling window's reserved input budget.
            if not live_tool_step or estimate > warm_limit:
                messages = self._compact_latest_reasoning(
                    messages, model_name=model_name, room=max(240, OTHER_PROMPT_TARGET - required_tokens),
                    start=protected_prefix,
                )
        if messages is not original:
            estimate, raw_estimate, exact = measure(messages)
        keep_warm_prefix = policy.keeps_warm_prefix(estimate)
        elided = messages
        saved = 0
        if policy.should_elide(estimate, over_share=over_share()):
            savings = 0

            def enough(before: str, after: str) -> bool:
                nonlocal savings
                savings += (self.token_budget.estimate(model=model_name, extra_text=before)
                            - self.token_budget.estimate(model=model_name, extra_text=after))
                return savings >= estimate - target

            elided = messages.copy()
            saved = _elide_old_context(
                elided, keep_last=keep_tool_results, spill=self._spill_tool_message, keep_arguments=True,
                enough=enough if rolling else None,
            )
            if provider.kind != "anthropic" and not rolling:
                elided = self._compact_call_arguments(elided, model_name=model_name, limit=tool_room, stale_limit=160)
        if elided is not messages and self._archive_replacements(messages, elided):
            messages = elided
            if saved > 0:
                notices.append(
                    f"context {estimate}/{ctx_window} tokens — elided ~{saved} chars of "
                    "stale tool output (full text saved to files)."
                )
            else:
                notices.append(
                    f"context {estimate}/{ctx_window} tokens — compacted tool results "
                    "(full evidence saved to files)."
                )
            estimate, raw_estimate = prompt_size(self._request_messages(messages))
        if policy.should_collapse(
            estimate, over_share=over_share(), keep_warm_prefix=keep_warm_prefix, reused_summary=reused_summary,
        ):
            kind = summary_kind(self._turn_mode, messages)

            def summarise(corpus: str) -> str:
                self._summary_attempted = True
                return self._summarise_corpus(
                    corpus, model=model, kind=kind, target=min(600, summary_target_tokens(ctx_window))
                )

            result = collapse_messages(
                messages,
                summarise=summarise if policy.needs_aux_summary(
                    original_size[0], starting=starting, recovering=recovering,
                    cancelled_run=self._steering_cancelled_run, already_attempted=self._summary_attempted,
                ) else None,
                keep_tail=max(KEEP_TAIL, len(working_tail), len(messages) // 2)
                if rolling else max(KEEP_TAIL, len(hot_tail)),
                pinned_user=latest, source=self._history_source, archive=self._archive_history,
                observation_history=self._full_fit_history,
            )
            if not rolling and not result.applied and (estimate > target or over_share()):
                result = collapse_messages(
                    messages, summarise=None, keep_tail=max(2, len(hot_tail)), pinned_user=latest,
                    source=self._history_source, archive=self._archive_history, observation_history=self._full_fit_history,
                )
            if result.applied:
                record = checkpoint_record(
                    self._full_fit_history or messages, result.new_messages,
                    head=result.head_idx, tail_size=len(messages) - result.tail_start,
                    source=self._history_source, kind=kind, evidence=self._history_evidence,
                )
                if record is not None:
                    self._active_summary = self.context_summary_meta = record
                messages = result.new_messages
                self._compacted = True
                notices.append(
                    f"context: created a {kind} summary of {result.dropped} older messages. "
                    f"Estimated input before summary: {estimate} tokens. Model window: {ctx_window} tokens."
                )
                estimate, raw_estimate = prompt_size(self._request_messages(messages))
        plan_digest: str | None = None
        file_changes: str | None = None

        def pin_goal() -> None:
            nonlocal plan_digest, file_changes
            if plan_digest is None:
                plan_digest = self._active_plan_digest()
            if file_changes is None:
                file_changes = recent_file_changes(self._full_fit_history or messages)
            goal = goal_note(self._original_request, messages, plan_digest)
            self._turn_goal_note = "\n\n".join(filter(None, (file_changes, goal)))

        if self._compacted and not keep_warm_prefix and (messages is not original or starting):
            pin_goal()

        if target > 0 and not keep_warm_prefix and (over_elide or self._compacted or recovering):
            if self._compacted or not (starting or recovering):
                estimate, raw_estimate, exact = measure(messages)
            if estimate > target or over_share():
                before = messages
                batches = ACTIVE_TOOL_BATCHES if not recovering and (not budget or estimate <= budget) else 1
                keep_partial = False
                if self._steering_cancelled_run and not recovering:
                    for i, message in enumerate(messages[1:], 1):
                        if message is latest and messages[i - 1].get("role") == "assistant":
                            tokens = self.token_budget.estimate(model=model_name, messages=[messages[i - 1]])
                            keep_partial = tokens <= min(OTHER_PROMPT_TARGET, budget // 4)
                            break
                batch_limits = (ROLLING_TOOL_BATCHES, ACTIVE_TOOL_BATCHES) if rolling else (batches,)
                for batches in batch_limits:
                    for smaller in smaller_prompts(
                        messages, pinned_user=latest, tool_batches=batches,
                        keep_interrupted_reply=keep_partial,
                    ):
                        keep_summary = not recovering and (
                            batches == ROLLING_TOOL_BATCHES or not budget or estimate <= budget
                        )
                        if (keep_summary and any(is_summary_block(m) for m in messages)
                                and not any(is_summary_block(m) for m in smaller)):
                            break
                        kept = {id(m) for m in smaller}
                        removed = [m for m in messages if id(m) not in kept]
                        if not self._archive_history(removed):
                            continue
                        self._pruned_tool_digest = tool_result_digest(
                            [self._history_source(m) for m in removed], previous=self._pruned_tool_digest,
                        )
                        messages = smaller
                        pin_goal()
                        self._compacted = True
                        estimate, raw_estimate, exact = measure(messages)
                        if estimate <= target and not over_share():
                            break
                    # Give up more of the live tail only when the reserved window still needs it.
                    if not rolling or estimate <= budget:
                        break
                if messages is not before or (budget and estimate > budget):
                    notices.append(f"context: fitted input to {estimate}/{ctx_window} tokens.")
        if starting and messages is not original and estimate >= original_size[0]:
            # The evidence pointer and reminder also cost tokens. If the
            # required prompt dominates, keep any history that would buy no room.
            messages = original
            estimate, raw_estimate, exact = original_size
            self._active_summary = self.context_summary_meta = None
            self._history_evidence = None
            self._pruned_tool_digest = ""
            self._compacted = False
            self._turn_goal_note = ""
            notices.clear()
        # The clean-start target and normal output reserve are soft. The
        # actual context window still needs room for at least one reply token.
        ceiling = ctx_window - 1 if exact else int(ctx_window * 0.95)
        if budget and estimate > ceiling and (fresh := active_tool_tail(messages, batches=1)):
            results_raw, _ = self.token_budget.estimate_raw_parts(
                messages=[m for m in fresh if m.get("role") == "tool"],
            )
            room = ceiling - estimate + self.token_budget.calibrated(model_name, results_raw)
            reduced = self._compact_fresh_results(messages, model_name=model_name, room=room)
            if self._archive_replacements(messages, reduced):
                pin_goal()
                messages = reduced
                estimate, raw_estimate, exact = measure(messages)
                notices.append("context: shortened the latest tool results to fit the runtime window.")
        if budget and estimate > budget and estimate > ceiling:
            self._last_model = model_name
            raise PromptTooLarge(
                f"Input still needs {estimate} tokens after compaction; {model_name} has a "
                f"{ctx_window}-token context window. Shorten the request or attachments, "
                "or choose a model with a larger context."
            )
        if first_fit and replay.qwen_variant is not None:
            # Capture only after the final fit, so the next request reuses
            # exactly the reasoning excerpt that the first request sends.
            form = "thinking" if replay.qwen_variant == "8" else "partial"
            self._request_messages(messages, remember_previous_reasoning=form)
        self._last_estimate = estimate
        self._last_raw_estimate = raw_estimate
        self._last_context_window = ctx_window
        self._last_model = model_name
        if ctx_window and output_cap > 0:
            available = ctx_window - estimate - (0 if exact else ctx_window // 20)
            room = min(output_room(ctx_window, estimate, output_cap), max(1, available))
            # Only override the adapters' default cap when the window, not
            # the per-turn cap, is what limits this reply.
            if room < output_cap:
                self._turn_max_tokens = room
        elif budget and estimate > budget:
            self._turn_max_tokens = max(1, ceiling - estimate + int(exact))
        if self.context_summary_meta is not None and self._history_evidence is not None:
            self.context_summary_meta["evidence"] = str(self._history_evidence)
        self._fit_retained_count = len(messages)
        if self._full_fit_history is not None:
            self._last_fit = FittedHistory(
                scope=scope, source=self._full_fit_history, retained=messages.copy(),
                evidence=self._history_evidence, summary=self._active_summary, goal=self._turn_goal_note,
                sources=self._history_sources.copy(), end=len(self._full_fit_history),
                tool_digest=self._pruned_tool_digest,
            )
        else:
            self._last_fit = None
        return messages, notices

    def _cap_result(self, result_text: str, call_id: str, model_name: str, *, tool_name: str = "") -> str:
        """Cap a tool result to the model's share; the full text is spilled
        to a file the model can page through with read_file."""
        limit = tool_result_max_chars(self.token_budget.context_window(model_name))
        directory = spill_dir(self.workspace.root, self.workspace.chat_id)
        if tool_name == "bash" and (preview := shell_prompt_result(directory, result_text, limit)) is not None:
            return preview
        if len(result_text) <= limit:
            return result_text
        exact = spill_exact(directory, f"{call_id}-result", result_text)
        if exact is None:
            return result_text
        path = spill(directory, call_id, result_text)
        note = spill_pointer(path or exact) + f" Exact output: {exact}."
        return _cap_tool_text(result_text, limit, spill_note=note)

    def _compact_call_arguments(
        self, messages: list[dict[str, Any]], *, model_name: str, limit: int, stale_limit: int,
        start: int = 0,
    ) -> list[dict[str, Any]]:
        """Shorten replay arguments after execution, keeping their evidence inline."""
        last_assistant = next((m for m in reversed(messages) if m.get("role") == "assistant"), None)
        answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
        directory = spill_dir(self.workspace.root, self.workspace.chat_id)
        compacted = messages
        for i in range(start, len(messages)):
            message = messages[i]
            calls = message.get("tool_calls")
            if not calls:
                continue
            new_calls = None
            cap = limit if message is last_assistant else stale_limit
            for pos, call in enumerate(calls):
                fn = call.get("function", {})
                args = fn.get("arguments")
                if (call.get("id") not in answered or not isinstance(args, str) or len(args) <= cap
                        or self.token_budget.estimate(model=model_name, extra_text=args) <= cap):
                    continue
                original = self._history_source(message)
                if original is not message:
                    original_args = original["tool_calls"][pos]["function"]["arguments"]
                    if original_args != args:
                        continue
                evidence = archive_history(directory, [{"role": "assistant", "tool_calls": [call]}], previous=None)
                if evidence is None:
                    continue
                try:
                    fields = json.loads(args)
                except (ValueError, RecursionError):
                    fields = None
                preview: dict[str, Any] = {}
                if isinstance(fields, dict):
                    preview = {key: value for key, value in list(fields.items())[:8]
                               if len(key) <= 40 and (value is None or isinstance(value, (bool, int, float))
                                                     or isinstance(value, str) and len(value) <= 120)}
                preview["_codeagents_evidence"] = (
                    f"Original arguments saved: read_file {json.dumps({'path': str(evidence), 'limit': 8})}."
                )
                short = json.dumps(preview, ensure_ascii=False)
                if len(short) >= len(args):
                    continue
                if new_calls is None:
                    new_calls = calls.copy()
                new_calls[pos] = {**call, "function": {**fn, "arguments": short}}
            if new_calls is not None:
                new = {**message, "tool_calls": new_calls}
                self._history_sources[id(new)] = (new, self._history_source(message))
                if compacted is messages:
                    compacted = messages.copy()
                compacted[i] = new
        return compacted

    def _compact_fresh_results(
        self, messages: list[dict[str, Any]], *, model_name: str, room: int,
    ) -> list[dict[str, Any]]:
        tail_start = len(messages) - len(active_tool_tail(messages, batches=1))
        recent = [i for i in range(tail_start, len(messages)) if messages[i].get("role") == "tool"]
        cap = max(100, room // max(1, len(recent)))
        compacted = messages.copy()
        for i in recent:
            message = messages[i]
            content = message.get("content")
            if (isinstance(content, str) and _ELIDED_MARK not in content
                    and self.token_budget.estimate(model=model_name, extra_text=content) > cap):
                preview = tool_preview(content)[: min(600, cap * 2)]
                compacted[i] = {**message, "content": (
                    f"{preview}\n[Partial result. Full result in the compacted history archive.]"
                )}
        return compacted

    def _compact_latest_reasoning(
        self, messages: list[dict[str, Any]], *, model_name: str, room: int, start: int = 0,
    ) -> list[dict[str, Any]]:
        for i in range(len(messages) - 1, start - 1, -1):
            message = messages[i]
            if message.get("role") != "assistant":
                continue
            original = self._history_source(message)
            clean_message, reasoning = pop_reasoning(message)
            if not reasoning and self._restore_latest_reasoning:
                _, reasoning = pop_reasoning(original)
            if not reasoning or self.token_budget.estimate(model=model_name, extra_text=reasoning) <= room:
                break
            evidence = archive_history(
                spill_dir(self.workspace.root, self.workspace.chat_id), [original], previous=None,
            )
            if evidence is None:
                break
            preview = _cap_tool_text(
                reasoning, min(900, room // 2, len(reasoning) // 2), kind="reasoning", spill_note=(
                    f"Original reasoning saved: read_file {json.dumps({'path': str(evidence), 'limit': 8})}."
                ),
            )
            shortened = {**clean_message, "reasoning_content": preview}
            self._history_sources[id(shortened)] = (shortened, original)
            return [*messages[:i], shortened, *messages[i + 1:]]
        return messages

    def _spill_tool_message(self, message: dict[str, Any]) -> str:
        """Save an old tool result before it is stubbed; returns the pointer."""
        content = message.get("content")
        if not isinstance(content, str):
            return ""
        key = str(message.get("tool_call_id") or "")
        path = spill(spill_dir(self.workspace.root, self.workspace.chat_id), key, content)
        return spill_pointer(path) if path else ""

    def _start_compaction_state(
        self, chat: Chat, messages: list[dict[str, Any]], mode: str, *, raw: list[dict[str, Any]] | None = None,
    ) -> None:
        """Per-request state of _fit_context (saved summary, pinned goal)."""
        saved = (chat.meta or {}).get("context_summary")
        previous = chat.meta.get("last_run")
        self._steering_cancelled_run = isinstance(previous, dict) and previous.get("status") == "cancelled"
        # A cancelled entry survives an app restart. Only an existing agent
        # has a prefix worth preserving outside the normal startup budget.
        previous_model = previous.get("model") if self._steering_cancelled_run else None
        selected = self.workspace.chat_model
        self._resuming_interruption = bool(
            self._last_model and self._steering_cancelled_run
            and previous_model in (None, self._last_model)
            and (selected is None or selected.name == self._last_model)
        )
        self._start_fit_pending = True
        self._cached_prompt_tokens = 0
        self._saved_summary = saved if isinstance(saved, dict) else None
        self._active_summary = None
        self._history_evidence = None
        self._history_sources.clear()
        self._restore_latest_reasoning = False
        self._keep_tool_reasoning = False
        self._pruned_tool_digest = ""
        self._summary_attempted = False
        self._turn_goal_note = ""
        self._ollama_previous_reasoning = None
        self._latest_instruction = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        if raw is not None:
            for prepared, original in zip(messages, raw):
                if prepared.get("role") == "user" and prepared is not original:
                    self._history_sources[id(prepared)] = (prepared, original)
        # Some providers intentionally omit historical thinking on replay.
        stored = (m for m in chat.messages if isinstance(m, AssistantMessage))
        replayed = (m for m in messages if m.get("role") == "assistant")
        for original, payload in zip(stored, replayed):
            reasoning = "".join(block.thinking for block in original.content
                                if isinstance(block, ThinkingContent))
            if reasoning and not payload.get("reasoning_content"):
                self._history_sources[id(payload)] = (payload, {**payload, "reasoning_content": reasoning})
        # Persisted into chat meta by the run (surfaces/http/persistence.run_meta).
        self.context_summary_meta = None
        self._compacted = False
        self._turn_mode = mode
        self._original_request = first_user_request(messages)

    def _history_source(self, message: dict[str, Any]) -> dict[str, Any]:
        return self._history_sources.get(id(message), (message, message))[1]

    def _archive_history(self, messages: list[dict[str, Any]]) -> str:
        evidence = archive_history(
            spill_dir(self.workspace.root, self.workspace.chat_id),
            [self._history_source(message) for message in messages],
            previous=self._history_evidence,
        )
        if evidence is None:
            return ""
        self._history_evidence = evidence
        return history_pointer(evidence)

    def _archive_replacements(self, messages: list[dict[str, Any]], fitted: list[dict[str, Any]]) -> bool:
        """Archive originals and record their mapping before applying prompt substitutions."""
        changed = [(old, new) for old, new in zip(messages, fitted, strict=True) if old is not new]
        if not changed or not self._archive_history([old for old, _ in changed]):
            return False
        for old, new in changed:
            self._history_sources[id(new)] = (new, self._history_source(old))
        self._compacted = True
        return True

    def _request_messages(
        self, messages: list[dict[str, Any]], *, remember_previous_reasoning: str | None = None,
    ) -> list[dict[str, Any]]:
        """Render evidence and the pinned task without modifying retained messages."""
        evidence = history_pointer(self._history_evidence) if self._history_evidence else ""
        more_evidence = ""
        summary_evidence = (self._active_summary or {}).get("evidence")
        if (evidence and self.context_summary_meta is None and isinstance(summary_evidence, str)
                and summary_evidence != str(self._history_evidence)
                and any(is_summary_block(message) for message in messages)):
            # Keep the saved synopsis and its original evidence as one stable
            # prefix. Later pruning has its own archive head after the reminder.
            more_evidence = evidence
            evidence = history_pointer(Path(summary_evidence))
        note = "\n\n".join(filter(None, (evidence, self._pruned_tool_digest, self._turn_goal_note, more_evidence)))
        rendered = render_compacted_prompt(messages, note)
        request = latest_assistant_reasoning(rendered)
        previous = self._ollama_previous_reasoning
        if not self._restore_latest_reasoning and previous is None:
            return request
        # Native Qwen templates render each assistant's reasoning during the
        # current tool chain. Keep its previously sent prefix until compaction.
        last_user = next((i for i in range(len(rendered) - 1, -1, -1)
                          if rendered[i].get("role") == "user"), -1)
        if previous is not None:
            archive, user, assistant, snapshot = previous
            if archive == self._history_evidence and last_user >= 0 and rendered[last_user] is user:
                for i in range(last_user - 1, -1, -1):
                    if rendered[i] is assistant:
                        request[i] = snapshot.copy()
                        break
            else:
                self._ollama_previous_reasoning = None
        if not self._restore_latest_reasoning:
            return request
        latest = True
        for i in range(len(rendered) - 1, -1, -1):
            message = rendered[i]
            if message.get("role") != "assistant":
                continue
            if not latest and (not self._keep_tool_reasoning or i <= last_user):
                break
            if latest or message.get("tool_calls"):
                _, reasoning = pop_reasoning(message)
                if not reasoning:
                    _, reasoning = pop_reasoning(self._history_source(message))
                if reasoning and not pop_reasoning(request[i])[1]:
                    request[i] = {**request[i], "reasoning_content": reasoning}
            if remember_previous_reasoning and latest and i < last_user and pop_reasoning(request[i])[1]:
                snapshot = {**request[i], OLLAMA_PREVIOUS_REASONING: remember_previous_reasoning}
                self._ollama_previous_reasoning = (self._history_evidence, rendered[last_user], message, snapshot)
            latest = False
        return request

    def _active_plan_digest(self) -> str:
        """Return this chat's active Agent checklist, if any."""
        chat_id = self.workspace.chat_id
        if not chat_id:
            return ""
        try:
            from codeagents.tools.plans import active_chat_plan

            plan = active_chat_plan(self.workspace, kind="checklist")
            return plan.checklist() if plan else ""
        except Exception:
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

    def _summarise_corpus(
        self, corpus: str, *, model: Any, kind: str = "code", target: int = 400
    ) -> str:
        """Summarise the full corpus, or return "" for the local fallback."""
        msgs = [
            {"role": "system", "content": summary_prompt(kind, target)},
            {"role": "user", "content": corpus},
        ]
        try:
            window = self.token_budget.context_window(model.name)
            prompt_tokens = self.token_budget.estimate(model=model.name, messages=msgs)
            # Allow the same 5% estimation margin as output_room, but its
            # minimum reply size could push this auxiliary request over budget.
            room = window - window // 20 - prompt_tokens
            if room < target:
                # A nonempty result is saved against the entire collapsed range.
                return ""
            # No thinking and a cap near the target: with the model's default
            # thinking and the 16k turn cap, qwen3.6 spent 15 and 14.5 min on
            # two summaries (nightly 2026-10-13, dexterous) and ran out of time.
            stream = self.runtime.chat_stream(
                model=model, messages=msgs, reasoning_effort="none",
                max_tokens=min(room, 2 * target + 512),
            )
            buf: list[str] = []
            for ev in stream:
                if ev.get("type") == "delta":
                    buf.append(str(ev.get("content", "")))
                elif ev.get("type") == "error":
                    return ""
                elif ev.get("type") == "done":
                    return "".join(buf).strip()
            return ""
        except CancelledError:
            raise
        except Exception:
            return ""

    def _inject_auto_recall(self, messages: list[dict[str, Any]]) -> None:
        inject_auto_recall(
            messages,
            chat_id=self.workspace.chat_id,
            config=self.config,
            providers=getattr(self.runtime, "providers", None),
            audit=self.audit,
        )

    def _agent_tools_as_specs(
        self,
        *,
        allowed_permissions: set[Permission] | None = None,
        mode: str | None = None,
        mcp_snapshot: Catalog | None = None,
    ) -> list[FunctionSpec]:
        """Convert registered tools into FunctionSpec with proper JSON Schema parameters.

        ``mode`` (Phase 2.A.2) further trims the visible toolbox via
        ``mode_tools.filter_for_mode``. ``allowed_permissions`` is the
        permission-level filter that already existed.
        """
        if mode is not None:
            mode = normalize_mode(mode)
        cache_key = (
            "__all__"
            if allowed_permissions is None
            else ",".join(sorted(p.value for p in allowed_permissions))
        )
        if mode:
            cache_key = f"{cache_key}|mode={mode}"
        include_reason = mode in {"agent", "plan"} and not self.workspace.full_access
        if include_reason:
            cache_key += "|ask_user_reason"
        remote = (
            self.tools.remote_tools(mode=mode, permissions=allowed_permissions)
            if mcp_snapshot is None else mcp_snapshot
        )
        # Only native-only views are cached. A refresh or a recovered MCP
        # server can change remote schemas between any two requests.
        cached = None if remote else self._tool_specs_cache.get(cache_key)
        if cached is not None:
            return cached

        specs: list[FunctionSpec] = []
        inventory = self.tools.native_tools()
        if mode:
            inventory = filter_for_mode(mode, inventory)
        if remote:
            inventory.extend(
                tool.spec for tool in remote.values()
                if not mode or mcp_visible(mode, tool.modes, tool.spec.permission)
            )
            inventory.sort(key=lambda ts: ts.name)
        for ts in inventory:
            # Older SDK clients can still request durable image attachments directly.
            # Models display workspace images through Markdown in their replies.
            if ts.name == "show_image":
                continue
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
                    params.append(
                        FunctionParameter(
                            name=p.name,
                            schema=p.json_schema(),
                            description=p.description,
                            required=p.required,
                        )
                    )
            if include_reason and ts.kind == "native":
                params.append(reason_parameter())
            specs.append(
                FunctionSpec(
                    name=ts.name,
                    description=ts.description or "",
                    parameters=params,
                )
            )
        if not remote:
            self._tool_specs_cache[cache_key] = specs
        return specs

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> ToolCallResult:
        started = time.monotonic()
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
            if isinstance(handler, FileTool):
                result = handler.run(arguments, "approved" if self.workspace.full_access else "routine")
                confirmation_required = result.get("status") == "confirmation_required"
            else:
                result = handler(arguments)

        self.audit.record(
            tool_name=tool_name,
            permission=spec.permission.value,
            arguments=arguments,
            result_summary=_summarize_result(result),
            confirmation_required=confirmation_required,
            elapsed_seconds=round(time.monotonic() - started, 4),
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
        self, call: dict[str, Any], *, model: Any, mode: str
    ) -> Generator[AgentStreamEvent, None, None]:
        """One schema-constrained request for just this call's arguments."""
        raw = call.get("arguments")
        complete = getattr(self.runtime, "complete_json", None)
        if complete is None or not isinstance(raw, str) or len(raw) > REASK_MAX_CHARS:
            return
        try:
            spec = self.tools.get(str(call.get("name", "")))
            schema = tool_json_schema(spec)
            supports_reason = mode in {"agent", "plan"} and spec.kind == "native" and not self.workspace.full_access
            if supports_reason:
                schema["properties"][ASK_USER_REASON] = reason_parameter().schema_
            text = complete(model=model, messages=reask_messages(spec, raw), schema=schema)
        except Exception:
            return
        args, _ = parse_arguments(text) if text else (None, False)
        if not isinstance(args, dict):
            return
        # A constrained rewrite must not silently remove a request for consent.
        if supports_reason and ASK_USER_REASON in raw and ASK_USER_REASON not in args:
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
        if self.workspace.full_access:
            if tool_name == "rm":
                return True, self._confirmation_warning(tool_name, arguments)
            if tool_name in _SHELL_TOOL_NAMES:
                return self._shell_forced_confirmation(arguments) or (False, "")
            return False, ""
        if self.workspace.permission_level == "minimal":
            if tool_name in _SHELL_TOOL_NAMES and (forced := self._shell_forced_confirmation(arguments)):
                return True, forced[1]
            return True, self._confirmation_warning(tool_name, arguments)
        if tool_name == "screenshot":
            from codeagents.tools.vision import screenshot_available

            if screenshot_available():
                area = "the requested region" if arguments.get("region") is not None else "the entire main display"
                if arguments.get("process_id") is not None:
                    area = f"the window of chat process {arguments['process_id']}"
                return True, f"Allow a one-time macOS screenshot of {area}?"
            return False, ""
        if tool_name in {"write_file", "edit_file", "rm"}:
            warning = self._confirmation_warning(tool_name, arguments)
            if warning:
                return True, warning
            ask = self.policy.allow_workspace_write is False
            return ask and not self.approvals.is_tool_approved(tool_name, spec.permission), ""
        if spec.permission == Permission.NETWORK:
            return self._network_confirmation(tool_name, arguments, spec)
        if tool_name in _SHELL_TOOL_NAMES:
            forced = self._shell_forced_confirmation(arguments)
            if forced is not None:
                return forced
            if (
                self.policy.allow_shell_inspection
                and not arguments.get("background")
                and inspection_script(arguments.get("command", "")) is not None
            ):
                return False, ""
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
        if wants_unsandboxed(arguments) and not self.workspace.full_access:
            return True, (
                "BIG WARNING: this command asks to run OUTSIDE the bash sandbox, with write "
                "access to everything your user can write. Approve once only if needed; it "
                "cannot be remembered."
            )
        return None

    def _network_confirmation(
        self, tool_name: str, arguments: dict[str, Any], spec: ToolSpec
    ) -> tuple[bool, str]:
        for host in network_targets(tool_name, arguments):
            if self.policy.network.decide(host) != "ask":
                continue
            approved = (
                self.approvals.is_network_host_approved(host) if host
                else self.approvals.is_tool_approved(tool_name, spec.permission)
            )
            if not approved:
                return True, ""
        return False, ""

    def _network_block(
        self, tool_name: str, arguments: dict[str, Any], spec: ToolSpec
    ) -> dict[str, Any] | None:
        if self.workspace.full_access or spec.permission != Permission.NETWORK:
            return None
        denied = [host for host in network_targets(tool_name, arguments) if self.policy.network.decide(host) == "deny"]
        if not denied:
            return None
        allowed = ", ".join(self.policy.network.allow_domains) or "none"
        return {
            "error": "network_disabled",
            "status": "blocked_by_policy",
            "tool": tool_name,
            "host": denied[0],
            "message_to_model": (
                "Network access is turned off by the user's policy ([network] policy = "
                f"\"never\" in registry/permissions.toml). Reachable hosts: {allowed}. Do not "
                "retry; answer from what you already know or tell the user what you need."
            ),
        }

    def _remember_supported(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        if self.workspace.permission_level != "default":
            return False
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

        if tool_name in {"write_file", "edit_file", "rm"} and not self._remember_supported(tool_name, arguments):
            raise ValueError(f"{tool_name} requires a one-time approval for this operation")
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
            hosts = [host for host in network_targets(tool_name, arguments) if host]
            if hosts:
                for host in hosts:
                    self.approvals.approve_network_host(host)
                return f"network access to {', '.join(hosts)}"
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
        if tool_name == "rm":
            return "Removing a file or directory requires a fresh approval."
        if tool_name in {"write_file", "edit_file"}:
            handler = self.tools.handler(tool_name)
            if isinstance(handler, FileTool):
                try:
                    return handler.run(arguments, "preview").get("warning", "")
                except (OSError, ValueError, RuntimeError) as exc:
                    return f"Could not verify a routine file change: {exc}"
            return "Unrecognized file handler requires a fresh approval."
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


