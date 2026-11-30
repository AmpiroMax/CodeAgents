"""Sub-agents: the ``task`` tool runs a nested agent loop in an isolated context.

Exploration is the noisiest part of agent work — a dozen greps, file reads
and web pages to answer one question. Done in the parent, all of that raw
output stays in a 32k window for the rest of the chat. A sub-agent starts
from a fresh message list (its own system prompt + the delegated prompt),
uses a read-only toolbox under a tool-call budget, and only its final answer
(a couple of thousand chars) is returned to the parent.

It runs synchronously inside the parent's tool call on the same model:
local models are served one at a time on this hardware anyway. The loop
itself (:func:`run_subagent`) is runtime-agnostic so it can be tested with a
scripted fake; :func:`run_task` binds it to an :class:`AgentCore`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any

from codeagents.core.conversation.tool_results import cap_tool_text, elide_old_context
from codeagents.core.stream_events import AgentStreamEvent, StreamNoticeEvent

MAX_ANSWER_CHARS = 2000
# A child result lives in a fresh, small context; keep single tool results
# well below the parent's 12k cap so ~10 of them still fit.
CHILD_TOOL_RESULT_MAX_CHARS = 6000
# Turns allowed after the tool budget is spent.
_GRACE_TURNS = 2

ChatStreamFn = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], Iterable[dict[str, Any]]]
ExecuteFn = Callable[[str, dict[str, Any]], str | Generator[AgentStreamEvent, None, str]]


@dataclass(frozen=True)
class SubagentMode:
    name: str
    tools: tuple[str, ...]
    max_tool_calls: int
    prompt: str


_EXPLORE_PROMPT = """\
You are an explorer sub-agent. Another agent delegated one question to you. \
Investigate it with your tools and answer it. You start with no other context: \
everything you know about the task is in the user message.

## Rules
- Read-only: you can read files, search the code and the web, and read papers. You cannot \
edit files or run commands.
- Budget: at most {max_tool_calls} tool calls. Search before reading (grep / glob_files, \
then read_file with offset/limit on the relevant part); don't read whole large files.
- Never guess. Every claim needs evidence: a file path with line numbers (path:line) or a URL.
- When you know the answer — or the budget is nearly spent — stop calling tools and reply \
with ONLY the final answer, at most ~300 words: the direct answer first, then the key \
evidence (paths:lines, URLs), then anything you could not find. No preamble."""

SUBAGENT_MODES: dict[str, SubagentMode] = {
    "explore": SubagentMode(
        name="explore",
        tools=(
            "read_file",
            "ls",
            "grep",
            "glob_files",
            "repo_map",
            "web_search",
            "web_fetch",
            "paper_search",
            "read_pdf",
            # Evidence ledger (internal state, not workspace files): a paper
            # read here keeps its quotes after the child's context is gone.
            "note",
        ),
        max_tool_calls=25,
        prompt=_EXPLORE_PROMPT,
    ),
    # "review" (read-only diff review) goes here next.
}

_BUDGET_SPENT_NUDGE = (
    "You have used your whole tool budget ({max_tool_calls} calls). Do not call any more "
    "tools. Answer now with what you found, and say what is still unknown."
)


def _notice(message: str, *, level: str = "info") -> StreamNoticeEvent:
    return StreamNoticeEvent(level=level, message=message)


def _cap_answer(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n…[sub-agent answer truncated]"


def _arg_summary(args: dict[str, Any]) -> str:
    """One short, human-readable hint of what a tool call targets."""
    parts: list[str] = []
    for key in ("path", "pattern", "query", "url", "find"):
        value = args.get(key)
        if isinstance(value, str) and value:
            parts.append(value if key in ("path", "pattern", "url") else repr(value))
    if isinstance(args.get("offset"), int):
        parts.append(f"@{args['offset']}")
    text = " ".join(parts)
    return text if len(text) <= 100 else text[:99] + "…"


def run_subagent(
    *,
    chat_stream: ChatStreamFn,
    system_prompt: str,
    prompt: str,
    tool_schemas: list[dict[str, Any]],
    execute_tool: ExecuteFn,
    max_tool_calls: int,
    max_answer_chars: int = MAX_ANSWER_CHARS,
    fit_messages: Callable[[list[dict[str, Any]]], None] | None = None,
    recover_text_calls: Callable[[str, set[str]], list[dict[str, str]]] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Generator[AgentStreamEvent, None, dict[str, Any]]:
    """Drive one isolated agent loop; yield progress notices, return the result.

    ``chat_stream(messages, tool_schemas)`` yields runtime events (``delta``,
    ``tool_call``, ``error``, ...). ``execute_tool(name, args)`` returns the
    tool result as text. Calls to tools outside ``tool_schemas`` — including
    ``task`` itself — are answered with an error and never executed.

    ``should_stop()`` (the parent run's Stop button) is polled between the
    child's stream events and tool calls: the parent only notices a cancel
    when this generator yields, which a long child generation never does.
    """

    def stopped() -> bool:
        return should_stop is not None and bool(should_stop())

    def cancelled_result(used: int) -> dict[str, Any]:
        return {
            "status": "cancelled",
            "answer": "(The sub-agent was stopped by the user before it finished.)",
            "tool_calls": used,
        }

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    allowed = {
        str(s.get("function", {}).get("name", "")) for s in tool_schemas if isinstance(s, dict)
    }
    used = 0
    grace_turns = 0
    budget_spent = False
    last_error = ""
    max_turns = max_tool_calls + _GRACE_TURNS + 2

    for turn in range(max_turns):
        if stopped():
            return cancelled_result(used)
        if fit_messages is not None:
            try:
                fit_messages(messages)
            except Exception:
                pass
        content = ""
        calls: list[dict[str, Any]] = []
        error = ""
        # Tools stay declared even after the budget is spent: some providers
        # (Anthropic) reject a history with tool calls but no tool list.
        stream = chat_stream(messages, tool_schemas or None)
        try:
            for event in stream:
                if stopped():
                    return cancelled_result(used)
                etype = event.get("type")
                if etype == "delta":
                    content += str(event.get("content", ""))
                elif etype == "tool_call":
                    calls.append(
                        {"name": str(event.get("name", "")), "arguments": event.get("arguments", "")}
                    )
                elif etype == "error":
                    error = str(event.get("message") or "Model runtime error.")
        finally:
            # Stopping mid-generation must also end the runtime request.
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        if error:
            last_error = error
            yield _notice(f"[task] model error: {error[:200]}", level="warn")
        if not calls and content and '"name"' in content and recover_text_calls is not None:
            recovered = recover_text_calls(content, allowed)
            if recovered:
                calls = list(recovered)
                content = ""

        if not calls:
            if content.strip():
                return {
                    "status": "budget_exhausted" if budget_spent else "completed",
                    "answer": _cap_answer(content, max_answer_chars),
                    "tool_calls": used,
                }
            return {
                "status": "error" if error else "empty_response",
                "answer": _cap_answer(
                    error or "The sub-agent finished without an answer or a tool call.",
                    max_answer_chars,
                ),
                "tool_calls": used,
            }

        tool_calls = []
        for i, call in enumerate(calls):
            raw_args = call.get("arguments", "")
            if not isinstance(raw_args, str):
                raw_args = json.dumps(raw_args, ensure_ascii=False)
            tool_calls.append(
                {
                    "id": f"sub_{turn}_{i}",
                    "type": "function",
                    "function": {"name": call["name"], "arguments": raw_args},
                }
            )
        assistant: dict[str, Any] = {"role": "assistant", "tool_calls": tool_calls}
        if content:
            assistant["content"] = content
        messages.append(assistant)

        for tc in tool_calls:
            if stopped():
                return cancelled_result(used)
            name = tc["function"]["name"]
            result = _refusal(
                name,
                tc["function"]["arguments"],
                allowed=allowed,
                budget_left=max_tool_calls - used,
            )
            if result is None:
                used += 1
                args = json.loads(tc["function"]["arguments"] or "{}")
                yield _notice(f"[task] {name} {_arg_summary(args)}".rstrip())
                try:
                    output = execute_tool(name, args)
                    result = output if isinstance(output, str) else (yield from output)
                except Exception as exc:  # a tool bug must not kill the parent turn
                    result = json.dumps({"error": str(exc)}, ensure_ascii=False)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

        if used >= max_tool_calls:
            if budget_spent:
                grace_turns += 1
                if grace_turns > _GRACE_TURNS:
                    break
            else:
                budget_spent = True
                yield _notice(f"[task] tool budget ({max_tool_calls}) spent — asking for the answer")
            messages.append(
                {
                    "role": "user",
                    "content": _BUDGET_SPENT_NUDGE.format(max_tool_calls=max_tool_calls),
                }
            )

    answer = (
        "(The sub-agent stopped without a final answer"
        + (f"; last model error: {last_error[:300]}" if last_error else "")
        + ". Try a narrower prompt or do the step yourself.)"
    )
    return {
        "status": "budget_exhausted" if budget_spent else "no_answer",
        "answer": answer,
        "tool_calls": used,
    }


def _refusal(name: str, raw_args: str, *, allowed: set[str], budget_left: int) -> str | None:
    """Error text for a call that must not run, or ``None`` to execute it."""
    if name == "task":
        return json.dumps(
            {"error": "Sub-agents cannot start sub-agents. Do the work with your own tools."}
        )
    if name not in allowed:
        return json.dumps(
            {
                "error": "unknown_tool",
                "message_to_model": (
                    f"Tool '{name}' is not available to you. Use only: "
                    f"{', '.join(sorted(allowed))}."
                ),
            }
        )
    if budget_left <= 0:
        return json.dumps(
            {"error": "Tool budget exhausted. Do not call tools; answer with what you have."}
        )
    try:
        args = json.loads(raw_args or "{}")
    except (ValueError, TypeError):
        args = None
    if not isinstance(args, dict):
        return json.dumps(
            {"error": "Tool arguments must be a JSON object. Fix the JSON and call again."}
        )
    return None


# ── Binding to AgentCore ────────────────────────────────────────────────


def _environment(agent: Any) -> str:
    from codeagents.core.orchestrator import _directory_listing

    ws = agent.workspace
    return "\n".join(
        [
            "## Environment",
            f"- Workspace root: {ws.root}",
            f"- Current directory: {ws.cwd} (relative paths resolve against it)",
            f"- Contents of the current directory: {_directory_listing(ws.cwd)}",
            f"- Date: {date.today().isoformat()}",
        ]
    )


def build_system_prompt(agent: Any, mode: SubagentMode) -> str:
    from codeagents.capabilities.project_instructions import project_instructions_section

    parts = [mode.prompt.format(max_tool_calls=mode.max_tool_calls)]
    # Project conventions (layout, where things live) help orientation.
    project = project_instructions_section(agent.workspace.root, agent.workspace.cwd)
    if project:
        parts.append(project)
    parts.append(_environment(agent))
    return "\n\n".join(parts)


def run_task(
    agent: Any, args: dict[str, Any], *, model: Any, execute_with_approval: ExecuteFn | None = None
) -> Generator[AgentStreamEvent, None, dict[str, Any]]:
    """Run the ``task`` tool for ``agent``; stream progress as notice events.

    Returns the dict the parent model sees as the tool result.
    """
    from codeagents.core.orchestrator import (
        ELIDE_FRACTION,
        _parse_text_tool_calls,
    )

    mode_name = str(args.get("mode") or "explore").strip().lower()
    started = time.monotonic()
    mode = SUBAGENT_MODES.get(mode_name)
    if mode is None:
        return {
            "error": f"Unknown sub-agent mode {mode_name!r}.",
            "modes": sorted(SUBAGENT_MODES),
        }
    prompt = args.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return {"error": "task needs a non-empty prompt with everything the sub-agent must know."}
    description = str(args.get("description") or "").strip() or prompt.strip()[:60]

    # The child sees only its own read-only tools, never ``task``.
    specs = [
        s
        for s in agent._agent_tools_as_specs()
        if s.name in mode.tools and s.name != "task"
    ]
    schemas = [s.to_json_schema() for s in specs]
    allowed = {s.name for s in specs}
    model_name = getattr(model, "name", str(model))
    ctx_window = agent.token_budget.context_window(model_name) or 32768

    def chat_stream(messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]] | None):
        return agent.runtime.chat_stream(model=model, messages=messages, tool_schemas=tool_schemas)

    def execute_tool(name: str, tool_args: dict[str, Any]) -> str:
        if name not in allowed:  # run_subagent filters too; defence in depth
            return json.dumps({"error": f"Tool '{name}' is not available to sub-agents."})
        try:
            result = agent.call_tool(name, tool_args).result
        except Exception as exc:
            result = {"error": str(exc)}
        text = json.dumps(result, ensure_ascii=False, default=str)
        return cap_tool_text(text, CHILD_TOOL_RESULT_MAX_CHARS)

    def fit_messages(messages: list[dict[str, Any]]) -> None:
        # No LLM summary here: stubbing stale tool output is enough for a
        # short-lived child and keeps its context deterministic.
        estimate = agent.token_budget.estimate(
            model=model_name, messages=messages, tools=schemas
        )
        if estimate > int(ctx_window * ELIDE_FRACTION):
            elide_old_context(messages, keep_last=3)

    yield _notice(f"[task] {mode.name}: {description} (up to {mode.max_tool_calls} tool calls)")
    loop = run_subagent(
        chat_stream=chat_stream,
        system_prompt=build_system_prompt(agent, mode),
        prompt=prompt.strip(),
        tool_schemas=schemas,
        execute_tool=execute_with_approval or execute_tool,
        max_tool_calls=mode.max_tool_calls,
        fit_messages=fit_messages,
        recover_text_calls=_parse_text_tool_calls,
        should_stop=getattr(agent, "should_stop", None),
    )
    result: dict[str, Any] = yield from loop
    yield _notice(
        f"[task] {result.get('status')}: {result.get('tool_calls', 0)} tool calls, "
        f"{len(str(result.get('answer', '')))} chars returned",
        level="info" if result.get("status") == "completed" else "warn",
    )
    try:
        agent.audit.record(
            tool_name="task",
            permission="read_only",
            arguments={"description": description, "mode": mode.name},
            result_summary=f"{result.get('status')} after {result.get('tool_calls')} tool calls",
            confirmation_required=False,
            elapsed_seconds=round(time.monotonic() - started, 4),
        )
    except Exception:
        pass
    return result


__all__ = [
    "CHILD_TOOL_RESULT_MAX_CHARS",
    "MAX_ANSWER_CHARS",
    "SUBAGENT_MODES",
    "SubagentMode",
    "build_system_prompt",
    "run_subagent",
    "run_task",
]
