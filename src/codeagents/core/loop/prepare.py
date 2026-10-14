"""Stage 1 — prepare the request.

Once per run (:func:`prepare_run`): speech-to-text, model routing, the
mode's toolbox, the system prompt, recall, the environment note and the
compaction state. Before every request (:func:`fit_turn_context`): keep the
prompt inside the context window (elision, spill, LLM summary, saved
summary, output reserve); the goal note is added when the request is sent
(``AgentCore._request_messages``).
"""

from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING

from codeagents.core.loop.state import RunState
from codeagents.core.routing import allowed_permissions_for_mode
from codeagents.core.schemas import Chat, merge_chat_meta
from codeagents.core.stream_events import (
    AgentStreamEvent,
    StreamModelInfoEvent,
    StreamNoticeEvent,
)

if TYPE_CHECKING:
    from codeagents.core.orchestrator import AgentCore


def prepare_run(
    agent: AgentCore, chat: Chat, *, task: str | None
) -> Generator[AgentStreamEvent, None, RunState]:
    """Route the chat and build the first request; yields the transcript
    (voice) and model_info events."""
    from codeagents.core.stt import transcribe_turn

    # Voice messages become text first, so "auto" routing and the model
    # see the transcript; an explicit model choice always wins.
    agent.router.runtime = agent.runtime
    yield from transcribe_turn(
        chat, task=task, config=agent.config, runtime=agent.runtime, router=agent.router
    )
    route = agent.router.route(task, chat=chat)
    model = route.profile
    model_name = model.name
    # Pin the active chat id onto the workspace so plan tools (and any
    # future per-chat side-effects) write into <chats_dir>/<chat_id>/plans/
    # without forcing the model to thread chat_id through every call.
    agent.workspace.chat_id = chat.id or ""
    agent.workspace.chat_model = model  # research sub-calls reuse it
    agent._restore_cwd(chat)
    meta = merge_chat_meta(chat.meta)
    mode = meta.mode
    if mode == "general":
        mode = "agent"
    allowed = allowed_permissions_for_mode(mode)
    # The mode decides what the model may call; a client-supplied
    # ``chat.functions`` list must not widen it.
    tools = agent._agent_tools_as_specs(allowed_permissions=allowed, mode=mode)
    allowed_tool_names = {t.name for t in tools}
    chat = agent._ensure_system_prompt(chat, mode=mode, model_name=model_name)

    messages = chat.to_openai_messages()
    tool_schemas = [t.to_json_schema() for t in tools] if tools else None

    # ── Auto chat-RAG (Phase 2.A.3) ──
    # On every turn, if history is long enough, ask the per-chat
    # embedding store for relevant earlier messages and inject them
    # as a hidden ``system`` block right before the latest user msg.
    try:
        agent._inject_auto_recall(messages)
    except Exception:
        pass
    # After recall, which searches with the user's own words.
    agent._append_environment_note(messages)
    agent._start_compaction_state(chat, messages, mode)

    yield StreamModelInfoEvent(model=model_name, **route.event_fields())

    # Cloud / non-Ollama providers cannot be asked what window they
    # allocated; budget with the configured one from the first turn.
    try:
        hinted_ctx = agent.runtime.context_window_hint(model)
        if hinted_ctx:
            agent.token_budget.observe_context_window(model_name, hinted_ctx)
    except Exception:
        pass

    return RunState(
        agent=agent,
        model=model,
        model_name=model_name,
        mode=mode,
        allowed_tool_names=allowed_tool_names,
        tool_schemas=tool_schemas,
        messages=messages,
    )


def fit_turn_context(
    state: RunState, *, with_tools: bool = True
) -> Generator[AgentStreamEvent, None, None]:
    """Fit the history into the window before the next request
    (``with_tools=False``: a request sent without the tool list)."""
    # Keep the prompt inside the window the runtime really has —
    # otherwise Ollama silently drops the head (system prompt and
    # the user's request) once it overflows.
    try:
        state.messages, notices = state.agent._fit_context(
            state.messages,
            tool_schemas=state.tool_schemas if with_tools else None,
            model=state.model,
            model_name=state.model_name,
        )
        for notice in notices:
            yield StreamNoticeEvent(level="info", message=notice)
    except Exception as exc:
        yield StreamNoticeEvent(level="warn", message=f"context check failed: {exc}")
