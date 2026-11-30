"""Stage 1 — prepare the request.

Once per run (:func:`prepare_run`): speech-to-text, model routing, the
mode's toolbox, the system prompt, recall, the environment note and the
compaction state. Before every request (:func:`fit_turn_context`): keep the
prompt inside the context window (elision, spill, LLM summary, saved
summary, output reserve); the goal note is added when the request is sent
(``AgentCore._request_messages``).
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Generator
from concurrent.futures import CancelledError
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

from codeagents.core.conversation.compaction import PromptTooLarge
from codeagents.core.loop.discovery import ToolDiscovery
from codeagents.core.loop.planning import PlanRun
from codeagents.core.loop.state import RunState
from codeagents.core.runtime.activation_capture import ActivationCapture
from codeagents.core.routing import allowed_permissions_for_mode
from codeagents.core.runtime.model_usage import RequestModel, model_request
from codeagents.core.runtime.providers.openai_compat import detect_server
from codeagents.core.schemas import Chat, FunctionSpec, merge_chat_meta, stable_hash
from codeagents.core.stream_events import (
    AgentStreamEvent,
    StreamModelInfoEvent,
    StreamInferenceProgressEvent,
    StreamNoticeEvent,
)
from codeagents.observability.inference_progress import publish_inference_progress
from codeagents.tools.plans import active_chat_plan, plan_store_for
from codeagents.tools.vision import VIEW_IMAGE

if TYPE_CHECKING:
    from codeagents.core.orchestrator import AgentCore


def _replay_user_context(
    agent: AgentCore, raw: list[dict[str, Any]], prepared: list[dict[str, Any]], *, scope: tuple[str, ...],
) -> None:
    """Keep earlier recall/environment snapshots for matching text turns on a warm agent."""
    latest = next((i for i in reversed(range(len(raw))) if raw[i]["role"] == "user"), None)
    if latest is None:
        return
    snapshots = dict(agent.user_prompt_cache)
    prefix = stable_hash(scope)
    for i, message in enumerate(raw[:latest + 1]):
        content = message.get("content")
        if isinstance(content, str) and len(content) >= 4096:
            # Keep large historical results out of the JSON encoder used for the key.
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            fields = {key: value for key, value in message.items() if key != "content"}
            prefix = stable_hash((prefix, fields, digest))
        else:
            prefix = stable_hash((prefix, message))
        if message["role"] != "user":
            continue
        if i == latest:
            content = prepared[i]["content"]
            if isinstance(content, str) and len(content) <= 65536:
                agent.user_prompt_cache.append((prefix, content))
        elif prefix in snapshots:
            prepared[i] = {**message, "content": snapshots[prefix]}


def prepare_run(
    agent: AgentCore, chat: Chat, *, task: str | None, runtime_lease: ExitStack | None = None,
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
    provider = agent.config.provider_for(model)
    # Pin the active chat id onto the workspace so plan tools (and any
    # future per-chat side-effects) write into <chats_dir>/<chat_id>/plans/
    # without forcing the model to thread chat_id through every call.
    agent.workspace.chat_id = chat.id or ""
    agent.workspace.chat_model = model  # research sub-calls reuse it
    agent._restore_cwd(chat)
    meta = merge_chat_meta(chat.meta)
    mode = meta.mode
    allowed = allowed_permissions_for_mode(mode)
    supports_vision = getattr(agent.runtime, "supports_vision", None)
    vision_supported = supports_vision(model) if supports_vision else "vision" in model.caps or model.role == "vision"
    # The mode decides what the model may call; a client-supplied
    # ``chat.functions`` list must not widen it.
    # A regular turn takes the published MCP inventory, so a cold package
    # install cannot stall Ask or Agent. Explicit MCP opt-in awaits discovery.
    def catalog() -> list[FunctionSpec]:
        remote = {}
        if meta.mcp_servers_enabled is not False:
            remote = agent.tools.remote_tools(
                mode=mode, permissions=allowed, discover=meta.mcp_servers_enabled is True,
            )
        specs = agent._agent_tools_as_specs(
            allowed_permissions=allowed, mode=mode, mcp_snapshot=remote,
        )
        if not vision_supported:
            return [spec for spec in specs if spec.name != VIEW_IMAGE]
        return specs

    discovery = None
    if mode == "agent":
        discovery = ToolDiscovery(
            catalog, maintenance=model.key == "maintenance", supplied=chat.functions
        )
        discovery.restore(chat)
        allowed_tool_names = discovery.allowed_names()
        tool_schemas = discovery.schemas()
    else:
        tools = catalog()
        allowed_tool_names = {t.name for t in tools}
        tool_schemas = [t.to_json_schema() for t in tools] or None

    checklist = agent._active_plan_digest() if mode == "agent" else ""
    chat = agent._ensure_system_prompt(chat, mode=mode, model_name=model_name)
    replay = agent._reasoning_replay(model)
    messages = chat.to_openai_messages(
        reasoning_model=replay.history_model, latest_reasoning=replay.latest,
    )
    plan_run = None
    if mode == "plan":
        saved = active_chat_plan(agent.workspace, kind="plan")
        plan_run = PlanRun(plan_store_for(agent.workspace), saved.id if saved else "")
        if saved:
            messages[0]["content"] += (
                f"\n\nSaved plan at the start of this run (plan_id={saved.id}). "
                "Resume from this checklist; use subsequent tool results for updates.\n"
                + saved.to_markdown()
            )

    # ── Auto chat-RAG (Phase 2.A.3) ──
    # A warm steering turn already inherits the prior recall from its
    # cached prefix. Avoid a synchronous embedding request (and potential
    # model swap) before the local model can process the new instruction.
    raw = messages.copy()
    previous = chat.meta.get("last_run")
    steering = (
        isinstance(previous, dict) and previous.get("status") == "cancelled"
        and previous.get("model") == model_name and bool(agent.user_prompt_cache)
    )
    if not steering:
        try:
            agent._inject_auto_recall(messages)
        except Exception:
            pass
    # After recall, which searches with the user's own words.
    agent._append_environment_note(messages, mode=mode, plan_checklist=checklist)
    _replay_user_context(
        agent, raw, messages,
        scope=(chat.id, str(agent.workspace.root), mode, provider.base_url, model_name,
               agent.workspace.permission_level),
    )
    agent._start_compaction_state(chat, messages, mode, raw=raw)

    yield StreamModelInfoEvent(model=model_name, **route.event_fields())

    if runtime_lease is not None:
        backend = detect_server(provider) if provider.kind == "openai_compat" else provider.kind
        target = RequestModel(provider, backend, model_name, model.key)
        runtime_lease.enter_context(model_request(target, reserve_run=True))
    if publish_inference_progress.get():
        yield StreamInferenceProgressEvent(model=model_name, phase="preparing")
    model_prepare_started = time.monotonic()
    if agent.prepare_model:
        agent.prepare_model(model)
    model_prepare_seconds = time.monotonic() - model_prepare_started if agent.prepare_model else None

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
        discovery=discovery,
        allowed_tool_names=allowed_tool_names,
        tool_schemas=tool_schemas,
        messages=messages,
        activation_capture=ActivationCapture.from_meta(chat.meta),
        plan_run=plan_run,
        vision_supported=vision_supported,
        model_prepare_seconds=model_prepare_seconds,
    )


def fit_turn_context(
    state: RunState, *, with_tools: bool = True
) -> Generator[AgentStreamEvent, None, None]:
    """Fit the history into the window before the next request
    (``with_tools=False``: a request sent without the tool list)."""
    # Keep the prompt inside the window the runtime really has —
    # otherwise Ollama silently drops the head (system prompt and
    # the user's request) once it overflows.
    fit_started = time.monotonic()
    try:
        state.messages, notices = state.agent._fit_context(
            state.messages,
            tool_schemas=state.tool_schemas if with_tools else None,
            model=state.model,
            model_name=state.model_name,
        )
        for notice in notices:
            yield StreamNoticeEvent(level="info", message=notice,
                                    category="inference" if publish_inference_progress.get() else None)
    except (CancelledError, PromptTooLarge):
        raise
    except Exception as exc:
        yield StreamNoticeEvent(level="warn", message=f"context check failed: {exc}")
    finally:
        state.context_fit_seconds = time.monotonic() - fit_started
