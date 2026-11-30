"""The agent loop: one request, turn after turn, as a pipeline of stages."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import ExitStack
from contextvars import ContextVar
from typing import TYPE_CHECKING

from codeagents.core.loop.control import (
    MAX_TURNS, decide_after_turn, finish_at_turn_limit, stop_at_context_limit, stream_with_context_recovery,
)
from codeagents.core.loop.discovery import CODING_FOCUS
from codeagents.core.loop.model_call import watch_stall
from codeagents.core.loop.prepare import fit_turn_context, prepare_run
from codeagents.core.loop.state import Flow
from codeagents.core.loop.tool_calls import settle_tool_calls
from codeagents.core.loop.tool_exec import run_tool_calls
from codeagents.core.schemas import Chat
from codeagents.core.stream_events import AgentStreamEvent, StreamDoneEvent

if TYPE_CHECKING:
    from codeagents.core.orchestrator import AgentCore


# Sessions can hand off only after the entire tool batch, including its results.
handoff_after_step: ContextVar[Callable[[], bool] | None] = ContextVar("handoff_after_step", default=None)


def run_agent_loop(
    agent: AgentCore, chat: Chat, *, task: str | None
) -> Generator[AgentStreamEvent, None, None]:
    """Stream one request: model turns and tool calls until the model
    answers, gives up, or a limit stops it. Every way out yields a
    ``done`` event with the stop reason."""
    with ExitStack() as runtime_lease:
        state = yield from prepare_run(agent, chat, task=task, runtime_lease=runtime_lease)
        if state.discovery is not None and state.discovery.searchable:
            extras = agent._restore_discovery_focus(state.model)
            if extras is not None:
                state.tool_schemas = state.discovery.focus(extras)
            elif agent._start_schema_pressure(state.messages, model=state.model, tool_schemas=state.tool_schemas):
                state.tool_schemas = state.discovery.focus(CODING_FOCUS)
                # Recheck the required input with the smaller toolbox. History
                # can be shortened by fit_turn_context with these tools in place.
                if agent._over_start_schema_budget(
                    state.messages, model=state.model, tool_schemas=state.tool_schemas,
                ):
                    state.tool_schemas = state.discovery.focus()
        for _turn in range(MAX_TURNS):
            yield from fit_turn_context(state)
            turn = yield from stream_with_context_recovery(state)
            if (yield from stop_at_context_limit(state, turn)):
                return
            flow = yield from watch_stall(state, turn)
            if flow is Flow.STOP:
                return
            if flow is Flow.NEXT_TURN:
                continue
            yield from settle_tool_calls(state, turn)
            flow = yield from decide_after_turn(state, turn)
            if flow is Flow.STOP:
                return
            if flow is Flow.NEXT_TURN:
                continue
            if (yield from run_tool_calls(state, turn)) is Flow.STOP:
                return
            handoff = handoff_after_step.get()
            if handoff is not None and handoff():
                yield StreamDoneEvent(model=state.model_name, stop_reason="after_step")
                return
        yield from finish_at_turn_limit(state)
