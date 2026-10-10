"""The agent loop: one request, turn after turn, as a pipeline of stages."""

from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING

from codeagents.core.loop.control import MAX_TURNS, decide_after_turn, finish_at_turn_limit
from codeagents.core.loop.model_call import stream_turn, watch_stall
from codeagents.core.loop.prepare import fit_turn_context, prepare_run
from codeagents.core.loop.state import Flow
from codeagents.core.loop.tool_calls import settle_tool_calls
from codeagents.core.loop.tool_exec import run_tool_calls
from codeagents.core.schemas import Chat
from codeagents.core.stream_events import AgentStreamEvent

if TYPE_CHECKING:
    from codeagents.core.orchestrator import AgentCore


def run_agent_loop(
    agent: AgentCore, chat: Chat, *, task: str | None
) -> Generator[AgentStreamEvent, None, None]:
    """Stream one request: model turns and tool calls until the model
    answers, gives up, or a limit stops it. Every way out yields a
    ``done`` event with the stop reason."""
    state = yield from prepare_run(agent, chat, task=task)
    for _turn in range(MAX_TURNS):
        yield from fit_turn_context(state)
        turn = yield from stream_turn(state)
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
    yield from finish_at_turn_limit(state)
