"""State the agent loop carries between its stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from codeagents.core.conversation.loop_guard import LoopGuard

if TYPE_CHECKING:
    from codeagents.core.orchestrator import AgentCore


class Flow(Enum):
    """What the loop does after a stage."""

    PROCEED = "proceed"  # on to the next stage of this turn
    NEXT_TURN = "next_turn"  # straight to the next request
    STOP = "stop"  # the run is over (its done event was yielded)


@dataclass
class RunState:
    """One ``complete_chat_stream`` call: fixed by :func:`prepare_run`,
    then updated turn after turn."""

    agent: AgentCore
    model: Any  # the routed ModelProfile
    model_name: str
    mode: str
    allowed_tool_names: set[str]
    tool_schemas: list[dict[str, Any]] | None
    # The request history; context fitting may replace the list.
    messages: list[dict[str, Any]]
    # Consecutive empty/errored turns tolerated before giving up; reset
    # whenever the model makes progress.
    auto_continues_used: int = 0
    # Provider notices (e.g. "audio sent as a placeholder") repeat on
    # every tool turn; surface each one once per request.
    runtime_notices: set[str] = field(default_factory=set)
    # Requests in a row the stall watchdog cancelled (see base.py).
    stalls_in_row: int = 0
    speed_warned: bool = False
    # Repeated identical tool calls since the user's message (stuck loops).
    guard: LoopGuard = field(default_factory=LoopGuard)


@dataclass
class TurnOutput:
    """What one model request produced."""

    full_content: str = ""
    had_thinking: bool = False
    thinking_parts: list[str] = field(default_factory=list)
    collected_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    # Calls announced with ``tool_call_start`` (complete or not).
    tool_call_starts: int = 0
    # Captured runtime error (e.g. HTTP 500 "invalid JSON in tool
    # call"). When set, we feed it back to the model as a
    # corrective nudge instead of stalling the chat.
    stream_error_msg: str | None = None
    stall_msg: str | None = None
    first_token_at: float | None = None
