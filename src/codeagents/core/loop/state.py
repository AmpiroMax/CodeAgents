"""State the agent loop carries between its stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from time import monotonic
from typing import TYPE_CHECKING, Any

from codeagents.core.conversation.loop_guard import LoopGuard
from codeagents.core.runtime.activation_capture import ActivationCapture

if TYPE_CHECKING:
    from codeagents.core.loop.discovery import ToolDiscovery
    from codeagents.core.loop.planning import PlanRun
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
    activation_capture: ActivationCapture = field(default_factory=ActivationCapture)
    discovery: ToolDiscovery | None = None
    plan_run: PlanRun | None = None
    vision_supported: bool = False
    model_prepare_seconds: float | None = None
    context_fit_seconds: float | None = None
    # Consecutive runtime errors tolerated before giving up; reset
    # whenever the model makes progress.
    auto_continues_used: int = 0
    context_recovery_used: bool = False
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
    thinking_parts: list[str] = field(default_factory=list)
    collected_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    # Calls announced with ``tool_call_start`` (complete or not).
    tool_call_starts: int = 0
    # Captured runtime error (e.g. HTTP 500 "invalid JSON in tool
    # call"). When set, we feed it back to the model as a
    # corrective nudge instead of stalling the chat.
    stream_error_msg: str | None = None
    context_overflow: bool = False
    overflow_context_window: int | None = None
    output_context_exhausted: bool = False
    output_limit_reached: bool = False
    stall_msg: str | None = None
    request_started_at: float = field(default_factory=monotonic)
    first_token_at: float | None = None
