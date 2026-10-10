"""The agent loop behind :meth:`AgentCore.complete_chat_stream`.

One request runs as a pipeline of stages (:func:`run_agent_loop` in
:mod:`.driver`), each in its own module:

1. :mod:`.prepare` — speech-to-text, routing, toolbox, system prompt,
   recall, environment note; before every request, fit the context
   window (elision, spill, summaries, output reserve);
2. :mod:`.model_call` — one streamed request, the stall watchdog;
3. :mod:`.tool_calls` — repair, text-call recovery, re-ask, the
   assistant message;
4. :mod:`.tool_exec` — authorisation, validation, approvals, execution,
   result capping, the loop guard;
5. :mod:`.control` — auto-continue, stop reasons, the turn limit.

Per-request state is a :class:`~.state.RunState`, one model reply a
:class:`~.state.TurnOutput`. The stages call back into
:class:`~codeagents.core.orchestrator.AgentCore` for the services it owns
(tools and policy, context fitting, approvals store, audit log); the
policies themselves live in :mod:`codeagents.core.conversation`.
"""

from codeagents.core.loop.driver import run_agent_loop
from codeagents.core.loop.state import Flow, RunState, TurnOutput

__all__ = ["Flow", "RunState", "TurnOutput", "run_agent_loop"]
