"""Capability-layer tools: ``use_skill`` and ``task``.

Both keep the tool array small and fixed (it is part of the cached prompt
prefix) while giving the model more on demand: ``use_skill`` loads a skill's
instructions only when needed, ``task`` pushes noisy exploration into an
isolated sub-context. See :mod:`codeagents.capabilities` and docs/skills.md.
"""

from __future__ import annotations

from typing import Any

from codeagents.capabilities.skills import use_skill
from codeagents.capabilities.subagents import SUBAGENT_MODES
from codeagents.core.permissions import Permission
from codeagents.core.workspace import Workspace
from codeagents.tools._registry import ParamSpec, ToolRegistry, ToolSpec

_EXPLORE_BUDGET = SUBAGENT_MODES["explore"].max_tool_calls

USE_SKILL_SPEC = ToolSpec(
    name="use_skill",
    kind="native",
    permission=Permission.READ_ONLY,
    description=(
        "Load a skill (a how-to guide listed under ## Skills): returns its instructions and "
        "the other files in its folder. Call it before starting a task that matches a "
        "skill. Params: name (required), file (optional: read one of the skill's files).\n\n"
        'Example: use_skill {"name": "browser-game"}'
    ),
    params=(
        ParamSpec(name="name", description="Skill name as listed under ## Skills."),
        ParamSpec(
            name="file",
            description="A file inside the skill folder to read instead.",
            required=False,
        ),
    ),
)

TASK_SPEC = ToolSpec(
    name="task",
    kind="native",
    permission=Permission.READ_ONLY,
    description=(
        "Run a read-only sub-agent in its own fresh context (same model; it can read and "
        f"search files, the web and papers, up to {_EXPLORE_BUDGET} tool calls). Only its "
        "final answer (<= 2000 chars) comes back, so raw output never fills your context. "
        "Use it for broad questions needing many searches or reads. It cannot edit files "
        "or run commands and does not see this chat: put everything it needs into prompt. "
        "Params: description (3-5 words), prompt (required), mode='explore'.\n\n"
        'Example: task {"description": "find config loading", "prompt": "Where is the '
        'config file parsed and which keys are read? Answer with paths:lines.", '
        '"mode": "explore"}'
    ),
    params=(
        ParamSpec(name="description", description="3-5 word label shown to the user."),
        ParamSpec(name="prompt", description="Self-contained question and expected answer."),
        ParamSpec(
            name="mode",
            description="Sub-agent kind; explore = read-only investigation.",
            required=False,
            enum=tuple(SUBAGENT_MODES),
        ),
    ),
)


def _task_outside_agent_loop(_args: dict[str, Any]) -> dict[str, Any]:
    # The sub-agent needs a model and streams progress, so the agent loop
    # runs it (AgentCore.complete_chat_stream); direct calls cannot.
    return {
        "error": "task runs only inside an agent chat turn (it needs the chat's model).",
    }


def register_capability_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    registry.register(USE_SKILL_SPEC, handler=lambda args: use_skill(workspace.root, args))
    registry.register(TASK_SPEC, handler=_task_outside_agent_loop)


__all__ = ["TASK_SPEC", "USE_SKILL_SPEC", "register_capability_tools"]
