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
from codeagents.core.tool_schema import native_tool, optional_param, required_param
from codeagents.core.workspace import Workspace
from codeagents.tools._registry import ToolRegistry

_EXPLORE_BUDGET = SUBAGENT_MODES["explore"].max_tool_calls

USE_SKILL_SPEC = native_tool(
    "use_skill",
    "Load a skill by name, optionally reading a supporting file. "
    "Pass query alone to search installed skill names and descriptions.",
    optional_param("name", "Skill name to load."),
    optional_param("file", "A file inside the skill folder to read instead."),
    optional_param("query", "Search term for skills."),
)

TASK_SPEC = native_tool(
    "task",
    "Run a read-only sub-agent in its own fresh context (same model; it can read and "
    f"search files, the web and papers, up to {_EXPLORE_BUDGET} tool calls). Only its "
    "final answer (<= 2000 chars) comes back, so raw output never fills your context. "
    "Use it for broad questions needing many searches or reads. It cannot edit files "
    "or run commands and does not see this chat: put everything it needs into prompt. "
    "Params: description (3-5 words), prompt (required), mode='explore'.\n\n"
    'Example: task {"description": "find config loading", "prompt": "Where is the '
    'config file parsed and which keys are read? Answer with paths:lines.", '
    '"mode": "explore"}',
    required_param("description", "3-5 word label shown to the user."),
    required_param("prompt", "Self-contained question and expected answer."),
    optional_param(
        "mode",
        "Sub-agent kind; explore = read-only investigation.",
        enum=tuple(SUBAGENT_MODES),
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
