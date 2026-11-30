from __future__ import annotations

from pathlib import Path

import pytest

from codeagents.core.orchestrator import AgentCore, _allowed_permissions_for_mode
from codeagents.core.modes import MODE_TOOLS, filter_for_mode, whitelist_for


def _names(specs) -> set[str]:
    return {s.name for s in specs}


def test_whitelist_for_known_modes() -> None:
    assert whitelist_for("ask") == set(MODE_TOOLS["ask"])
    assert whitelist_for("plan") == set(MODE_TOOLS["plan"])
    assert whitelist_for("research") == set(MODE_TOOLS["ask"])


def test_open_agent_and_invalid_modes() -> None:
    assert whitelist_for("agent") is None
    assert whitelist_for("general") is None
    with pytest.raises(ValueError):
        whitelist_for("totally-unknown")


class _S:
    def __init__(self, name: str) -> None:
        self.name = name


def test_filter_drops_outside_whitelist() -> None:
    specs = [_S("read_file"), _S("write_file"), _S("bash"), _S("grep")]
    out = filter_for_mode("ask", specs)
    assert _names(out) == {"read_file", "grep"}


def test_filter_keeps_everything_in_agent_mode() -> None:
    specs = [_S("read_file"), _S("write_file"), _S("bash")]
    assert _names(filter_for_mode("agent", specs)) == {"read_file", "write_file", "bash"}


def test_agent_visible_tools_per_mode(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)

    ask_specs = agent._agent_tools_as_specs(
        allowed_permissions=_allowed_permissions_for_mode("ask"), mode="ask"
    )
    plan_specs = agent._agent_tools_as_specs(
        allowed_permissions=_allowed_permissions_for_mode("plan"), mode="plan"
    )
    agent_specs = agent._agent_tools_as_specs(mode="agent")

    ask_names = _names(ask_specs)
    plan_names = _names(plan_specs)
    agent_names = _names(agent_specs)

    # ask is fully read-only; no write/shell/plan tools.
    assert "bash" not in ask_names
    assert "write_file" not in ask_names
    assert "create_plan" not in ask_names
    assert "read_file" in ask_names
    assert "web_search" in ask_names
    assert "recall_chat" in ask_names

    # plan = ask superset + plan tools
    assert {"create_plan", "patch_plan", "mark_step", "list_plans"}.issubset(plan_names)
    assert {"bash", "edit_file", "write_file"} <= plan_names

    # agent has the full default toolbox (>= 15 tools).
    assert len(agent_names) >= 15
    assert "bash" in agent_names
    assert "write_file" in agent_names


def test_research_mode_excludes_destructive_tools(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    specs = agent._agent_tools_as_specs(mode="research")
    names = _names(specs)
    for forbidden in {"bash", "write_file", "edit_file", "rm"}:
        assert forbidden not in names, f"{forbidden} must not be visible in research"


def test_agent_authorizes_the_entire_connected_catalog(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    assert _names(agent._agent_tools_as_specs(mode="agent")) == _names(agent._agent_tools_as_specs())
