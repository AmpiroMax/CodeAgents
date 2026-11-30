"""Mode toolboxes for the evidence workflow, and the research prompt."""

from __future__ import annotations

from pathlib import Path

from codeagents.capabilities.subagents import SUBAGENT_MODES
from codeagents.core.modes import allowed_permissions_for, resolve_prompt
from codeagents.core.orchestrator import AgentCore

LEDGER_TOOLS = {"note", "read_notes", "bibliography", "verify_citations"}


def test_agent_sees_the_ledger_tools_and_task(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    names = {
        s.name
        for s in agent._agent_tools_as_specs(
            allowed_permissions=allowed_permissions_for("agent"), mode="agent"
        )
    }
    assert LEDGER_TOOLS | {"task", "read_pdf", "web_fetch", "save_report"} <= names


def test_agent_mode_gains_search_and_recall(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    names = {s.name for s in agent._agent_tools_as_specs(mode="agent")}
    assert {"search_code", "recall_chat"} <= names


def test_explore_sub_agent_can_note_evidence() -> None:
    assert "note" in SUBAGENT_MODES["explore"].tools


def test_legacy_research_resolves_to_ask_prompt() -> None:
    assert resolve_prompt("research", None) == resolve_prompt("ask", None)
