"""Mode toolboxes for the evidence workflow, and the research prompt."""

from __future__ import annotations

import json
from pathlib import Path

from codeagents.capabilities.subagents import SUBAGENT_MODES
from codeagents.core.modes import MODE_TOOLS, allowed_permissions_for, resolve_prompt
from codeagents.core.orchestrator import AgentCore

LEDGER_TOOLS = {"note", "read_notes", "bibliography", "verify_citations"}


def test_research_mode_sees_the_ledger_tools_and_task(tmp_path: Path) -> None:
    assert LEDGER_TOOLS | {"task"} <= set(MODE_TOOLS["research"])
    agent = AgentCore.from_workspace(tmp_path)
    names = {
        s.name
        for s in agent._agent_tools_as_specs(
            allowed_permissions=allowed_permissions_for("research"), mode="research"
        )
    }
    assert LEDGER_TOOLS | {"task", "read_pdf", "web_fetch", "save_report"} <= names


def test_agent_mode_gains_search_and_recall(tmp_path: Path) -> None:
    assert {"search_code", "recall_chat", "lsp_hover"} <= set(MODE_TOOLS["agent"])
    agent = AgentCore.from_workspace(tmp_path)
    names = {s.name for s in agent._agent_tools_as_specs(mode="agent")}
    assert {"search_code", "recall_chat"} <= names


def test_explore_sub_agent_can_note_evidence() -> None:
    assert "note" in SUBAGENT_MODES["explore"].tools


def test_research_prompt_drives_the_evidence_loop() -> None:
    prompt = resolve_prompt("research", None)
    for step in ("note", "read_notes", "[S", "save_report", "verify_citations"):
        assert step in prompt, step
    assert "32k" not in prompt and "Context is small" not in prompt
    assert "never opened" in prompt or "not opened" in prompt
    raw = json.loads(
        (Path(__file__).resolve().parents[1] / "registry/prompts/modes/research.json").read_text()
    )
    assert raw["default"].startswith("You are CodeAgents")
