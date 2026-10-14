"""Regression tests for agent-loop bugs fixed after the characterization goldens.

They drive the real loop with the scripted provider of
``test_agent_loop_characterization`` and assert one behaviour each.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_agent_loop_characterization import STALL, Scenario, _agent, _run, delta, think

from codeagents.core.schemas import Chat, TextContent, ThinkingContent, UserMessage
from codeagents.surfaces.http.persistence import messages_from_events


def _go(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turns: list[list[dict[str, Any]]]):
    agent, model, _ = _agent(tmp_path, monkeypatch, Scenario("t", turns))
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text="go")])], meta={})
    run, new = _run(agent, chat, "general", [], start_index=1)
    assert not model.turns, "scripted turns the loop never asked for"
    return run, new


def _blocks(messages: list[Any]) -> list[tuple[str, str]]:
    out = []
    for message in messages:
        for block in message.content:
            if isinstance(block, TextContent):
                out.append(("text", block.text))
            elif isinstance(block, ThinkingContent):
                out.append(("thinking", block.thinking))
            else:
                out.append((block.type, ""))
    return out


# ── 1. a stall mid-reply: the retry replaces the partial reply ──────────


def test_stall_mid_reply_persists_only_the_retry(tmp_path, monkeypatch) -> None:
    run, new = _go(tmp_path, monkeypatch, [[think("Let me"), delta("Hel"), STALL], [delta("Hello")]])
    retract = [e for e in run["events"] if e["type"] == "retract"]
    assert retract == [
        {
            "event": "StreamRetractEvent",
            "type": "retract",
            "reason": "stalled",
            "text": "Hel",
            "thinking": "Let me",
            "tool_calls": 0,
        }
    ]
    assert _blocks(new) == [("text", "Hello")]


def test_stall_retract_keeps_earlier_turns_and_drops_interleaved_blocks(
    tmp_path, monkeypatch
) -> None:
    turns = [
        [think("Hmm.")],  # empty turn: auto-continue, its thinking stays
        [think("a"), delta("b"), think("c"), delta("d"), STALL],
        [delta("Hello")],
    ]
    _run_record, new = _go(tmp_path, monkeypatch, turns)
    assert _blocks(new) == [("thinking", "Hmm."), ("text", "Hello")]


def test_stall_retract_counts_unfinished_tool_calls(tmp_path, monkeypatch) -> None:
    start = {"type": "tool_call_start", "index": 0, "name": "read_file"}
    part = {"type": "tool_call_delta", "index": 0, "name": "read_file", "delta": '{"pa'}
    run, new = _go(tmp_path, monkeypatch, [[start, part, STALL], [delta("ok")]])
    retract = next(e for e in run["events"] if e["type"] == "retract")
    assert (retract["text"], retract["thinking"], retract["tool_calls"]) == ("", "", 1)
    assert _blocks(new) == [("text", "ok")]


def test_stall_without_output_emits_no_retract(tmp_path, monkeypatch) -> None:
    run, _ = _go(tmp_path, monkeypatch, [[STALL], [delta("Hello")]])
    assert not [e for e in run["events"] if e["type"] == "retract"]


def test_retract_that_does_not_match_removes_nothing() -> None:
    rows = [
        {"type": "thinking", "content": "plan"},
        {"type": "delta", "content": "Hello"},
        {"type": "retract", "text": "zzz", "thinking": "nope"},
    ]
    new, _ = messages_from_events(rows, start_index=1)
    assert _blocks(new) == [("thinking", "plan"), ("text", "Hello")]
