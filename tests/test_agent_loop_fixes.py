"""Regression tests for agent-loop bugs fixed after the characterization goldens.

They drive the real loop with the scripted provider of
``test_agent_loop_characterization`` and assert one behaviour each.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_agent_loop_characterization import STALL, Scenario, _agent, _run, call, delta, think

from codeagents.core.schemas import Chat, TextContent, ThinkingContent, UserMessage
from codeagents.surfaces.http.persistence import messages_from_events


def _go(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    turns: list[list[dict[str, Any]]],
    *,
    files: dict[str, str] | None = None,
    window: int = 32768,
    requests: list[dict[str, Any]] | None = None,
):
    agent, model, _ = _agent(tmp_path, monkeypatch, Scenario("t", turns, files=files or {}))
    agent.token_budget.observe_context_window(agent.router.for_task("general").name, window)
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text="go")])], meta={})
    run, new = _run(agent, chat, "general", [], start_index=1)
    assert not model.turns, "scripted turns the loop never asked for"
    if requests is not None:
        requests.extend(model.requests)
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
    turns = [[think("Let me"), delta("Hel"), STALL], [delta("Hello")]]
    run, new = _go(tmp_path, monkeypatch, turns)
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


# ── 2. an approval prompt never outlives its run ────────────────────────


def _write_needing_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sc = Scenario(
        "t",
        [[call("write_file", {"path": "a.txt", "content": "x"})], [delta("spare")]],
        allow_write=False,
    )
    agent, _model, _ = _agent(tmp_path, monkeypatch, sc)
    return agent


def test_closing_the_run_at_the_approval_prompt_releases_it(tmp_path, monkeypatch) -> None:
    from codeagents.core.routing import _PENDING_DECISIONS

    agent = _write_needing_approval(tmp_path, monkeypatch)
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text="go")])], meta={})
    stream = agent.complete_chat_stream(chat, task="general")
    pending = next(e for e in stream if e.type == "tool_pending")
    assert pending.decision_id in _PENDING_DECISIONS
    stream.close()  # e.g. the client went away while the prompt showed
    assert pending.decision_id not in _PENDING_DECISIONS

    from codeagents.core.routing import decision_status

    assert decision_status(pending.decision_id) == "cancelled"


def test_late_confirm_after_cancel_is_gone_and_unknown_is_404(tmp_path, monkeypatch) -> None:
    from sessions_fakes import FakeFactory, wait_for
    from test_sessions_http import Harness

    from codeagents.core.routing import _PENDING_DECISIONS

    ws = tmp_path / "ws"
    ws.mkdir()
    agent = _write_needing_approval(ws, monkeypatch)
    h = Harness(tmp_path, FakeFactory(lambda _a, chat, _t: agent.complete_chat_stream(chat)))
    try:
        chat = h.store.create(title="t")
        assert h.request("POST", f"/chats/{chat.id}/messages", {"text": "go"})[0] == 202
        wait_for(lambda: h.runs.status(chat.id) == "awaiting_approval")
        assert h.request("POST", f"/chats/{chat.id}/cancel") == (200, {"cancelled": True})
        assert h.runs.wait_idle(chat.id, timeout=5)
        pending = next(e for e in h.events(chat.id) if e["type"] == "tool_pending")
        decision_id = pending["decision_id"]
        assert decision_id not in _PENDING_DECISIONS

        status, body = h.request(
            "POST", "/chat/confirm", {"decision_id": decision_id, "approved": True}
        )
        assert (status, body.get("error"), body.get("status")) == (
            410,
            "decision_closed",
            "cancelled",
        )
        assert not (ws / "a.txt").exists()
        status, body = h.request(
            "POST", "/chat/confirm", {"decision_id": "f" * 32, "approved": True}
        )
        assert (status, body.get("error")) == (404, "decision_not_found")
    finally:
        h.close()


# ── 3. the turn-limit summary request is fitted like any other ──────────


def test_turn_limit_summary_is_fitted_with_goal_note_and_output_cap(
    tmp_path, monkeypatch
) -> None:
    from test_agent_loop_characterization import _lines

    from codeagents.core.loop import control, driver

    monkeypatch.setattr(driver, "MAX_TURNS", 2)
    monkeypatch.setattr(control, "MAX_TURNS", 2)
    files = {"big.txt": _lines("big", 200), **{f"s{i}.txt": f"small {i}\n" for i in range(4)}}
    turns = [
        [call("read_file", {"path": "big.txt"})],
        [call("read_file", {"path": f"s{i}.txt"}) for i in range(4)],
        [delta("Read five files; nothing left.")],
    ]
    requests: list[dict[str, Any]] = []
    run, _ = _go(tmp_path, monkeypatch, turns, files=files, window=6144, requests=requests)
    assert run["events"][-1]["stop_reason"] == "max_turns"
    summary = requests[-1]
    assert summary["tools"] is False
    # The window, not the provider default, caps the reply…
    assert "max_tokens" in summary["kwargs"]
    # …and the compacted history ends with the task reminder.
    last = summary["messages"][-1]
    assert last["role"] == "user" and "maximum number of tool-call iterations" in last["content"]
    assert "<task-reminder>" in last["content"]


# ── 5. a stall after complete tool calls is reported ────────────────────


def test_stall_after_complete_tool_calls_is_reported(tmp_path, monkeypatch) -> None:
    turns = [
        [call("read_file", {"path": "a.txt"}), call("ls", {"path": "."}), STALL],
        [delta("ok")],
    ]
    run, _ = _go(tmp_path, monkeypatch, turns, files={"a.txt": "hello\n"})
    notices = [e["message"] for e in run["events"] if e["type"] == "notice"]
    assert any(
        m.startswith("Model stalled") and m.endswith("Running the 2 tool calls it completed.")
        for m in notices
    ), notices
    assert [e["type"] for e in run["events"]].count("tool_result") == 2
    assert run["events"][-1]["stop_reason"] == "completed"


# ── 4. an approved call runs the arguments that were checked ────────────


def test_approved_call_is_validated_once_and_runs(tmp_path, monkeypatch) -> None:
    agent = _write_needing_approval(tmp_path, monkeypatch)
    checks: list[bool] = []
    original = agent._invalid_tool_arguments

    def spy(name, args, spec, *, strict=False):
        checks.append(strict)
        return original(name, args, spec, strict=strict)

    monkeypatch.setattr(agent, "_invalid_tool_arguments", spy)
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text="go")])], meta={})
    run, _ = _run(agent, chat, "general", [{"approved": True}], start_index=1)
    assert checks == [True]  # the strict check before the prompt, nothing after
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "x"
    assert run["events"][-1]["stop_reason"] == "completed"
