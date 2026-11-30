"""Regression tests for agent-loop bugs fixed after the characterization goldens.

They drive the real loop with the scripted provider of
``test_agent_loop_characterization`` and assert one behaviour each.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_agent_loop_characterization import (
    STALL,
    Scenario,
    _agent,
    _record,
    _run,
    call,
    delta,
    think,
)

from codeagents.core.runtime.providers.base import OUTPUT_CONTEXT_MESSAGE, OUTPUT_LIMIT_MESSAGE
from codeagents.core.schemas import (
    AssistantMessage, AudioContent, Chat, ImageContent, TextContent, ThinkingContent, UserMessage,
)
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


def test_empty_after_a_tool_is_terminal_even_with_usage(tmp_path, monkeypatch) -> None:
    requests = []
    turns = [[call("ls", {"path": "."})], [delta(" \n"), {"type": "context_usage"}]]
    run, _ = _go(tmp_path, monkeypatch, turns, requests=requests)
    assert len(requests) == 2
    assert [e["stop_reason"] for e in run["events"] if e["type"] == "done"] == ["empty_response"]
    assert not any("Auto-continue" in e.get("message", "") for e in run["events"])


def test_runtime_error_without_detail_then_empty_response(tmp_path, monkeypatch) -> None:
    turns = [[{"type": "error", "message": ""}], [{"type": "context_usage"}]]
    record = _record(tmp_path, monkeypatch, Scenario("t", turns))
    assert len(record["requests"]) == 2
    run = record["runs"][0]
    notices = [e["message"] for e in run["events"] if e["type"] == "notice"]
    assert sum("Auto-continue" in n for n in notices) == 1
    assert run["events"][-1]["stop_reason"] == "empty_response"


def test_context_overflow_stops_after_one_request(tmp_path, monkeypatch) -> None:
    requests = []
    message = "HTTP 400: 34821 prompt tokens, context window 32768 tokens"
    turn = [{"type": "error", "code": "context_overflow", "message": message}]
    run, _ = _go(tmp_path, monkeypatch, [turn], requests=requests)
    assert len(requests) == 1
    events = run["events"]
    assert [e["message"] for e in events if e["type"] == "error"] == [message]
    assert [e["stop_reason"] for e in events if e["type"] == "done"] == ["error"]
    assert not any("Auto-continue" in e.get("message", "") for e in events)


@pytest.mark.parametrize("code", ["context_overflow", "output_context_exhausted"])
@pytest.mark.parametrize("succeeds", [True, False])
def test_context_recovery_retries_a_smaller_prompt_once(tmp_path, monkeypatch, code, succeeds) -> None:
    failure = {"type": "error", "code": code, "message": OUTPUT_CONTEXT_MESSAGE}
    turn = [think("discard this attempt"), {"type": "tool_call_start", "name": "ls"}, failure]
    turns = [turn, [delta("recovered")] if succeeds else [failure]]
    agent, model, _ = _agent(tmp_path, monkeypatch, Scenario("context", turns))
    chat = Chat(messages=[
        UserMessage(index=0, content=[TextContent(text="Previous task")]),
        AssistantMessage(index=1, content=[TextContent(text="Previous answer. " * 600)]),
        UserMessage(index=2, content=[TextContent(text="Fresh task.")]),
    ])
    run, new = _run(agent, chat, "general", [], start_index=3)

    assert not model.turns
    first, retried = model.requests
    assert len(str(retried["messages"])) < len(str(first["messages"]))
    assert "Fresh task." in str(retried["messages"][-1])
    assert "discard this attempt" not in str(retried["messages"])
    assert any(e["type"] == "retract" and e["tool_calls"] == 1 for e in run["events"])
    assert _blocks(new) == ([("text", "recovered")] if succeeds else [])
    errors = [event["message"] for event in run["events"] if event["type"] == "error"]
    assert errors == ([] if succeeds else [OUTPUT_CONTEXT_MESSAGE])
    expected = "error" if code == "context_overflow" else "output_limit"
    assert run["events"][-1]["stop_reason"] == ("completed" if succeeds else expected)


@pytest.mark.parametrize("required_words", [3, 12_000])
def test_start_target_preserves_fresh_text_image_and_audio(tmp_path, monkeypatch, required_words) -> None:
    agent, model, _ = _agent(tmp_path, monkeypatch, Scenario("clean_start", [[delta("Done.")]]))
    image = "data:image/png;base64,QUJD"
    instruction = "Fresh instruction: " + "detail " * required_words
    chat = Chat(messages=[
        UserMessage(index=0, content=[TextContent(text="Earlier task")]),
        AssistantMessage(index=1, content=[ThinkingContent(
            thinking="Incomplete old reasoning. " * 1_600, meta={"interrupted": True},
        )]),
        UserMessage(index=2, content=[
            TextContent(text=instruction), ImageContent(image=image),
            AudioContent(path="attachments/test.wav", duration_s=3.0),
        ]),
    ])
    run, _ = _run(agent, chat, "general", [], start_index=3)
    request, = model.requests
    assert "Incomplete old reasoning. " * 80 not in str(request)
    parts = request["messages"][-1]["content"]
    assert any(part.get("text") == instruction for part in parts)
    assert {"type": "image_url", "image_url": {"url": image}} in parts
    assert any(part["type"] == "input_audio" for part in parts)
    assert (agent._last_estimate <= 10_000) == (required_words == 3)
    assert run["events"][-1]["stop_reason"] == "completed"


def test_transient_provider_error_still_retries(tmp_path, monkeypatch) -> None:
    requests = []
    message = "HTTP 503: backend unavailable"
    turns = [[{"type": "error", "message": message}], [delta("recovered")]]
    run, _ = _go(tmp_path, monkeypatch, turns, requests=requests)
    assert len(requests) == 2
    assert run["events"][-1]["stop_reason"] == "completed"


def test_thinking_cut_off_by_legacy_output_limit_stops(tmp_path, monkeypatch) -> None:
    turn = [think("hmm"), {"type": "error", "message": OUTPUT_LIMIT_MESSAGE}]
    run, _ = _go(tmp_path, monkeypatch, [turn])
    assert run["events"][-1]["stop_reason"] == "output_limit"


def test_output_limit_code_skips_reask_of_truncated_arguments(tmp_path, monkeypatch) -> None:
    sc = Scenario(
        "t",
        [
            [
                call("write_file", '{"path": "x", "content": "unfinished'),
                {"type": "error", "code": "output_limit", "message": "Provider length limit"},
            ],
            [delta("Stopped writing.")],
        ],
        complete_json=['{"path": "x", "content": "invented"}'],
    )
    agent, _, reasks = _agent(tmp_path, monkeypatch, sc)
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text="go")])], meta={})
    run, _ = _run(agent, chat, "general", [], start_index=1)
    assert not reasks
    assert not (tmp_path / "x").exists()
    assert run["events"][-1]["stop_reason"] == "completed"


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
        [think("Hmm."), call("read_file", {"path": "a.txt"})],
        [think("a"), delta("b"), think("c"), delta("d"), STALL],
        [delta("Hello")],
    ]
    _run_record, new = _go(tmp_path, monkeypatch, turns)
    assert _blocks(new) == [("thinking", "Hmm."), ("function_call", ""), ("function", ""), ("text", "Hello")]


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
    files = {"big.txt": _lines("big", 200), **{f"s{i}.txt": _lines(f"more-{i}", 100) for i in range(4)}}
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
    # Prompt fitting must not silently cap an unlimited reply.
    assert "max_tokens" not in summary["kwargs"]
    # Fitting keeps the final instruction and places recovery context in the system block.
    last = summary["messages"][-1]
    assert last["role"] == "user" and "maximum number of tool-call iterations" in last["content"]
    system = summary["messages"][0]
    assert system["role"] == "system" and "<task-reminder>" not in system["content"]
    assert any(m["role"] == "user" and m["content"].startswith("go") for m in summary["messages"])
    assert "Compacted history evidence" in system["content"]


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


def test_partial_transcript_snapshots_survive_retract_and_cancellation():
    from codeagents.core.conversation.transcript import TurnTranscript
    from codeagents.surfaces.http.persistence import mark_interrupted_thinking

    transcript = TurnTranscript(start_index=8)
    transcript.append({"type": "thinking", "content": "draft A"})
    transcript.append({"type": "delta", "content": "reply A"})
    earlier, _ = transcript.snapshot()
    transcript.append({"type": "retract", "text": " A", "thinking": " A"})
    later, _ = transcript.snapshot()
    mark_interrupted_thinking(later)

    assert earlier[0].index == later[0].index == 8
    assert _blocks(earlier) == [("thinking", "draft A"), ("text", "reply A")]
    assert _blocks(later) == [("thinking", "draft"), ("text", "reply")]
    assert later[0].content[0].meta == {"interrupted": True}
    assert transcript.snapshot()[0][0].content[0].meta is None
