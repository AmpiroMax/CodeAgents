"""Loop guard: repeated identical tool calls are short-circuited, nudged, then stopped."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.conversation.loop_guard import LoopGuard, call_key
from codeagents.core.orchestrator import AgentCore
from codeagents.core.schemas import Chat, TextContent, UserMessage
from codeagents.core.stream_events import stream_event_to_json

FILE = json.dumps({"path": "game.js", "content": "170| const x = 1;\n171| move(dx, -1);"})


class _Context:
    """The prompt as the guard sees it: tool_call_id -> content."""

    def __init__(self) -> None:
        self.shown: dict[str, str] = {}

    def __call__(self, ref: str) -> str | None:
        return self.shown.get(ref)


def _read(guard: LoopGuard, ctx: _Context, n: int, result: str = FILE, **args: Any):
    call_id = f"c{n}"
    verdict = guard.observe(
        name="read_file",
        args=args or {"path": "game.js", "offset": 170, "limit": 20},
        result_text=result,
        read_only=True,
        tool_call_id=call_id,
        visible=ctx,
    )
    ctx.shown[call_id] = verdict.result_text
    return verdict


def test_repeated_read_is_short_circuited_then_nudged_then_stopped() -> None:
    guard, ctx = LoopGuard(), _Context()
    first = _read(guard, ctx, 1)
    assert first.result_text == FILE and not first.notice and not first.stop

    second = _read(guard, ctx, 2)
    stub = json.loads(second.result_text)
    assert stub["status"] == "unchanged" and stub["same_as_step"] == 1
    assert not second.notice and not second.stop

    third = _read(guard, ctx, 3)
    assert json.loads(third.result_text)["same_as_step"] == 1
    assert "3 times" in json.loads(third.result_text)["loop_guard"]
    assert "repeated 3×" in third.notice and not third.stop

    fourth = _read(guard, ctx, 4)
    assert "4 times" in fourth.stop


def test_changed_result_is_shown_and_restarts_the_count() -> None:
    guard, ctx = LoopGuard(), _Context()
    _read(guard, ctx, 1)
    _read(guard, ctx, 2)
    edited = FILE.replace("-1", "dy: -1")
    changed = _read(guard, ctx, 3, result=edited)
    assert changed.result_text == edited and not changed.notice
    assert json.loads(_read(guard, ctx, 4, result=edited).result_text)["same_as_step"] == 3


def test_repeated_selected_read_preserves_the_token_needed_to_edit() -> None:
    guard, ctx = LoopGuard(), _Context()
    result = json.dumps({"path": "game.js", "content": "3|score = 0",
                         "selection_id": "3-3-0123456789abcdef"})
    for step in (1, 2):
        observed = _read(guard, ctx, step, result, path="game.js", for_edit=True, offset=3, limit=1)
    repeated = json.loads(observed.result_text)
    assert repeated["same_as_step"] == 1
    assert repeated["selection_id"] == "3-3-0123456789abcdef"
    assert repeated["path"] == "game.js"
    assert "content" not in repeated


def test_no_short_circuit_once_the_earlier_copy_left_the_context() -> None:
    guard, ctx = LoopGuard(), _Context()
    _read(guard, ctx, 1)
    ctx.shown["c1"] = '{"path": "game.js"}\n…[older tool output elided]'
    again = _read(guard, ctx, 2)
    assert again.result_text == FILE  # the model needs the content again
    # …and later repeats point at this fresh copy.
    assert json.loads(_read(guard, ctx, 3).result_text)["same_as_step"] == 2


def test_nemotron_interleaved_rereads() -> None:
    # The overnight trace: the same 20 lines re-read between other reads.
    guard, ctx = LoopGuard(), _Context()
    views = [(170, 20), (165, 30), (170, 20), (170, 10), (170, 20)]
    verdicts = [
        _read(guard, ctx, i, result=f"lines {off}+{lim}", path="game.js", offset=off, limit=lim)
        for i, (off, lim) in enumerate(views)
    ]
    assert verdicts[1].result_text == "lines 165+30"
    assert json.loads(verdicts[2].result_text)["status"] == "unchanged"
    assert verdicts[4].notice  # third identical read: change approach


def test_identical_shell_calls_are_nudged_and_stopped_but_never_replaced() -> None:
    guard = LoopGuard()
    out = json.dumps({"exit_code": 1, "stdout": "", "stderr": ""})
    verdicts = [
        guard.observe(
            name="bash",
            args={"command": 'grep -n "{ dx: 0, -1 }" game.js'},
            result_text=out,
            read_only=False,
            tool_call_id=f"c{i}",
            visible=lambda _ref: out,
        )
        for i in range(4)
    ]
    assert verdicts[1].result_text == out  # side effects: never short-circuited
    assert json.loads(verdicts[2].result_text)["exit_code"] == 1
    assert "loop_guard" in json.loads(verdicts[2].result_text) and verdicts[2].notice
    assert verdicts[3].stop


def test_edit_then_check_cycles_are_progress_not_a_loop() -> None:
    guard = LoopGuard()
    ok = json.dumps({"exit_code": 0, "stdout": "", "stderr": ""})
    for i in range(6):
        edit = guard.observe(
            name="edit_file", args={"path": "game.js", "edits": [{"line": i}]},
            result_text=json.dumps({"status": "edited", "n": i}), read_only=False,
        )
        check = guard.observe(
            name="bash", args={"command": "node --check game.js"}, result_text=ok, read_only=False
        )
        assert not edit.stop and not check.stop and not check.notice


def test_same_failure_three_times_stops_the_turn() -> None:
    guard = LoopGuard()
    err = json.dumps({"error": "edit at line 48: old_lines do not match", "path": "tetris.js"})
    args = {"path": "tetris.js", "edits": [{"line": 48, "old_lines": ["x"], "new_lines": ["y"]}]}
    first = guard.observe(name="edit_file", args=args, result_text=err, read_only=False)
    assert first.result_text == err
    # A look at the file in between does not reset it: the call is the same.
    guard.observe(name="read_file", args={"path": "tetris.js"}, result_text="...", read_only=True)
    second = guard.observe(name="edit_file", args=args, result_text=err, read_only=False)
    assert "already failed the same way at step 1" in json.loads(second.result_text)["loop_guard"]
    third = guard.observe(name="edit_file", args=args, result_text=err, read_only=False)
    assert "failed 3 times" in third.stop and "old_lines do not match" in third.stop


def test_different_errors_are_not_a_loop() -> None:
    guard = LoopGuard()
    for i in range(4):
        verdict = guard.observe(
            name="edit_file", args={"path": "a"}, result_text=json.dumps({"error": f"e{i}"}),
            read_only=False,
        )
        assert not verdict.stop


def test_stateful_read_only_tools_are_not_short_circuited() -> None:
    guard, ctx = LoopGuard(), _Context()
    for i in range(2):
        verdict = guard.observe(
            name="mark_step", args={"step": 1}, result_text='{"ok": true}', read_only=True,
            tool_call_id=f"c{i}", visible=ctx,
        )
        ctx.shown[f"c{i}"] = verdict.result_text
    assert verdict.result_text == '{"ok": true}'


def test_call_key_normalizes_arguments() -> None:
    assert call_key("read_file", {"path": "./a.py", "limit": 5}) == call_key(
        "read_file", {"limit": 5, "path": "a.py ", "offset": None}
    )
    assert call_key("read_file", {"path": "a.py"}) != call_key("cat", {"path": "a.py"})


# ── through the agent loop ──────────────────────────────────────────────


def _agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turns: list[list[dict[str, Any]]]):
    agent = AgentCore.from_workspace(tmp_path)
    script = iter(turns)
    requests: list[list[dict[str, Any]]] = []

    def fake_stream(*, model, messages, tool_schemas=None, **_: Any):
        requests.append(json.loads(json.dumps(messages)))
        yield from next(script)
        yield {"type": "done"}

    monkeypatch.setattr(agent.runtime, "chat_stream", fake_stream)
    monkeypatch.setattr(agent.runtime, "loaded_context_length", lambda _m: None)
    monkeypatch.setattr(agent.runtime, "context_window_hint", lambda _m: None)
    return agent, requests


def _rows(agent: AgentCore) -> list[dict[str, Any]]:
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text="fix game.js")])])
    return [stream_event_to_json(e) for e in agent.complete_chat_stream(chat, task="general")]


def test_agent_stops_a_model_that_rereads_the_same_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "game.js").write_text("const a = 1;\n" * 30, encoding="utf-8")
    read = {"type": "tool_call", "name": "read_file",
            "arguments": '{"path": "game.js", "offset": 10, "limit": 5}'}
    agent, requests = _agent(tmp_path, monkeypatch, [[read]] * 5 + [[{"type": "delta", "content": "x"}]])
    rows = _rows(agent)
    results = [r["result"] for r in rows if r["type"] == "tool_result"]
    assert len(results) == 4 and len(requests) == 4
    assert "const a = 1;" in results[0]
    assert json.loads(results[1])["status"] == "unchanged"
    assert "loop_guard" in json.loads(results[2])
    notices = [r["message"] for r in rows if r["type"] == "notice"]
    assert any("repeated 3×" in n for n in notices)
    assert any("Loop guard stopped the turn" in n for n in notices)
    assert rows[-1]["type"] == "done" and rows[-1]["stop_reason"] == "stuck"
    # The latest warning must reach the model. Compaction may archive
    # earlier copies when the toolbox has already used most of its share.
    sent = [m["content"] for m in requests[-1] if m["role"] == "tool"]
    assert sent[-1] == results[2]
    assert sent == [result for result in results[:3] if result in sent]


def test_agent_stops_repeated_unknown_tool_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bogus = {"type": "tool_call", "name": "open_browser", "arguments": "{}"}
    agent, _ = _agent(tmp_path, monkeypatch, [[bogus]] * 4)
    rows = _rows(agent)
    assert len([r for r in rows if r["type"] == "tool_result"]) == 3
    assert rows[-1]["stop_reason"] == "stuck"
