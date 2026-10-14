"""The bench's transcript recorder: retracted stalls, thinking counts, time notes."""

from __future__ import annotations

from typing import Any

from codeagents.bench.agent_run import AttemptRun, MeteredRuntime, TranscriptRecorder, time_note
from codeagents.bench.graders import tool_calls


def _record(rows: list[dict[str, Any]], max_tool_calls: int = 100) -> tuple[TranscriptRecorder, list[dict[str, Any]]]:
    emitted: list[dict[str, Any]] = []
    recorder = TranscriptRecorder(AttemptRun(task="t", model="m"), emitted.append, max_tool_calls=max_tool_calls)
    for row in rows:
        assert recorder.feed(row) is None
    recorder.flush_text()
    return recorder, emitted


def test_a_retracted_stall_does_not_double_the_text() -> None:
    """The loop re-sends a stalled request; the partial reply is taken back
    (else the transcript reads "HelHello")."""
    recorder, emitted = _record(
        [
            {"type": "delta", "content": "Hel"},
            {"type": "retract", "reason": "stalled", "text": "Hel", "thinking": "", "tool_calls": 0},
            {"type": "notice", "level": "warn", "message": "Model stalled ... Retrying once."},
            {"type": "delta", "content": "Hello"},
            {"type": "done", "stop_reason": "completed"},
        ]
    )
    assert recorder.last_text == "Hello"
    assert [r["content"] for r in emitted if r["type"] == "text"] == ["Hello"]
    assert {"type": "retract", "reason": "stalled", "text_chars": 3, "tool_calls": 0} in emitted


def test_a_retract_after_a_flush_trims_the_flushed_text_too() -> None:
    recorder, _ = _record(
        [
            {"type": "delta", "content": "Writing "},
            {"type": "notice", "level": "info", "message": "x"},  # flushes "Writing "
            {"type": "delta", "content": "the file"},
            {"type": "retract", "reason": "stalled", "text": "Writing the file", "tool_calls": 0},
            {"type": "delta", "content": "Done."},
        ]
    )
    assert recorder.last_text == "Done."


def test_a_retract_drops_unfinished_tool_calls() -> None:
    recorder, emitted = _record(
        [
            {"type": "tool_call", "name": "read_file", "arguments": '{"path": "a"}'},
            {"type": "tool_result", "name": "read_file", "result": "{}"},
            {"type": "tool_call", "name": "write_file", "arguments": '{"path": "b"}'},
            {"type": "tool_call", "name": "read_file", "arguments": '{"path": "a"}'},
            {"type": "retract", "reason": "stalled", "text": "", "tool_calls": 2},
            {"type": "tool_call", "name": "write_file", "arguments": '{"path": "b"}'},
            {"type": "tool_result", "name": "write_file", "result": "{}"},
        ]
    )
    result = recorder.result
    assert result.tool_calls == 2 and result.tool_counts == {"read_file": 1, "write_file": 1}
    # The loop grader reads the same transcript and drops the retracted calls.
    assert [name for name, _ in tool_calls(emitted)] == ["read_file", "write_file"]


def test_thinking_is_counted_on_the_usage_row() -> None:
    _, emitted = _record(
        [
            {"type": "thinking", "content": "x" * 900},
            {"type": "delta", "content": "ok"},
            {"type": "context_usage", "prompt_tokens": 10, "completion_tokens": 300},
            {"type": "context_usage", "prompt_tokens": 12, "completion_tokens": 3},
        ]
    )
    usage = [r for r in emitted if r["type"] == "context_usage"]
    assert usage[0]["thinking_chars"] == 900 and "thinking_chars" not in usage[1]


def test_the_tool_budget_stops_the_run() -> None:
    recorder = TranscriptRecorder(AttemptRun(task="t", model="m"), lambda row: None, max_tool_calls=1)
    assert recorder.feed({"type": "tool_call", "name": "ls", "arguments": "{}"}) is None
    assert recorder.feed({"type": "tool_result", "name": "ls", "result": "{}"}) == "tool_limit"


def test_time_note_from_half_the_budget() -> None:
    assert time_note(20 * 60, 45 * 60) is None
    early = time_note(23 * 60, 45 * 60)
    assert early and "23 of 45 minutes" in early and "about 22 left" in early and "simple working version" in early
    late = time_note(37 * 60, 45 * 60)
    assert late and "Finish now" in late


class _Inner:
    def __init__(self) -> None:
        self.kwargs: list[dict[str, Any]] = []

    def chat_stream(self, **kwargs: Any):
        self.kwargs.append(kwargs)
        yield {"type": "delta", "content": "hi"}


def test_metered_runtime_adds_the_note_to_agent_requests_only(monkeypatch) -> None:
    monkeypatch.setattr("codeagents.bench.agent_run.time.monotonic", lambda: 1000.0)
    inner = _Inner()
    metered = MeteredRuntime(inner, budget_s=45 * 60, started=1000.0 - 30 * 60)
    messages = [{"role": "user", "content": "build pacman"}]
    list(metered.chat_stream(model="m", messages=messages, tool_schemas=[{"name": "ls"}]))
    sent = inner.kwargs[0]["messages"]
    assert sent[:-1] == messages and sent[-1]["role"] == "user" and "30 of 45 minutes" in sent[-1]["content"]
    assert messages == [{"role": "user", "content": "build pacman"}]  # the chat itself is untouched
    # A context-summary call (no tools) gets no note.
    list(metered.chat_stream(model="m", messages=messages))
    assert inner.kwargs[1]["messages"] == messages
    assert metered.notes_sent == 1
    # Before half of the budget: nothing.
    early = MeteredRuntime(inner, budget_s=45 * 60, started=1000.0 - 5 * 60)
    list(early.chat_stream(model="m", messages=messages, tool_schemas=[{"name": "ls"}]))
    assert inner.kwargs[2]["messages"] == messages
