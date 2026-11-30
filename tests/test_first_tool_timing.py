import threading
from types import SimpleNamespace

import pytest
from sessions_fakes import FakeFactory, collect, make_manager

from codeagents.core.conversation.context_request import RequestContext
from codeagents.core.loop import model_call
from codeagents.core.loop.state import RunState, TurnOutput
from codeagents.core.stream_events import stream_event_to_json
from codeagents.observability.inference_progress import publish_inference_progress
from codeagents.stores import chat as chat_store_module


@pytest.mark.parametrize(("early_event", "expected", "event_only"), [
    ({"type": "tool_call_start"}, 57.125, False),
    ({"type": "tool_call_delta", "delta": ""}, 91.25, False),
    ({"type": "tool_call_start", "_whole_tool_call": True}, 57.125, True),
    ({"type": "tool_call", "name": "read_file", "arguments": "{}"}, 57.125, True),
    (None, None, False),
])
def test_first_tool_time_uses_observation_and_request_start(monkeypatch, early_event, expected, event_only):
    now = 1000.0
    request_count = 0
    clock = SimpleNamespace(monotonic=lambda: now, time_ns=lambda: int(now * 1e9))
    monkeypatch.setattr(model_call, "time", clock)
    monkeypatch.setattr(model_call, "TurnOutput", lambda: TurnOutput(request_started_at=now))

    def stream(**kwargs):
        nonlocal now, request_count
        start = now
        request_count += 1
        scripted = [(1, {"type": "thinking", "content": "Thinking"})]
        if request_count == 1 and early_event is not None:
            scripted.extend([
                (57.125, early_event),
                (91.25, {"type": "tool_call_delta", "delta": '{ "path": "'}),
                (117, {"type": "tool_call", "name": "read_file", "arguments": "{}"}),
            ])
        scripted.extend([
            (125, {"type": "delta", "content": "Visible reply"}),
            (126, {"type": "context_usage", "runtime_context_window": None}),
        ])
        for seconds, event in scripted:
            now = start + seconds
            yield event

    agent = SimpleNamespace(
        _context=RequestContext(),
        runtime=SimpleNamespace(chat_stream=stream),
        _request_messages=lambda messages: messages, _turn_limits=dict,
        _last_context_window=4096, _last_estimate=800,
        token_budget=SimpleNamespace(_count_tokens=len), _speed_drop_notice=lambda *_: None,
    )
    state = RunState(agent=agent, model="fake", model_name="fake", mode="agent",
                     messages=[], allowed_tool_names=set(), tool_schemas=None)
    token = publish_inference_progress.set(True)
    try:
        first = model_call.stream_turn(state)
        assert next(first).phase == "waiting"
        now += 20  # The consumer pauses before the runtime request starts.
        rows = [stream_event_to_json(event) for event in first]
        next_rows = [stream_event_to_json(event) for event in model_call.stream_turn(state)]
    finally:
        publish_inference_progress.reset(token)
    usage, = [row for row in rows if row["type"] == "context_usage"]
    assert usage.get("first_tool_seconds") == expected
    assert usage.get("first_tool_event_only", False) is event_only
    assert usage["first_token_seconds"] < (expected or usage["first_text_seconds"])
    assert usage["first_text_seconds"] > (expected or 0)
    assert all("first_tool_seconds" not in row and "first_tool_event_only" not in row for row in next_rows)
    if expected is not None:
        first_timing = next(i for i, row in enumerate(rows) if "first_tool_seconds" in row)
        assert rows[first_timing]["type"] == "inference_progress"
        assert rows[first_timing + 1]["type"] in ("tool_call_start", "tool_call_delta", "tool_call")
        assert all(row["first_tool_seconds"] == expected for row in rows if "first_tool_seconds" in row)
    else:
        assert all("first_tool_seconds" not in row and "first_tool_event_only" not in row for row in rows)


@pytest.mark.parametrize("ending", ["provider-usage", "no-usage", "cancelled", "next-request"])
def test_first_tool_time_survives_history_and_usage_replacement(tmp_path, monkeypatch, ending):
    monkeypatch.setattr(chat_store_module, "_register_global", lambda **_: None)
    waiting = threading.Event()
    release = threading.Event()
    base = {
        "type": "inference_progress", "model": "fake", "context_window": 4096,
        "estimated_prompt_tokens": 800, "request_started_epoch_ms": 1000,
    }
    timing = {"first_tool_seconds": 72.321, "first_tool_event_only": True}

    def script(agent, chat, task):
        yield {**base, "phase": "waiting"}
        yield {**base, "phase": "decoding", **timing}
        yield {**base, "phase": "decoding", "estimated_output_tokens": 200, **timing}
        waiting.set()
        assert release.wait(5)
        if ending == "provider-usage":
            yield {"type": "context_usage", "prompt_tokens": 789, **timing}
        elif ending == "next-request":
            yield {**base, "phase": "waiting"}
            yield {"type": "context_usage", "prompt_tokens": 828}
        yield {"type": "done", "model": "fake"}

    manager = make_manager(tmp_path, FakeFactory(script))
    chat = manager.chat_store.create()
    try:
        manager.start_run(chat.id, text="Synthetic request")
        assert waiting.wait(5)
        running = manager.chat_store.load(chat.id).meta["inference_history"]["usage"]
        assert len(running) == 1
        assert all(running[0]["usage"][key] == value for key, value in timing.items())
        if ending == "cancelled":
            assert manager.cancel(chat.id)
        release.set()
        assert manager.wait_idle(chat.id)
        events = collect(manager, chat.id)
        meta = manager.chat_store.load(chat.id).meta
        rows = meta["inference_history"]["usage"]
        assert len(rows) == (2 if ending == "next-request" else 1)
        assert all(rows[0]["usage"][key] == value for key, value in timing.items())
        assert meta["last_run"]["usage"] == rows[-1]["usage"]
        usage_events = [row for row in events if row["type"] == "context_usage"]
        if ending == "provider-usage":
            assert rows[0]["usage"]["prompt_tokens"] == 789
            assert "estimated" not in rows[0]["usage"]
        elif ending == "no-usage":
            assert not usage_events
            assert rows[0]["usage"]["estimated"] is True
        elif ending == "cancelled":
            assert usage_events[0]["estimated"] is True
            assert usage_events[0]["first_tool_seconds"] == timing["first_tool_seconds"]
        else:
            assert all(key not in rows[-1]["usage"] for key in timing)
    finally:
        release.set()
        manager.shutdown()
