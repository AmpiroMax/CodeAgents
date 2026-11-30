"""Stall watchdog: silent model requests are cancelled, retried once, then the run stops."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import CancelledError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.budget.params import ModelParams
from codeagents.core.config import ModelProfile, ProviderConfig
from codeagents.core.orchestrator import AgentCore
from codeagents.core.runtime.providers import ollama as ollama_mod
from codeagents.core.runtime.providers import openai_compat as openai_mod
from codeagents.core.runtime.providers.base import STALL_TIMEOUT_ENV, stream_cancelled, stream_timeouts
from codeagents.core.runtime.providers.ollama import OllamaNativeProvider
from codeagents.core.runtime.providers.openai_compat import OpenAICompatProvider
from codeagents.core.schemas import Chat, TextContent, UserMessage
from codeagents.core.stream_events import stream_event_to_json


# ── a runtime that goes quiet ───────────────────────────────────────────


class _SilentServer:
    """Local HTTP server: optionally one line, then silence until released."""

    def __init__(self, *, first_line: str | None, delay_headers: bool = False) -> None:
        release = threading.Event()
        self.release = release
        self.received_at: float | None = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                outer.received_at = time.monotonic()
                if delay_headers:
                    release.wait(5)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                if first_line is not None:
                    self.wfile.write((first_line + "\n").encode())
                    self.wfile.flush()
                release.wait(5)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fixed_params(monkeypatch: pytest.MonkeyPatch) -> None:
    params = ModelParams(num_ctx=8192)
    for mod in (ollama_mod, openai_mod):
        monkeypatch.setattr(mod, "load_params", lambda *_a, **_k: params)


def _profile() -> ModelProfile:
    return ModelProfile(key="m", name="m:1b", role="general", context_tokens=8192, temperature=0.2)


def test_stream_timeouts_allow_for_prefill_and_respect_the_total() -> None:
    cfg = ProviderConfig(id="p", stall_timeout=300, timeout=1800)
    small = stream_timeouts(cfg, b"x" * 400)  # ~100 prompt tokens
    assert small.idle == 300 and 300 < small.first_byte < 302
    # 32k-token prompt: up to ~5 more minutes before the first byte.
    big = stream_timeouts(cfg, b"x" * 4 * 32768)
    assert big.first_byte == pytest.approx(300 + 327.68)
    assert stream_timeouts(cfg, b"x" * 10**8).first_byte == 1800
    off = stream_timeouts(ProviderConfig(id="p", stall_timeout=0, timeout=1800))
    assert off.idle is None and off.first_byte == 1800


def test_env_overrides_the_configured_stall_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(STALL_TIMEOUT_ENV, "12")
    assert stream_timeouts(ProviderConfig(id="p", stall_timeout=300)).idle == 12


def test_native_stream_that_goes_silent_mid_reply_is_cancelled(
    fixed_params: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(STALL_TIMEOUT_ENV, "0.3")
    server = _SilentServer(
        first_line='{"message":{"role":"assistant","content":"Hel"},"done":false}'
    )
    try:
        provider = OllamaNativeProvider(ProviderConfig(id="p", kind="ollama", base_url=server.url))
        started = time.monotonic()
        events = list(provider.chat_stream(model=_profile(), messages=[{"role": "user", "content": "x"}]))
        elapsed = time.monotonic() - started
    finally:
        server.close()
    assert events[0] == {"type": "delta", "content": "Hel"}
    stall = next(e for e in events if e["type"] == "error")
    assert stall["stalled"] is True and "mid-reply" in stall["message"]
    assert events[-1] == {"type": "done"}
    assert elapsed < 4  # the 5 s silence was cut short


def test_openai_stream_that_never_answers_is_cancelled(
    fixed_params: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(STALL_TIMEOUT_ENV, "0.3")
    server = _SilentServer(first_line=None, delay_headers=True)
    try:
        provider = OpenAICompatProvider(
            ProviderConfig(id="p", base_url=f"{server.url}/v1", quirks={"server": "generic"})
        )
        events = list(provider.chat_stream(model=_profile(), messages=[{"role": "user", "content": "x"}]))
    finally:
        server.close()
    assert events[0]["type"] == "error" and events[0]["stalled"] is True
    assert "before the first token" in events[0]["message"]


@pytest.mark.parametrize("delay_headers", [True, False])
def test_user_interrupt_wakes_a_silent_provider(fixed_params: None, delay_headers: bool) -> None:
    server = _SilentServer(first_line=None, delay_headers=delay_headers)
    # Interrupt during the silent wait even when headers arrive immediately.
    def should_stop() -> bool:
        return server.received_at is not None and time.monotonic() >= server.received_at + 0.03

    token = stream_cancelled.set(should_stop)
    try:
        provider = OpenAICompatProvider(
            ProviderConfig(id="p", base_url=f"{server.url}/v1", quirks={"server": "generic"})
        )
        with pytest.raises(CancelledError):
            list(provider.chat_stream(model=_profile(), messages=[{"role": "user", "content": "x"}]))
        assert server.received_at is not None
        assert time.monotonic() - (server.received_at + 0.03) < 0.5
    finally:
        stream_cancelled.reset(token)
        server.close()


class _Lines:
    """Stand-in for an urllib streaming response (no socket: timeouts no-op)."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = [(line + "\n").encode() for line in lines]

    def __iter__(self):
        return iter(self._lines)

    def read(self) -> bytes:
        return b'{"models": []}'

    def close(self) -> None:
        pass

    def __enter__(self) -> "_Lines":
        return self

    def __exit__(self, *_: Any) -> bool:
        return False


class _Opener:
    def __init__(self, lines: list[str]) -> None:
        self.lines = lines

    def open(self, request: Any, timeout: float | None = None) -> _Lines:
        return _Lines(self.lines if request.full_url.endswith("/api/chat") else [])


def test_native_usage_reports_generation_speed(fixed_params: None) -> None:
    provider = OllamaNativeProvider(ProviderConfig(id="p", kind="ollama", base_url="http://127.0.0.1:9"))
    provider.opener = _Opener(
        [
            '{"message":{"role":"assistant","content":"hi"},"done":false}',
            '{"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop",'
            '"prompt_eval_count":2000,"prompt_eval_duration":4000000000,'
            '"eval_count":150,"eval_duration":10000000000}',
        ]
    )
    usage = next(
        e for e in provider.chat_stream(model=_profile(), messages=[]) if e["type"] == "context_usage"
    )
    assert usage["tokens_per_second"] == 15.0
    assert usage["prompt_tokens_per_second"] == 500.0


# ── the agent loop ──────────────────────────────────────────────────────


def _agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turns: list[list[dict[str, Any]]]):
    agent = AgentCore.from_workspace(tmp_path)
    agent.policy.allow_workspace_write = True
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


def _run(agent: AgentCore, text: str = "hi") -> list[dict[str, Any]]:
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text=text)])])
    return [stream_event_to_json(e) for e in agent.complete_chat_stream(chat, task="general")]


STALL = {"type": "error", "stalled": True, "message": "Model stalled: no output for 300s (mid-reply); request cancelled."}


def test_a_stalled_request_is_retried_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, requests = _agent(
        tmp_path, monkeypatch, [[STALL], [{"type": "delta", "content": "Hello"}]]
    )
    rows = _run(agent)
    assert len(requests) == 2 and requests[0] == requests[1]  # same request again
    assert not [r for r in rows if r["type"] == "error"]  # a retry is not an error
    notice = next(r for r in rows if r["type"] == "notice" and "stalled" in r["message"])
    assert notice["level"] == "warn" and "Retrying once" in notice["message"]
    assert rows[-1] == {"type": "done", "model": rows[0]["model"], "stop_reason": "completed"}


def test_a_second_silence_in_a_row_ends_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, requests = _agent(tmp_path, monkeypatch, [[STALL], [STALL], [{"type": "delta", "content": "x"}]])
    rows = _run(agent)
    assert len(requests) == 2
    final = [r for r in rows if r["type"] == "notice"][-1]
    assert final["level"] == "error" and "stalled twice in a row" in final["message"]
    assert rows[-1]["type"] == "done" and rows[-1]["stop_reason"] == "stalled"


def test_stall_counter_resets_after_a_good_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    read = {"type": "tool_call", "name": "read_file", "arguments": '{"path": "a.txt"}'}
    agent, requests = _agent(
        tmp_path,
        monkeypatch,
        [[STALL], [read], [STALL], [{"type": "delta", "content": "done"}]],
    )
    rows = _run(agent)
    assert len(requests) == 4
    assert rows[-1]["stop_reason"] == "completed"


def test_a_stall_after_complete_tool_calls_keeps_the_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    read = {"type": "tool_call", "name": "read_file", "arguments": '{"path": "a.txt"}'}
    agent, requests = _agent(tmp_path, monkeypatch, [[read, STALL], [{"type": "delta", "content": "ok"}]])
    rows = _run(agent)
    assert [r["name"] for r in rows if r["type"] == "tool_result"] == ["read_file"]
    assert rows[-1]["stop_reason"] == "completed"


def test_progress_notices_are_relayed_each_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A busy silence's "still writing… 5:00" can repeat word for word in a
    later request; unlike other runtime notices it is not deduplicated."""
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    progress = {
        "type": "notice",
        "level": "info",
        "message": "Модель пишет большой вызов инструмента… 5:00",
        "progress": True,
    }
    plain = {"type": "notice", "level": "info", "message": "Said once per run."}
    read = {"type": "tool_call", "name": "read_file", "arguments": '{"path": "a.txt"}'}
    agent, requests = _agent(
        tmp_path, monkeypatch, [[progress, plain, read], [progress, plain, {"type": "delta", "content": "ok"}]]
    )
    rows = _run(agent)
    messages = [r["message"] for r in rows if r["type"] == "notice"]
    assert len(requests) == 2
    assert messages.count(progress["message"]) == 2 and messages.count(plain["message"]) == 1
    assert rows[-1]["stop_reason"] == "completed"


def test_runs_that_stall_end_with_error_status(tmp_path: Path) -> None:
    from sessions_fakes import FakeFactory
    from test_sessions_http import Harness
    from codeagents.core.stream_events import StreamDoneEvent

    def stalled(agent, chat, task):
        yield StreamDoneEvent(model="fake-model", stop_reason="stalled")

    api = Harness(tmp_path, FakeFactory(stalled))
    try:
        chat = api.store.create(title="Stalled run fixture")
        assert api.request("POST", f"/chats/{chat.id}/messages", {"text": "Test"})[0] == 202
        assert api.runs.wait_idle(chat.id)
        end = next(event for event in api.events(chat.id) if event["type"] == "run_end")
        last = api.store.load(chat.id).meta["last_run"]
        assert end["status"] == last["status"] == "error"
        assert last["stop_reason"] == "stalled"
    finally:
        api.close()


# ── tokens per second ───────────────────────────────────────────────────


def _usage(tps: float | None = None, completion: int = 100) -> dict[str, Any]:
    row: dict[str, Any] = {
        "type": "context_usage", "prompt_tokens": 1000, "completion_tokens": completion,
        "total_tokens": 1000 + completion, "context_window": 32768,
    }
    if tps is not None:
        row["tokens_per_second"] = tps
    return row


def test_usage_events_carry_the_turn_speed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, _ = _agent(
        tmp_path,
        monkeypatch,
        [
            [{"type": "delta", "content": "a"}, _usage(14.2)],
            [{"type": "delta", "content": "b"}, _usage(None)],
        ],
    )
    usage = next(r for r in _run(agent) if r["type"] == "context_usage")
    assert usage["tokens_per_second"] == 14.2
    # Without a runtime figure, it is timed from the first token.
    usage = next(r for r in _run(agent) if r["type"] == "context_usage")
    assert usage["tokens_per_second"] > 0


def test_a_sharp_slowdown_is_reported_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    turns = [[{"type": "delta", "content": "x"}, _usage(15.0)] for _ in range(3)]
    turns.append([{"type": "delta", "content": "x"}, _usage(4.0)])
    agent, _ = _agent(tmp_path, monkeypatch, turns)
    for _ in range(3):
        rows = _run(agent)
        assert not [r for r in rows if r["type"] == "notice" and "slowed" in r["message"]]
    rows = _run(agent)
    slow = [r for r in rows if r["type"] == "notice" and "slowed" in r["message"]]
    assert len(slow) == 1 and "4.0 tok/s" in slow[0]["message"] and "~15 tok/s" in slow[0]["message"]
