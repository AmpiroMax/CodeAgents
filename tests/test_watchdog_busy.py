"""Stall watchdog vs. a busy runtime.

Ollama streams text and thinking token by token but a tool call only once it
is complete, so a long ``write_file`` is minutes of silence. On 2026-10-11..13
the watchdog cancelled such calls twice in a row and ended 8 nightly runs
("Model stalled: no output for 300s (mid-reply)"). :class:`WatchedStream`
keeps waiting while the runtime is busy; :class:`OllamaActivity` tells busy
from hung by the runner processes' CPU time.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from codeagents.core.budget.params import ModelParams
from codeagents.core.config import ModelProfile, ProviderConfig
from codeagents.core.runtime.providers import ollama as ollama_mod
from codeagents.core.runtime.providers.activity import (
    PROBE_ENV,
    OllamaActivity,
    local_ollama_probe,
    parse_cpu_time,
    runner_cpu,
)
from codeagents.core.runtime.providers.base import (
    STALL_TIMEOUT_ENV,
    StreamSilent,
    StreamTimeouts,
    WatchedStream,
)
from codeagents.core.runtime.providers.ollama import OllamaNativeProvider


class _GatedLines:
    """A response that yields ``head``, blocks until ``gate`` is set, then
    yields ``tail``."""

    def __init__(self, head: list[str], tail: list[str], gate: threading.Event) -> None:
        self.head, self.tail, self.gate = head, tail, gate

    def __iter__(self):
        for line in self.head:
            yield (line + "\n").encode()
        self.gate.wait(10)
        for line in self.tail:
            yield (line + "\n").encode()

    def close(self) -> None:
        pass


class _GatedOpener:
    def __init__(self, response: Any, *, open_gate: threading.Event | None = None) -> None:
        self.response = response
        self.open_gate = open_gate

    def open(self, request: Any, timeout: float | None = None) -> Any:
        if self.open_gate is not None:
            self.open_gate.wait(10)
        return self.response


def _watch(opener: Any, *, idle: float = 0.2, first: float = 0.2, **kwargs: Any) -> WatchedStream:
    request = urllib.request.Request("http://127.0.0.1:9/api/chat", data=b"{}")
    return WatchedStream(
        opener,
        request,
        StreamTimeouts(first_byte=first, idle=idle),
        tick=0.05,
        busy_interval=0.1,
        **kwargs,
    )


def _probe(answers: list[bool | None], gate: threading.Event | None = None):
    """busy() that gives ``answers`` in turn; sets ``gate`` (the runtime
    finishes the tool call) once it has given the last one."""
    calls: list[int] = []

    def busy() -> bool | None:
        calls.append(1)
        if gate is not None and len(calls) >= len(answers):
            gate.set()
        return answers[min(len(calls), len(answers)) - 1]

    busy.calls = calls  # type: ignore[attr-defined]
    return busy


# ── WatchedStream ───────────────────────────────────────────────────────


def test_a_silent_tool_call_is_not_a_stall_while_the_runtime_is_busy() -> None:
    gate = threading.Event()
    busy = _probe([True, True, True], gate)
    stream = _watch(_GatedOpener(_GatedLines(["hello"], ['{"tool": 1}', "bye"], gate)), busy=busy, hard_limit=5)
    stream.open()
    lines = list(stream.lines())
    stream.close()
    assert lines == ["hello", '{"tool": 1}', "bye"]
    assert len(busy.calls) >= 2 and stream.waited_busy >= 0.2


def test_silence_is_a_stall_when_the_runtime_is_idle() -> None:
    gate = threading.Event()
    stream = _watch(_GatedOpener(_GatedLines(["hello"], ["late"], gate)), busy=_probe([False]))
    stream.open()
    got = []
    with pytest.raises(StreamSilent) as caught:
        for line in stream.lines():
            got.append(line)
    stream.close()
    gate.set()
    assert got == ["hello"] and not caught.value.before_first_token
    assert 0.2 <= stream.silent_for < 2


def test_without_a_probe_silence_is_a_stall() -> None:
    gate = threading.Event()
    stream = _watch(_GatedOpener(_GatedLines([], ["late"], gate)))
    stream.open()
    with pytest.raises(StreamSilent) as caught:
        list(stream.lines())
    stream.close()
    gate.set()
    assert caught.value.before_first_token


def test_a_busy_runtime_still_stalls_after_the_hard_limit() -> None:
    gate = threading.Event()
    started = time.monotonic()
    stream = _watch(_GatedOpener(_GatedLines(["a"], ["b"], gate)), busy=lambda: True, hard_limit=0.6)
    stream.open()
    with pytest.raises(StreamSilent):
        list(stream.lines())
    stream.close()
    gate.set()
    assert 0.6 <= time.monotonic() - started < 3


def test_a_busy_runtime_may_take_long_for_the_first_byte() -> None:
    """A reply that starts with a tool call: no byte until the call is done."""
    gate = threading.Event()
    response = _GatedLines(["x"], [], threading.Event())
    response.gate.set()
    stream = _watch(_GatedOpener(response, open_gate=gate), busy=_probe([True, True, True], gate), hard_limit=5)
    stream.open()
    assert list(stream.lines()) == ["x"]
    stream.close()


def test_open_passes_on_the_openers_error() -> None:
    class Failing:
        def open(self, request: Any, timeout: float | None = None) -> Any:
            raise urllib.error.URLError("refused")

    stream = _watch(Failing())
    with pytest.raises(urllib.error.URLError):
        stream.open()
    stream.close()


# ── the busy probe ──────────────────────────────────────────────────────


def test_runner_cpu_reads_the_children_of_ollama_serve() -> None:
    ps = (
        "  101     1   8:59.40 /opt/homebrew/opt/ollama/bin/ollama serve\n"
        "  202   101   0:13.16 /opt/homebrew/Cellar/ollama/0.40.2/libexec/ollama runner "
        "--model qwen3.8:27b-mlx --port 53126\n"
        "  203   101   1:02:03 /opt/homebrew/Cellar/ollama/0.40.2/libexec/lib/ollama/llama-server "
        "--model /x/blobs/sha256-ab --port 1\n"
        "  304   999   9:00.00 /usr/bin/python ollama serve-like\n"
    )
    # MLX runners name their model; GGUF llama-servers do not, so all count.
    assert runner_cpu(ps, "qwen3.8:27b-mlx") == {"202": 13.16}
    assert runner_cpu(ps, "gemma4:31b") == {"202": 13.16, "203": 3723.0}
    assert runner_cpu("  1 0 0:01.00 /sbin/launchd\n") == {}
    assert parse_cpu_time("2-01:00:00") == 2 * 86400 + 3600
    assert parse_cpu_time("garbage") is None


def _ps_with(cpu: str) -> str:
    return f"  1 0 1:00.00 /x/ollama serve\n  2 1 {cpu} /x/ollama runner --model m:1b\n"


def _run_seq(outputs: list[str]):
    it = iter(outputs)
    return lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=next(it), stderr="")


def test_activity_probe_compares_two_looks() -> None:
    # Measured on an M3 Max: decoding 0.2–8 CPU-s per second, idle < 0.03.
    clock = iter([0.0, 1.5, 10.0, 11.5])
    busy = OllamaActivity(
        "m:1b", run=_run_seq([_ps_with("0:10.00"), _ps_with("0:10.90")]),
        clock=lambda: next(clock), sleep=lambda s: None,
    )
    assert busy() is True
    idle = OllamaActivity(
        "m:1b", run=_run_seq([_ps_with("0:10.00"), _ps_with("0:10.01")]),
        clock=lambda: next(clock), sleep=lambda s: None,
    )
    assert idle() is False
    nothing = OllamaActivity("m:1b", run=_run_seq(["  1 0 0:01.00 /sbin/launchd\n"]), sleep=lambda s: None)
    assert nothing() is None


def test_the_probe_is_only_for_a_local_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PROBE_ENV, "1")
    assert local_ollama_probe("http://10.0.0.5:11434", "m") is None
    if sys.platform == "darwin":
        assert local_ollama_probe("http://localhost:11434", "m") is not None
    monkeypatch.setenv(PROBE_ENV, "0")
    assert local_ollama_probe("http://localhost:11434", "m") is None


# ── the native Ollama provider over a real socket ───────────────────────


def _serve(lines: list[str], pause: float) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            self.wfile.write((lines[0] + "\n").encode())
            self.wfile.flush()
            time.sleep(pause)
            try:
                for line in lines[1:]:
                    self.wfile.write((line + "\n").encode())
                self.wfile.flush()
            except OSError:
                pass  # the client hung up

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


_TOOL_TURN = [
    '{"message":{"role":"assistant","content":"Writing the report."},"done":false}',
    '{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"write_file",'
    '"arguments":{"path":"report.md","content":"# R"}}}]},"done":false}',
    '{"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop",'
    '"prompt_eval_count":10,"eval_count":900}',
]


@pytest.fixture
def fixed_params(monkeypatch: pytest.MonkeyPatch) -> None:
    params = ModelParams(num_ctx=8192)
    monkeypatch.setattr(ollama_mod, "load_params", lambda *_a, **_k: params)


def _profile() -> ModelProfile:
    return ModelProfile(key="m", name="m:1b", role="general", context_tokens=8192, temperature=0.2)


@pytest.mark.parametrize("busy", [True, False])
def test_native_stream_and_a_silent_tool_call(
    fixed_params: None, monkeypatch: pytest.MonkeyPatch, busy: bool
) -> None:
    monkeypatch.setenv(STALL_TIMEOUT_ENV, "0.3")
    server = _serve(_TOOL_TURN, pause=1.0)
    probes: list[int] = []

    def probe() -> bool:
        probes.append(1)
        return busy

    try:
        provider = OllamaNativeProvider(
            ProviderConfig(id="p", kind="ollama", base_url=f"http://127.0.0.1:{server.server_address[1]}")
        )
        monkeypatch.setattr(provider, "_activity_probe", lambda _name: probe)
        events = list(provider.chat_stream(model=_profile(), messages=[{"role": "user", "content": "x"}]))
    finally:
        server.shutdown()
        server.server_close()
    assert probes
    errors = [e for e in events if e["type"] == "error"]
    if busy:
        assert not errors
        call = next(e for e in events if e["type"] == "tool_call")
        assert call["name"] == "write_file" and "report.md" in call["arguments"]
        notice = next(e for e in events if e["type"] == "notice")
        assert "was not a stall" in notice["message"]
    else:
        assert errors[0]["stalled"] is True and "mid-reply" in errors[0]["message"]
        assert not [e for e in events if e["type"] == "tool_call"]
