"""Stall watchdog vs. a busy runtime.

Ollama streams text and thinking token by token but a tool call only once it
is complete, so a long ``write_file`` is minutes of silence. On 2026-10-11..13
the watchdog cancelled such calls twice in a row and ended 8 nightly runs
("Model stalled: no output for 300s (mid-reply)"). :class:`WatchedStream`
keeps waiting while the runtime is busy; :class:`OllamaActivity` tells busy
from hung by the runner processes' CPU time.
"""

from __future__ import annotations

import itertools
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
    UNATTRIBUTED_LIMIT,
    OllamaActivity,
    local_ollama_probe,
    model_key,
    model_keys,
    parse_cpu_time,
    runner_cpu,
    runner_processes,
)
from codeagents.core.runtime.providers.base import (
    STALL_TIMEOUT_ENV,
    StreamSilent,
    StreamTimeouts,
    WatchedStream,
    stall_event,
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


class _Vouching:
    """Always busy, but its answers cover ``limit`` seconds of silence (an
    OllamaActivity that could not find the model's runner)."""

    def __init__(self, limit: float | None) -> None:
        self.limit = limit

    def __call__(self) -> bool:
        return True


def test_a_probes_own_limit_caps_the_wait() -> None:
    gate = threading.Event()
    started = time.monotonic()
    stream = _watch(_GatedOpener(_GatedLines(["a"], ["b"], gate)), busy=_Vouching(0.6), hard_limit=5)
    stream.open()
    with pytest.raises(StreamSilent) as caught:
        list(stream.lines())
    stream.close()
    gate.set()
    assert 0.6 <= time.monotonic() - started < 2
    assert caught.value.capped == stream.capped == 0.6
    message = stall_event(600, before_first_token=False, capped=UNATTRIBUTED_LIMIT)["message"]
    assert "could not be told apart" in message and "capped at 10:00" in message
    assert "capped" not in stall_event(300, before_first_token=False)["message"]


def test_a_probe_without_its_own_limit_gets_the_hard_limit() -> None:
    gate = threading.Event()
    stream = _watch(_GatedOpener(_GatedLines(["a"], ["b"], gate)), busy=_Vouching(None), hard_limit=0.6)
    stream.open()
    with pytest.raises(StreamSilent) as caught:
        list(stream.lines())
    stream.close()
    gate.set()
    assert caught.value.capped is None


class _Segments:
    """A response of line groups; group i+1 waits for ``gates[i]``."""

    def __init__(self, groups: list[list[str]], gates: list[threading.Event]) -> None:
        self.groups, self.gates = groups, gates

    def __iter__(self):
        for i, group in enumerate(self.groups):
            if i:
                self.gates[i - 1].wait(10)
            for line in group:
                yield (line + "\n").encode()

    def close(self) -> None:
        pass


def test_progress_notices_come_at_most_once_per_interval_and_stop_with_bytes() -> None:
    gates = [threading.Event(), threading.Event()]
    every = 0.6
    stream = _watch(
        _GatedOpener(_Segments([["a"], ["b"], ["c"]], gates)),
        busy=lambda: True,
        hard_limit=10,
        progress_every=every,
    )
    stream.open()
    got: list[Any] = []
    stamps: list[float] = []
    for item in stream.lines():
        got.append(item)
        if isinstance(item, dict):
            stamps.append(time.monotonic())
            # First silence: bytes right after its first notice. The second
            # silence passes its limit (0.2 s) well before a minute (0.6 s)
            # since that notice, so its first notice waits for the minute.
            gates[len(stamps) - 1].set() if len(stamps) <= 2 else None
    stream.close()
    notices = [x for x in got if isinstance(x, dict)]
    assert [x for x in got if isinstance(x, str)] == ["a", "b", "c"]
    assert [x if isinstance(x, str) else "N" for x in got] == ["a", "N", "b", "N", "c"]
    assert stamps[1] - stamps[0] >= every - 0.05
    first = notices[0]
    assert first["type"] == "notice" and first["level"] == "info" and first["progress"] is True
    assert first["message"] == "Модель пишет большой вызов инструмента… 0:00"


def test_progress_notices_say_when_the_wait_is_capped() -> None:
    gate = threading.Event()
    stream = _watch(
        _GatedOpener(_GatedLines(["a"], ["b"], gate)), busy=_Vouching(600), hard_limit=1800, progress_every=60
    )
    stream.open()
    lines = stream.lines()
    assert next(lines) == "a"
    notice = next(lines)
    gate.set()
    assert next(lines) == "b"
    stream.close()
    assert "процесс этой модели не опознан, ждём не дольше 10:00" in notice["message"]


def test_opening_yields_progress_until_the_headers_arrive() -> None:
    gate = threading.Event()
    response = _GatedLines(["x"], [], threading.Event())
    response.gate.set()
    stream = _watch(
        _GatedOpener(response, open_gate=gate), busy=lambda: True, hard_limit=5, progress_every=0.2
    )
    notices: list[dict[str, Any]] = []
    opening = stream.opening()
    while True:
        try:
            notices.append(next(opening))
        except StopIteration as stop:
            opened = stop.value
            break
        if len(notices) == 2:
            gate.set()
    assert opened is response and len(notices) == 2
    assert notices[0]["message"].startswith("Модель работает без вывода")
    assert list(stream.lines()) == ["x"]
    stream.close()


# ── the busy probe ──────────────────────────────────────────────────────


# Process tables as ``ps -axo pid=,ppid=,time=,command=`` prints them on
# Ollama 0.40.2: a GGUF model runs in llama-server with its weights blob, an
# MLX model in ``ollama runner`` with its name.
_GEMMA_BLOB = "3bf4a7778de8cbf7d110fe7ed915c739368fbe35af643707fb876595ddf037e5"
_GEMMA_MMPROJ = "490a719980a3fd6e1b4f1b3e67d539a4486268d5ee40abe49e8e0b8b74fb527b"
_EMBED_BLOB = "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"
_BLOBS = "/Users/me/.ollama/models/blobs"
_GEMMA_SHOW = {
    "modelfile": (
        '# Modelfile generated by "ollama show"\n'
        f"FROM {_BLOBS}/sha256-{_GEMMA_BLOB}\n"
        f"FROM {_BLOBS}/sha256-{_GEMMA_MMPROJ}\n"
        "TEMPLATE {{ .Prompt }}\n"
    )
}
_MLX_SHOW = {"modelfile": "# Modelfile\nFROM qwen3.8:27b-mlx\n"}


def _table(gemma: str = "0:01.00", embed: str = "0:01.00", mlx: str = "0:01.00") -> str:
    return (
        "  101     1   8:59.40 /opt/homebrew/opt/ollama/bin/ollama serve\n"
        f"  201   101   {embed} /opt/homebrew/Cellar/ollama/0.40.2/libexec/lib/ollama/llama-server "
        f"--model {_BLOBS}/sha256-{_EMBED_BLOB} --port 49829 --host 127.0.0.1 --embedding -c 32768\n"
        f"  202   101   {mlx} /opt/homebrew/Cellar/ollama/0.40.2/libexec/ollama runner "
        "--model qwen3.8:27b-mlx --port 51121\n"
        f"  203   101   {gemma} /opt/homebrew/Cellar/ollama/0.40.2/libexec/lib/ollama/llama-server "
        f"--model {_BLOBS}/sha256-{_GEMMA_BLOB} --mmproj {_BLOBS}/sha256-{_GEMMA_MMPROJ} --port 1\n"
        "  304   999   9:00.00 /usr/bin/python ollama serve-like\n"
    )


def test_runner_processes_are_the_children_of_ollama_serve() -> None:
    runners = runner_processes(_table(embed="1:02:03"))
    assert [(r.pid, r.cpu, r.model) for r in runners] == [
        ("201", 3723.0, f"sha256-{_EMBED_BLOB}"),
        ("202", 1.0, "qwen3.8:27b-mlx"),
        ("203", 1.0, f"sha256-{_GEMMA_BLOB}"),
    ]
    assert runner_processes("  1 0 0:01.00 /sbin/launchd\n") == []
    assert parse_cpu_time("2-01:00:00") == 2 * 86400 + 3600
    assert parse_cpu_time("garbage") is None


def test_model_keys_name_the_blob_or_the_model() -> None:
    assert model_key(f"{_BLOBS}/sha256-{_GEMMA_BLOB}") == f"sha256-{_GEMMA_BLOB}"
    assert model_key("registry.ollama.ai/library/gemma4") == "gemma4:latest"
    assert model_key("hf.co/org/repo:Q4_K_M") == "hf.co/org/repo:Q4_K_M"
    assert model_keys("gemma4:31b", _GEMMA_SHOW) == {
        "gemma4:31b", f"sha256-{_GEMMA_BLOB}", f"sha256-{_GEMMA_MMPROJ}"
    }
    assert model_keys("qwen3.8:27b-mlx", _MLX_SHOW) == {"qwen3.8:27b-mlx"}
    assert model_keys("gemma4:31b", None) == {"gemma4:31b"}


def test_runner_cpu_counts_only_the_requested_models_runner() -> None:
    table = _table()
    gemma = model_keys("gemma4:31b", _GEMMA_SHOW)
    assert runner_cpu(table, gemma) == ({"203": 1.0}, True)
    assert runner_cpu(table, frozenset({"qwen3.8:27b-mlx"})) == ({"202": 1.0}, True)
    # "qwen3.8:27b" is not "qwen3.8:27b-mlx": no prefix matches.
    assert runner_cpu(table, frozenset({"qwen3.8:27b"})) == (
        {"201": 1.0, "202": 1.0, "203": 1.0},
        False,
    )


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


def _busy_runner(which: str):
    """``ps`` whose ``which`` runner (gemma, embed, mlx) gains 2 CPU-s per
    look while the others sit idle."""
    looks = itertools.count()

    def run(*a: Any, **k: Any) -> subprocess.CompletedProcess:
        cpu = f"0:{10 + 2 * next(looks):05.2f}"
        return subprocess.CompletedProcess(a, 0, stdout=_table(**{which: cpu}), stderr="")

    return run


def _activity(model: str, show: dict[str, Any] | None, run: Any, **kwargs: Any) -> OllamaActivity:
    ticks = itertools.count()  # one wall second between looks
    return OllamaActivity(
        model, show=lambda: show, run=run, clock=lambda: float(next(ticks)), sleep=lambda s: None, **kwargs
    )


def test_attribution_hit_counts_only_the_models_runner() -> None:
    """The embedding model indexing the workspace no longer keeps a hung
    gemma4 request alive: only gemma4's llama-server counts."""
    probe = _activity("gemma4:31b", _GEMMA_SHOW, _busy_runner("embed"))
    assert probe() is False
    assert probe.attributed is True and probe.pids == ("203",) and probe.limit is None
    probe = _activity("gemma4:31b", _GEMMA_SHOW, _busy_runner("gemma"))
    assert probe() is True and probe.attributed and probe.pids == ("203",)
    # MLX: the runner names the model; another model's busy runner is not it.
    probe = _activity("qwen3.8:27b-mlx", _MLX_SHOW, _busy_runner("gemma"))
    assert probe() is False and probe.pids == ("202",)
    probe = _activity("qwen3.8:27b-mlx", None, _busy_runner("mlx"))
    assert probe() is True and probe.attributed and probe.limit is None


def test_attribution_miss_counts_every_runner_with_a_lower_limit() -> None:
    # /api/show failed, so gemma4's blob is unknown: any busy runner counts,
    # as before, but its answer covers 10 minutes of silence at most.
    probe = _activity("gemma4:31b", None, _busy_runner("embed"))
    assert probe() is True
    assert probe.attributed is False and probe.pids == ("201", "202", "203")
    assert probe.limit == UNATTRIBUTED_LIMIT == 600
    # A model with no runner yet (still queued behind another model).
    probe = _activity("qwen3.5:2b", None, _busy_runner("gemma"))
    assert probe() is True and probe.attributed is False


def test_the_probe_is_only_for_a_local_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PROBE_ENV, "1")
    assert local_ollama_probe("http://10.0.0.5:11434", "m") is None
    if sys.platform == "darwin":
        assert local_ollama_probe("http://localhost:11434", "m") is not None
    monkeypatch.setenv(PROBE_ENV, "0")
    assert local_ollama_probe("http://localhost:11434", "m") is None


# ── the native Ollama provider over a real socket ───────────────────────


def _serve(lines: list[str], pause: float | threading.Event) -> ThreadingHTTPServer:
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
            if isinstance(pause, threading.Event):
                if self.path == "/api/chat":
                    pause.wait(10)
            else:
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
    # The provider summarizes a busy wait of at least one second. Release
    # the tool call after the consumer observes that silence on its own clock.
    monkeypatch.setenv(STALL_TIMEOUT_ENV, "1" if busy else "0.3")
    release = threading.Event()
    server = _serve(_TOOL_TURN, pause=release)
    probes: list[int] = []

    def probe() -> bool:
        probes.append(1)
        return busy

    try:
        provider = OllamaNativeProvider(
            ProviderConfig(id="p", kind="ollama", base_url=f"http://127.0.0.1:{server.server_address[1]}")
        )
        monkeypatch.setattr(provider, "_activity_probe", lambda _name: probe)
        events = []
        for event in provider.chat_stream(model=_profile(), messages=[{"role": "user", "content": "x"}]):
            events.append(event)
            if event.get("progress"):
                release.set()
    finally:
        release.set()
        server.shutdown()
        server.server_close()
    assert probes
    errors = [e for e in events if e["type"] == "error"]
    if busy:
        assert not errors
        call = next(e for e in events if e["type"] == "tool_call")
        assert call["name"] == "write_file" and "report.md" in call["arguments"]
        notices = [e for e in events if e["type"] == "notice"]
        # One progress notice while it waited (the next is a minute away),
        # before the tool call; then the summary.
        assert [n.get("progress", False) for n in notices] == [True, False]
        assert events.index(notices[0]) < events.index(call) < events.index(notices[1])
        assert "was not a stall" in notices[1]["message"]
    else:
        assert errors[0]["stalled"] is True and "mid-reply" in errors[0]["message"]
        assert not [e for e in events if e["type"] == "tool_call"]
        assert not [e for e in events if e["type"] == "notice"]


def test_stopping_during_a_progress_notice_closes_the_request(
    fixed_params: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run cancelled while the provider waits for the headers (a reply
    that starts with a long tool call) must hang up, so Ollama stops."""
    monkeypatch.setenv(STALL_TIMEOUT_ENV, "0.3")
    closed: list[int] = []
    real_close = WatchedStream.close

    def close(self: WatchedStream) -> None:
        closed.append(1)
        real_close(self)

    monkeypatch.setattr(WatchedStream, "close", close)
    headers = threading.Event()
    provider = OllamaNativeProvider(ProviderConfig(id="p", kind="ollama", base_url="http://127.0.0.1:9"))
    provider.opener = _GatedOpener(_GatedLines([], [], headers), open_gate=headers)
    monkeypatch.setattr(provider, "_activity_probe", lambda _name: (lambda: True))
    events = provider.chat_stream(model=_profile(), messages=[{"role": "user", "content": "x"}])
    try:
        first = next(e for e in events if e["type"] == "notice")
        assert first["progress"] is True and "без вывода" in first["message"]
        assert not closed
        events.close()
        assert closed
    finally:
        headers.set()


def _gemma() -> ModelProfile:
    return ModelProfile(key="g", name="gemma4:31b", role="general", context_tokens=8192, temperature=0.2)


@pytest.mark.parametrize("show", [_GEMMA_SHOW, None], ids=["attributed", "unattributed"])
def test_native_stream_with_another_models_runner_busy(
    fixed_params: None, monkeypatch: pytest.MonkeyPatch, show: dict[str, Any] | None
) -> None:
    """gemma4's runner is idle, the embedding model's is busy. Pinned to
    gemma4's runner, the probe calls the silence a stall at once; when
    gemma4's runner cannot be found, the busy embedding runner keeps the
    request alive, but only up to the probe's lower limit."""
    monkeypatch.setenv(STALL_TIMEOUT_ENV, "0.3")
    server = _serve(_TOOL_TURN, pause=3.0)
    probe = _activity("gemma4:31b", show, _busy_runner("embed"), unattributed_limit=0.9)
    started = time.monotonic()
    try:
        provider = OllamaNativeProvider(
            ProviderConfig(id="p", kind="ollama", base_url=f"http://127.0.0.1:{server.server_address[1]}")
        )
        monkeypatch.setattr(provider, "_activity_probe", lambda _name: probe)
        events = list(provider.chat_stream(model=_gemma(), messages=[{"role": "user", "content": "x"}]))
    finally:
        server.shutdown()
        server.server_close()
    elapsed = time.monotonic() - started
    error = next(e for e in events if e["type"] == "error")
    assert error["stalled"] is True and not [e for e in events if e["type"] == "tool_call"]
    notices = [e["message"] for e in events if e["type"] == "notice"]
    if show is not None:
        assert probe.attributed is True and probe.pids == ("203",)
        assert elapsed < 1.5 and "could not be told apart" not in error["message"]
        assert notices == []
    else:
        assert probe.attributed is False
        assert 0.9 <= elapsed < 2.5 and "could not be told apart" in error["message"]
        assert len(notices) == 1 and "процесс этой модели не опознан" in notices[0]
