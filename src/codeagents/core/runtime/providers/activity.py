"""Is a local Ollama still computing? A liveness probe for the stall watchdog.

Ollama streams text and thinking token by token, but a tool call only once
it is complete: while a model writes a 3,000-token ``write_file`` the stream
is silent for the whole call (7 minutes for gemma4:31b at ~7 tok/s). The
watchdog used to read such a pause as a hung runtime and cancel the request,
twice in a row, which ended 8 of 81 nightly runs on 2026-10-11..13.

:class:`OllamaActivity` tells the two apart from the outside: it compares the
CPU time of ``ollama serve``'s runner processes (``llama-server`` for GGUF
models, ``ollama runner`` for MLX) between two looks a moment apart. A runner
that decodes burns CPU time (0.2–8 CPU-s per second here); an idle or hung
one does not (< 0.03). It answers None when it cannot tell (not a local
server, no ``ps``, no runner process), and the watchdog then keeps its old
behaviour.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import urlparse

Runner = Callable[..., subprocess.CompletedProcess]

# "0" turns the probe off (the test suite does, so it never looks at a real
# Ollama on the machine that runs it).
PROBE_ENV = "CODEAGENTS_ACTIVITY_PROBE"
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
# CPU seconds per wall second above which a runner counts as working.
BUSY_CPU_SHARE = 0.1
# Wall seconds between the two looks of one probe.
SAMPLE_WINDOW = 1.5


def is_local_url(url: str) -> bool:
    try:
        host = urlparse(url).hostname or ""
    except ValueError:
        return False
    return host.lower() in LOCAL_HOSTS


def parse_cpu_time(text: str) -> float | None:
    """``ps`` TIME: ``"0:13.16"``, ``"1:02:03"``, ``"2-01:02:03"`` → seconds."""
    text = text.strip()
    if not text:
        return None
    days = 0.0
    if "-" in text:
        head, text = text.split("-", 1)
        try:
            days = float(head)
        except ValueError:
            return None
    total = 0.0
    for part in text.split(":"):
        try:
            total = total * 60 + float(part)
        except ValueError:
            return None
    return days * 86400 + total


@dataclass(frozen=True)
class RunnerSample:
    taken: float
    # pid → CPU seconds of the runner processes the probe watches.
    cpu: dict[str, float] = field(default_factory=dict)


def runner_cpu(ps_output: str, model: str = "") -> dict[str, float]:
    """CPU seconds of the children of ``ollama serve`` in ``ps -axo
    pid=,ppid=,time=,command=`` output; only the runners of ``model`` when a
    runner's command line names it (MLX runners do, ``llama-server`` gets a
    blob path instead)."""
    rows = []
    for line in ps_output.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            rows.append(parts)
    servers = {pid for pid, _ppid, _time, command in rows if command.rstrip().endswith("ollama serve")}
    runners = [(pid, cpu, command) for pid, ppid, cpu, command in rows if ppid in servers]
    named = [row for row in runners if model and model in row[2]]
    out: dict[str, float] = {}
    for pid, cpu, _command in named or runners:
        seconds = parse_cpu_time(cpu)
        if seconds is not None:
            out[pid] = seconds
    return out


class OllamaActivity:
    """``probe()`` → True while a local Ollama runner computes, False when
    its runners sit idle, None when it cannot tell."""

    def __init__(
        self,
        model: str = "",
        *,
        run: Runner = subprocess.run,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        window: float = SAMPLE_WINDOW,
        min_share: float = BUSY_CPU_SHARE,
    ) -> None:
        self.model = model
        self._run = run
        self._clock = clock
        self._sleep = sleep
        self.window = window
        self.min_share = min_share

    def sample(self) -> RunnerSample | None:
        try:
            proc = self._run(
                ["ps", "-axo", "pid=,ppid=,time=,command="],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        cpu = runner_cpu(proc.stdout or "", self.model)
        return RunnerSample(self._clock(), cpu) if cpu else None

    def __call__(self) -> bool | None:
        first = self.sample()
        if first is None:
            return None
        self._sleep(self.window)
        second = self.sample()
        if second is None:
            return None
        wall = max(second.taken - first.taken, 1e-3)
        for pid, cpu in second.cpu.items():
            before = first.cpu.get(pid)
            if before is not None and (cpu - before) / wall >= self.min_share:
                return True
        return False


def local_ollama_probe(base_url: str, model: str) -> Callable[[], bool | None] | None:
    """The probe for an Ollama server at ``base_url``, or None when the
    server is not on this machine (its processes cannot be seen)."""
    if os.environ.get(PROBE_ENV, "").strip().lower() in {"0", "false", "no", "off"}:
        return None
    if not is_local_url(base_url) or sys.platform.startswith("win") or shutil.which("ps") is None:
        return None
    return OllamaActivity(model)


__all__ = [
    "BUSY_CPU_SHARE",
    "OllamaActivity",
    "PROBE_ENV",
    "RunnerSample",
    "is_local_url",
    "local_ollama_probe",
    "parse_cpu_time",
    "runner_cpu",
]
