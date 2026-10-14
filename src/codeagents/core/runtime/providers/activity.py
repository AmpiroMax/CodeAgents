"""Is a local Ollama still computing? A liveness probe for the stall watchdog.

Ollama streams text and thinking token by token, but a tool call only once
it is complete: while a model writes a 3,000-token ``write_file`` the stream
is silent for the whole call (7 minutes for gemma4:31b at ~7 tok/s). The
watchdog used to read such a pause as a hung runtime and cancel the request,
twice in a row, which ended 8 of 81 nightly runs on 2026-10-11..13.

:class:`OllamaActivity` tells the two apart from the outside: it compares the
CPU time of ``ollama serve``'s runner processes between two looks a moment
apart. A runner that decodes burns CPU time (0.2–8 CPU-s per second here);
an idle or hung one does not (< 0.03).

Only the runner of the requested model counts. ``ollama serve`` (0.40.2)
starts one child per loaded model and names the model in its ``--model``
argument::

    llama-server --model /Users/me/.ollama/models/blobs/sha256-3bf4a77… --mmproj … --port 49829 …
    ollama runner --model qwen3.8:27b-mlx --port 51121

GGUF runners (``llama-server``; ``ollama runner --ollama-engine`` in older
builds) get the weights blob, MLX runners the model name. ``/api/show``
gives both for a model: its Modelfile's first ``FROM`` is the blob path
(GGUF) or the name (MLX). ``/api/ps`` does not help: its ``digest`` is the
manifest's, not the blob's.

When no runner matches (``/api/show`` failed, the model is not loaded yet,
a runner whose command line names neither), every runner counts as before,
e.g. the embedding model indexing the workspace, and the probe says so
(``attributed`` False): the watchdog then trusts a busy answer for at most
:data:`UNATTRIBUTED_LIMIT` seconds of silence instead of the provider's
whole ``timeout``. The probe answers None when it cannot tell at all (not a
local server, no ``ps``, no runner process); the watchdog then keeps its old
behaviour.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlparse

Runner = Callable[..., subprocess.CompletedProcess]
# ``/api/show`` of the requested model (cached by the provider), or None.
ShowLookup = Callable[[], "dict[str, Any] | None"]

# "0" turns the probe off (the test suite does, so it never looks at a real
# Ollama on the machine that runs it).
PROBE_ENV = "CODEAGENTS_ACTIVITY_PROBE"
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
# CPU seconds per wall second above which a runner counts as working.
BUSY_CPU_SHARE = 0.1
# Wall seconds between the two looks of one probe.
SAMPLE_WINDOW = 1.5
# Longest silence a busy answer covers when the CPU could not be pinned to
# the requested model's runner (any runner counted): 10 min, not the
# provider's 30.
UNATTRIBUTED_LIMIT = 600.0

# The value of a runner's ``--model`` argument: up to the next flag (a blob
# path may contain spaces).
_MODEL_ARG = re.compile(r"(?:^|\s)--model(?:=|\s+)(.+?)(?=\s+--?[A-Za-z]|\s*$)")
_BLOB_DIGEST = re.compile(r"sha256[-:]([0-9a-f]{64})")
_DEFAULT_REGISTRY = ("registry.ollama.ai/library/", "registry.ollama.ai/")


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


# ── which runner serves which model ─────────────────────────────────────


def model_key(reference: str) -> str:
    """A model reference as a runner key: ``sha256-<hex>`` for a blob path
    or digest, else the name with the default registry dropped and
    ``:latest`` added when it has no tag."""
    reference = reference.strip().strip("'\"")
    digest = _BLOB_DIGEST.search(reference)
    if digest:
        return f"sha256-{digest.group(1)}"
    for prefix in _DEFAULT_REGISTRY:
        if reference.startswith(prefix):
            reference = reference[len(prefix):]
            break
    if reference and ":" not in reference.rsplit("/", 1)[-1]:
        reference += ":latest"
    return reference


def model_keys(model: str, show: dict[str, Any] | None = None) -> frozenset[str]:
    """Keys a runner of ``model`` may carry: its name, and what the ``FROM``
    lines of its ``/api/show`` Modelfile name (the weights blob of a GGUF
    model, a projector blob, or the model itself for MLX)."""
    keys = {model_key(model)} if model.strip() else set()
    modelfile = show.get("modelfile") if isinstance(show, dict) else None
    if isinstance(modelfile, str):
        for line in modelfile.splitlines():
            if line.startswith("FROM "):
                key = model_key(line[5:])
                if key:
                    keys.add(key)
    return frozenset(keys)


@dataclass(frozen=True)
class RunnerProcess:
    """A child of ``ollama serve``: pid, CPU seconds so far, and the model
    key of its ``--model`` argument ("" when it has none)."""

    pid: str
    cpu: float
    model: str


def runner_processes(ps_output: str) -> list[RunnerProcess]:
    """The children of ``ollama serve`` in ``ps -axo
    pid=,ppid=,time=,command=`` output."""
    rows = []
    for line in ps_output.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            rows.append(parts)
    servers = {pid for pid, _ppid, _time, command in rows if command.rstrip().endswith("ollama serve")}
    out: list[RunnerProcess] = []
    for pid, ppid, cpu, command in rows:
        seconds = parse_cpu_time(cpu)
        if ppid not in servers or seconds is None:
            continue
        found = _MODEL_ARG.search(command)
        out.append(RunnerProcess(pid, seconds, model_key(found.group(1)) if found else ""))
    return out


def runner_cpu(ps_output: str, keys: frozenset[str] = frozenset()) -> tuple[dict[str, float], bool]:
    """CPU seconds by pid of the runners serving the model with ``keys``,
    and True; or of every runner and False when none of them matches."""
    runners = runner_processes(ps_output)
    mine = [r for r in runners if r.model and r.model in keys]
    return {r.pid: r.cpu for r in (mine or runners)}, bool(mine)


# ── the probe ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RunnerSample:
    taken: float
    # pid → CPU seconds of the runner processes the probe watches.
    cpu: dict[str, float] = field(default_factory=dict)
    # True: ``cpu`` holds only the requested model's runner(s).
    attributed: bool = False


class OllamaActivity:
    """``probe()`` → True while the local Ollama runner of ``model``
    computes, False when it sits idle, None when it cannot tell.

    After each answer ``attributed`` says whether the CPU time was that
    runner's (``pids``) or any runner's, and ``limit`` how long a silence
    the answer vouches for: no limit of its own when attributed,
    ``unattributed_limit`` seconds when not.
    """

    def __init__(
        self,
        model: str = "",
        *,
        show: ShowLookup | None = None,
        run: Runner = subprocess.run,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        window: float = SAMPLE_WINDOW,
        min_share: float = BUSY_CPU_SHARE,
        unattributed_limit: float = UNATTRIBUTED_LIMIT,
    ) -> None:
        self.model = model
        self._show = show
        self._run = run
        self._clock = clock
        self._sleep = sleep
        self.window = window
        self.min_share = min_share
        self.unattributed_limit = unattributed_limit
        self.attributed: bool | None = None
        self.pids: tuple[str, ...] = ()

    @property
    def limit(self) -> float | None:
        """Longest silence (seconds) the last answer covers; None: as long
        as the caller allows."""
        return None if self.attributed else self.unattributed_limit

    def keys(self) -> frozenset[str]:
        show = None
        if self._show is not None:
            try:
                show = self._show()
            except Exception:
                show = None
        return model_keys(self.model, show)

    def sample(self, keys: frozenset[str] | None = None) -> RunnerSample | None:
        try:
            proc = self._run(
                ["ps", "-axo", "pid=,ppid=,time=,command="],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        cpu, attributed = runner_cpu(proc.stdout or "", self.keys() if keys is None else keys)
        return RunnerSample(self._clock(), cpu, attributed) if cpu else None

    def __call__(self) -> bool | None:
        keys = self.keys()
        first = self.sample(keys)
        if first is None:
            return None
        self._sleep(self.window)
        second = self.sample(keys)
        if second is None:
            return None
        self.attributed = first.attributed and second.attributed
        self.pids = tuple(sorted(second.cpu))
        wall = max(second.taken - first.taken, 1e-3)
        for pid, cpu in second.cpu.items():
            before = first.cpu.get(pid)
            if before is not None and (cpu - before) / wall >= self.min_share:
                return True
        return False


def local_ollama_probe(
    base_url: str, model: str, show: ShowLookup | None = None
) -> OllamaActivity | None:
    """The probe for ``model`` on an Ollama server at ``base_url`` (``show``
    looks up its ``/api/show``), or None when the server is not on this
    machine (its processes cannot be seen)."""
    if os.environ.get(PROBE_ENV, "").strip().lower() in {"0", "false", "no", "off"}:
        return None
    if not is_local_url(base_url) or sys.platform.startswith("win") or shutil.which("ps") is None:
        return None
    return OllamaActivity(model, show=show)


__all__ = [
    "BUSY_CPU_SHARE",
    "OllamaActivity",
    "PROBE_ENV",
    "RunnerProcess",
    "RunnerSample",
    "UNATTRIBUTED_LIMIT",
    "is_local_url",
    "local_ollama_probe",
    "model_key",
    "model_keys",
    "parse_cpu_time",
    "runner_cpu",
    "runner_processes",
]
