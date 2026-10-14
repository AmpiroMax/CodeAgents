"""Where one nightly attempt's agent loop runs.

:class:`SubprocessExecutor` (the default) starts ``python -m
codeagents.bench.child`` per attempt, under ``sandbox-exec`` with a profile
that only allows writes inside the night's directory, temp dirs and caches,
and kills it if it outlives its limit. :class:`InProcessExecutor` runs the
loop in the calling process (tests, ``--in-process``).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, MutableMapping

from codeagents.bench.agent_run import AttemptRun, ollama_stop, run_agent
from codeagents.bench.tasks import TaskSpec
from codeagents.core.config import PROJECT_ROOT

# The child gets this long past its own limit to write results before a kill.
KILL_GRACE_SECONDS = 180


@dataclass
class AttemptSpec:
    task: TaskSpec
    model: str
    attempt: int
    temperature: float | None
    workspace: Path
    run_dir: Path
    max_minutes: float
    max_tool_calls: int


Executor = Callable[[AttemptSpec], AttemptRun]


def sandbox_profile(night_dir: Path) -> Path:
    """Seatbelt profile: writes only into the night's directory, temp dirs,
    tool caches and the app's own log directory."""
    home = Path.home()
    allowed = [
        night_dir.resolve(),
        Path("/private/tmp"),
        Path("/private/var/folders"),
        home / ".npm",
        home / ".cache",
        home / "Library/Caches",
        PROJECT_ROOT / ".codeagents",
    ]
    rules = "\n".join(f'  (subpath "{p.resolve() if p.exists() else p}")' for p in allowed)
    profile = night_dir / "sandbox.sb"
    profile.write_text(
        "(version 1)\n(allow default)\n(deny file-write*)\n(allow file-write*\n"
        f"{rules}\n"
        '  (literal "/dev/null") (literal "/dev/zero") (regex #"^/dev/tty") (regex #"^/dev/fd/"))\n',
        encoding="utf-8",
    )
    return profile


def has_sandbox_exec() -> bool:
    return sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").exists()


def agent_environment(env: MutableMapping[str, str]) -> MutableMapping[str, str]:
    """Process environment for agent runs (as in scripts/agent_bench.py): no
    MCP servers, and the local runtime never goes through HTTP(S)_PROXY."""
    env.setdefault("CODEAGENTS_DISABLE_MCP", "1")
    for key in ("NO_PROXY", "no_proxy"):
        hosts = [h for h in env.get(key, "").split(",") if h]
        env[key] = ",".join(hosts + [h for h in ("localhost", "127.0.0.1") if h not in hosts])
    return env


class InProcessExecutor:
    """Run the agent loop in this process (tests, ``--in-process``)."""

    def __init__(self, runtime_factory: Callable[[Any], Any] | None = None) -> None:
        self.runtime_factory = runtime_factory

    def __call__(self, spec: AttemptSpec) -> AttemptRun:
        return run_agent(
            spec.task,
            spec.model,
            workspace=spec.workspace,
            run_dir=spec.run_dir,
            attempt=spec.attempt,
            temperature=spec.temperature,
            max_minutes=spec.max_minutes,
            max_tool_calls=spec.max_tool_calls,
            runtime_factory=self.runtime_factory,
        )


class SubprocessExecutor:
    """Run each attempt in ``python -m codeagents.bench.child``, optionally
    under ``sandbox-exec``; kill it if it outlives its limit."""

    def __init__(
        self,
        night_dir: Path,
        *,
        tasks_dir: Path,
        fixtures_dir: Path,
        sandbox_profile: Path | None,
    ) -> None:
        self.night_dir = night_dir
        self.tasks_dir = tasks_dir
        self.fixtures_dir = fixtures_dir
        self.sandbox_profile = sandbox_profile

    def command(self, spec_path: Path) -> list[str]:
        argv = [sys.executable, "-m", "codeagents.bench.child", str(spec_path)]
        if self.sandbox_profile is not None:
            argv = ["sandbox-exec", "-f", str(self.sandbox_profile), *argv]
        return argv

    def environment(self) -> dict[str, str]:
        import codeagents

        src = str(Path(codeagents.__file__).resolve().parents[1])
        state = self.night_dir / ".state"
        env = dict(agent_environment(dict(os.environ)))
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [src, env.get("PYTHONPATH", "")]))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CODEAGENTS_CHATS_DIR"] = str(state / "chats")
        env["CODEAGENTS_PLANS_DIR"] = str(state / "plans")
        # `python -m pytest` in the agent's shell should find the venv's pytest.
        env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])
        if self.sandbox_profile is not None:
            # Lets tools that start Chrome (which cannot run under
            # sandbox-exec) know to skip it, as in scripts/agent_bench.py.
            env["CODEAGENTS_BENCH_SANDBOXED"] = "1"
            # macOS refuses a sandbox inside a sandbox: every bash call failed
            # with "sandbox-exec: sandbox_apply: Operation not permitted"
            # (exit 71; 40 calls in 21 runs on 2026-10-11..13) until the model
            # retried with sandbox=false. This profile already confines writes
            # to the night's directory, temp dirs and caches.
            env["CODEAGENTS_BASH_SANDBOX"] = "0"
        return env

    def __call__(self, spec: AttemptSpec) -> AttemptRun:
        spec.run_dir.mkdir(parents=True, exist_ok=True)
        spec_path = spec.run_dir / "spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    "tasks_dir": str(self.tasks_dir),
                    "fixtures_dir": str(self.fixtures_dir),
                    "task": spec.task.id,
                    "model": spec.model,
                    "attempt": spec.attempt,
                    "temperature": spec.temperature,
                    "workspace": str(spec.workspace),
                    "run_dir": str(spec.run_dir),
                    "max_minutes": spec.max_minutes,
                    "max_tool_calls": spec.max_tool_calls,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        run_json = spec.run_dir / "run.json"
        run_json.unlink(missing_ok=True)
        killed = False
        started = time.monotonic()
        with (spec.run_dir / "child.log").open("w", encoding="utf-8") as child_log:
            proc = subprocess.Popen(
                self.command(spec_path),
                cwd=spec.workspace,
                env=self.environment(),
                stdin=subprocess.DEVNULL,
                stdout=child_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                returncode = proc.wait(timeout=spec.max_minutes * 60 + KILL_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                killed = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                returncode = proc.wait()
                ollama_stop(spec.model)
        if run_json.is_file():
            return AttemptRun.from_dict(json.loads(run_json.read_text(encoding="utf-8")))
        reason = "killed after the time limit" if killed else f"child exited with status {returncode}"
        return AttemptRun(
            task=spec.task.id,
            model=spec.model,
            attempt=spec.attempt,
            temperature=spec.temperature,
            stop_reason="killed" if killed else "harness_error",
            wall_seconds=round(time.monotonic() - started, 1),
            error=f"{reason}; see {spec.run_dir.name}/child.log",
        )
