"""Job runner: due-time evaluation with catch-up, locks, state and logs.

``codeagents jobs run`` is meant to be invoked often (launchd every 15 min,
plus once at login). Each invocation:

1. takes ``run.lock`` (a second concurrent ``jobs run`` exits at once);
2. loads ``registry/jobs.toml`` and ``.codeagents/jobs/state.json``;
3. decides which jobs are due. Interval jobs: their interval has passed
   since the last start. Cron jobs: the latest scheduled time is newer than
   the last one handled — so a run missed while the Mac slept happens once
   on wake (several missed runs coalesce). ``max_delay`` drops a catch-up
   that would be too late (a 02:00 benchmark should not start at noon);
4. records the start, then launches each due job as a detached
   ``codeagents jobs exec <name>`` process (``--wait`` runs them inline).

``jobs exec`` holds the job's own lock (a job never overlaps itself), runs
the command with a timeout (whole process group killed on expiry), appends
output to ``.codeagents/jobs/logs/<name>.log`` and stores the outcome.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from codeagents.core.config import PROJECT_ROOT
from codeagents.jobs.schedule import Schedule, parse_duration
from codeagents.platform.filelock import LockBusyError, is_locked, try_lock, wait_lock

DEFAULT_TIMEOUT = 3600.0
LOG_MAX_BYTES = 1_000_000
# Interval jobs fire this much early so a 30 min job is not pushed to 45 min
# by launchd's 15 min tick jitter.
MAX_SLACK = 60.0


@dataclass(frozen=True)
class Job:
    name: str
    command: str | tuple[str, ...]
    schedule: Schedule
    enabled: bool = True
    description: str = ""
    timeout: float | None = DEFAULT_TIMEOUT
    max_delay: float | None = None
    cwd: str = ""
    env: dict[str, str] = field(default_factory=dict)

    def command_text(self) -> str:
        if isinstance(self.command, str):
            return self.command
        return shlex.join(self.command)


@dataclass(frozen=True)
class JobsPaths:
    jobs_file: Path
    state_dir: Path

    @property
    def state_file(self) -> Path:
        return self.state_dir / "state.json"

    @property
    def run_lock(self) -> Path:
        return self.state_dir / "run.lock"

    @property
    def state_lock(self) -> Path:
        return self.state_dir / "state.lock"

    def job_lock(self, name: str) -> Path:
        return self.state_dir / "locks" / f"{name}.lock"

    def log_file(self, name: str) -> Path:
        return self.state_dir / "logs" / f"{name}.log"


def default_paths() -> JobsPaths:
    jobs_file = os.environ.get("CODEAGENTS_JOBS_FILE") or PROJECT_ROOT / "registry" / "jobs.toml"
    state_dir = os.environ.get("CODEAGENTS_JOBS_DIR") or PROJECT_ROOT / ".codeagents" / "jobs"
    return JobsPaths(jobs_file=Path(jobs_file), state_dir=Path(state_dir))


_JOB_KEYS = {"name", "command", "every", "cron", "enabled", "description", "timeout",
             "max_delay", "cwd", "env"}


def load_jobs(path: Path) -> list[Job]:
    if not path.exists():
        return []
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    jobs: list[Job] = []
    names: set[str] = set()
    for index, item in enumerate(raw.get("job") or []):
        where = f"[[job]] #{index + 1}"
        unknown = sorted(set(item) - _JOB_KEYS)
        if unknown:
            raise ValueError(f"{where}: unknown keys {', '.join(unknown)}")
        name = str(item.get("name") or "").strip()
        if not name or not all(c.isalnum() or c in "-_." for c in name):
            raise ValueError(f"{where}: name must be non-empty [A-Za-z0-9-_.]")
        if name in names:
            raise ValueError(f"{where}: duplicate job name {name!r}")
        names.add(name)
        command = item.get("command")
        if isinstance(command, list) and command and all(isinstance(c, str) for c in command):
            command = tuple(command)
        elif not isinstance(command, str) or not command.strip():
            raise ValueError(f"{where} {name}: command must be a string or a list of strings")
        try:
            schedule = Schedule.parse(every=item.get("every"), cron=item.get("cron"))
        except ValueError as exc:
            raise ValueError(f"{where} {name}: {exc}") from exc
        timeout = item.get("timeout", DEFAULT_TIMEOUT)
        jobs.append(
            Job(
                name=name,
                command=command,
                schedule=schedule,
                enabled=bool(item.get("enabled", True)),
                description=str(item.get("description", "")),
                timeout=None if timeout in (0, "0", None, "none") else parse_duration(timeout),
                max_delay=parse_duration(item["max_delay"]) if item.get("max_delay") else None,
                cwd=str(item.get("cwd", "")),
                env={str(k): str(v) for k, v in (item.get("env") or {}).items()},
            )
        )
    return jobs


# ── state ────────────────────────────────────────────────────────────


def _now() -> datetime:
    return datetime.now().astimezone()


def _iso(value: datetime) -> str:
    return value.astimezone().isoformat(timespec="seconds")


def _parse(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.astimezone()


def load_state(paths: JobsPaths) -> dict[str, dict[str, Any]]:
    try:
        raw = json.loads(paths.state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    jobs = raw.get("jobs") if isinstance(raw, dict) else None
    return jobs if isinstance(jobs, dict) else {}


def update_state(paths: JobsPaths, name: str, **fields: Any) -> dict[str, Any]:
    """Merge ``fields`` into job ``name``'s state (atomic, under the state lock)."""
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    with wait_lock(paths.state_lock):
        state = load_state(paths)
        entry = dict(state.get(name) or {})
        for key, value in fields.items():
            if key == "increment":
                for counter in value:
                    entry[counter] = int(entry.get(counter) or 0) + 1
            elif value is None:
                entry.pop(key, None)
            else:
                entry[key] = value
        state[name] = entry
        tmp = paths.state_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"jobs": state}, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, paths.state_file)
        return entry


# ── due evaluation ───────────────────────────────────────────────────


@dataclass(frozen=True)
class Decision:
    due: bool
    scheduled: datetime | None = None
    missed: datetime | None = None
    reason: str = ""


def evaluate(job: Job, entry: dict[str, Any], now: datetime) -> Decision:
    schedule = job.schedule
    if schedule.every is not None:
        last = _parse(entry.get("last_started"))
        if last is None:
            return Decision(True, now, reason="never ran")
        slack = min(MAX_SLACK, schedule.every * 0.1)
        if (now - last).total_seconds() >= schedule.every - slack:
            return Decision(True, now, reason="interval elapsed")
        return Decision(False)
    assert schedule.cron is not None
    fire = schedule.cron.prev(now)
    if fire is None:
        return Decision(False)
    handled = _parse(entry.get("last_scheduled"))
    if handled is not None and handled >= fire:
        return Decision(False)
    late = (now - fire).total_seconds()
    if job.max_delay is not None and late > job.max_delay:
        return Decision(False, missed=fire, reason=f"{int(late // 60)} min late")
    return Decision(True, fire, reason="catch-up" if late > 120 else "on time")


def next_run(job: Job, entry: dict[str, Any], now: datetime) -> datetime | None:
    if not job.enabled:
        return None
    if job.schedule.every is not None:
        return job.schedule.next_after(_parse(entry.get("last_started")), now)
    decision = evaluate(job, entry, now)
    if decision.due:
        return now
    return job.schedule.cron.next(now) if job.schedule.cron else None


# ── running ──────────────────────────────────────────────────────────


def job_env(job: Job) -> dict[str, str]:
    env = dict(os.environ)
    venv_bin = str(Path(sys.executable).parent)
    path = env.get("PATH") or "/usr/bin:/bin:/usr/sbin:/sbin"
    present = path.split(":")
    extra = [p for p in (venv_bin, "/opt/homebrew/bin", "/usr/local/bin") if p not in present]
    env["PATH"] = ":".join([*extra, path])
    env["CODEAGENTS_JOB"] = job.name
    env.update(job.env)
    return env


def command_argv(job: Job, env: dict[str, str]) -> list[str]:
    """argv for ``job``: lists run directly, strings through ``/bin/sh -c``.

    A leading ``codeagents`` resolves to this venv's console script, or to
    ``python -m codeagents.cli`` when the script is not installed.
    """
    fallback = [sys.executable, "-m", "codeagents.cli"]
    if isinstance(job.command, tuple):
        argv = list(job.command)
        if argv[0] == "codeagents":
            found = shutil.which("codeagents", path=env.get("PATH"))
            argv = ([found] if found else fallback) + argv[1:]
        return argv
    text = job.command.strip()
    installed = shutil.which("codeagents", path=env.get("PATH"))
    if text.split(" ", 1)[0] == "codeagents" and not installed:
        text = shlex.join(fallback) + text[len("codeagents"):]
    return ["/bin/sh", "-c", text]


def _rotate(log_path: Path) -> None:
    try:
        if log_path.stat().st_size > LOG_MAX_BYTES:
            os.replace(log_path, log_path.with_suffix(".log.1"))
    except FileNotFoundError:
        pass


def _kill_group(proc: subprocess.Popen) -> None:
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def execute_job(job: Job, paths: JobsPaths) -> dict[str, Any]:
    """Run ``job`` now (blocking) under its own lock; returns the outcome."""
    try:
        with try_lock(paths.job_lock(job.name)):
            return _execute_locked(job, paths)
    except LockBusyError:
        return {"job": job.name, "status": "busy", "note": "already running"}


def _execute_locked(job: Job, paths: JobsPaths) -> dict[str, Any]:
    log_path = paths.log_file(job.name)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _rotate(log_path)
    env = job_env(job)
    cwd = Path(job.cwd) if job.cwd else PROJECT_ROOT
    if not cwd.is_absolute():
        cwd = PROJECT_ROOT / cwd
    started = time.time()
    update_state(paths, job.name, last_status="running", pid=os.getpid())
    status = "failed"
    code: int | None = None
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n=== {_iso(_now())} {job.name}: {job.command_text()}\n")
        log.flush()
        try:
            proc = subprocess.Popen(
                command_argv(job, env),
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=str(cwd),
                env=env,
                start_new_session=True,
            )
        except OSError as exc:
            log.write(f"=== could not start: {exc}\n")
            code = None
        else:
            try:
                code = proc.wait(timeout=job.timeout)
                status = "ok" if code == 0 else "failed"
            except subprocess.TimeoutExpired:
                _kill_group(proc)
                code = proc.returncode
                status = "timeout"
        duration = time.time() - started
        log.write(f"=== {status} (exit {code}) after {duration:.1f}s\n")
    entry = update_state(
        paths,
        job.name,
        last_status=status,
        exit_code=code,
        last_finished=_iso(_now()),
        duration=round(duration, 1),
        pid=None,
        increment=["runs"] + (["failures"] if status != "ok" else []),
    )
    return {"job": job.name, "status": status, "exit_code": code, "duration": entry["duration"],
            "log": str(log_path)}


def spawn_detached(job: Job, paths: JobsPaths) -> int:
    """Start ``codeagents jobs exec <name>`` in its own session; returns the pid."""
    env = dict(os.environ)
    env["CODEAGENTS_JOBS_FILE"] = str(paths.jobs_file)
    env["CODEAGENTS_JOBS_DIR"] = str(paths.state_dir)
    proc = subprocess.Popen(
        [sys.executable, "-m", "codeagents.cli", "jobs", "exec", job.name],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=str(PROJECT_ROOT),
        env=env,
        start_new_session=True,
    )
    return proc.pid


def run_due(
    paths: JobsPaths | None = None,
    *,
    now: datetime | None = None,
    wait: bool = False,
    only: list[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
    spawn: Callable[[Job, JobsPaths], int] = spawn_detached,
    execute: Callable[[Job, JobsPaths], dict[str, Any]] = execute_job,
) -> list[dict[str, Any]]:
    """Start every due job; raises :class:`LockBusyError` when another run is active."""
    paths = paths or default_paths()
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    now = now or _now()
    actions: list[dict[str, Any]] = []
    with try_lock(paths.run_lock):
        jobs = load_jobs(paths.jobs_file)
        if only:
            unknown = sorted(set(only) - {j.name for j in jobs})
            if unknown:
                raise ValueError(f"unknown job(s): {', '.join(unknown)}")
        state = load_state(paths)
        for job in jobs:
            if only and job.name not in only:
                continue
            if not job.enabled and not (force and only):
                continue
            entry = state.get(job.name) or {}
            decision = Decision(True, now, reason="forced") if force else evaluate(job, entry, now)
            if decision.missed is not None:
                actions.append({"job": job.name, "action": "missed",
                                "scheduled": _iso(decision.missed), "reason": decision.reason})
                if not dry_run:
                    update_state(paths, job.name, last_scheduled=_iso(decision.missed),
                                 last_status="missed")
                continue
            if not decision.due:
                continue
            if is_locked(paths.job_lock(job.name)):
                actions.append({"job": job.name, "action": "busy", "reason": "still running"})
                continue
            scheduled = decision.scheduled or now
            if dry_run:
                actions.append({"job": job.name, "action": "would_run", "reason": decision.reason,
                                "scheduled": _iso(scheduled)})
                continue
            update_state(paths, job.name, last_scheduled=_iso(scheduled),
                         last_started=_iso(now), last_status="started")
            if wait:
                result = execute(job, paths)
                actions.append({"action": "ran", "reason": decision.reason, **result})
            else:
                try:
                    pid = spawn(job, paths)
                except OSError as exc:
                    update_state(paths, job.name, last_status="failed", last_error=str(exc))
                    actions.append({"job": job.name, "action": "failed", "error": str(exc)})
                    continue
                update_state(paths, job.name, pid=pid, last_error=None)
                actions.append({"job": job.name, "action": "started", "pid": pid,
                                "reason": decision.reason})
    return actions


def describe_jobs(
    paths: JobsPaths | None = None, *, now: datetime | None = None
) -> list[dict[str, Any]]:
    """Rows for ``jobs list`` and ``GET /jobs``."""
    paths = paths or default_paths()
    now = now or _now()
    state = load_state(paths)
    rows = []
    for job in load_jobs(paths.jobs_file):
        entry = state.get(job.name) or {}
        upcoming = next_run(job, entry, now)
        running = is_locked(paths.job_lock(job.name))
        rows.append(
            {
                "name": job.name,
                "description": job.description,
                "schedule": job.schedule.describe(),
                "command": job.command_text(),
                "enabled": job.enabled,
                "running": running,
                "last_status": "running" if running else entry.get("last_status"),
                "last_started": entry.get("last_started"),
                "last_finished": entry.get("last_finished"),
                "duration": entry.get("duration"),
                "exit_code": entry.get("exit_code"),
                "runs": entry.get("runs", 0),
                "failures": entry.get("failures", 0),
                "next_run": _iso(upcoming) if upcoming else None,
                "log": str(paths.log_file(job.name)),
            }
        )
    return rows


def tail_log(paths: JobsPaths, name: str, lines: int = 40) -> str:
    path = paths.log_file(name)
    if not path.exists():
        return ""
    data = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(data[-lines:])


__all__ = [
    "Decision",
    "Job",
    "JobsPaths",
    "default_paths",
    "describe_jobs",
    "evaluate",
    "execute_job",
    "load_jobs",
    "load_state",
    "next_run",
    "run_due",
    "spawn_detached",
    "tail_log",
    "update_state",
]
