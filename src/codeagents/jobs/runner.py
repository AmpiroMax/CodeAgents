"""Job runner: due-time evaluation with catch-up, locks, state and logs.

``codeagents jobs run`` is meant to be invoked often (launchd every 15 min,
plus once at login). Each invocation:

1. takes ``run.lock`` (a second concurrent ``jobs run`` exits at once);
2. loads the user's ``.codeagents/jobs/jobs.toml`` (seeded from the shipped
   ``registry/jobs.toml`` on first use) and ``.codeagents/jobs/state.json``;
3. decides which jobs are due. Interval jobs: their interval has passed
   since the last start. Cron jobs: the latest scheduled time is newer than
   the last one handled — so a run missed while the Mac slept happens once
   on wake (several missed runs coalesce). ``max_delay`` drops a catch-up
   that would be too late. A job may also wait instead of starting:
   ``require_ac`` defers it while the Mac runs on battery, and a catch-up
   (more than ``CATCHUP_GRACE`` late) of a job with ``catchup_before`` /
   ``catchup_idle`` starts only before that local time or once the user has
   been idle that long (a 6-hour benchmark should not start at 10:00 while
   the user works, but should still run that day);
4. takes each due job's lock, records the start and launches the job as a
   detached ``codeagents jobs exec <name>`` process that inherits the lock
   (``--wait`` runs them inline instead).

``jobs exec`` holds the job's own lock (a job never overlaps itself — the
scheduler, «Запустить сейчас» in the GUI and ``jobs exec`` all go through
it), runs the command with a timeout (whole process group killed on expiry),
appends output to ``.codeagents/jobs/logs/<name>.log`` and stores the
outcome. SIGTERM / SIGINT / SIGHUP to ``jobs exec`` stop the job: its
process group gets SIGTERM, then SIGKILL, and the run is recorded as
``stopped`` (see :func:`codeagents.jobs.manage.stop_job`).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, ContextManager, TextIO

from codeagents.core.config import PROJECT_ROOT
from codeagents.jobs.schedule import Schedule, format_duration, parse_duration
from codeagents.platform.filelock import (
    LockBusyError,
    acquire_for_child,
    adopt_lock,
    is_locked,
    lock_owner,
    set_owner,
    try_lock,
    wait_lock,
)
from codeagents.platform.fileio import ensure_seeded, replace_text

DEFAULT_TIMEOUT = 3600.0
LOG_MAX_BYTES = 1_000_000
# Interval jobs fire this much early so a 30 min job is not pushed to 45 min
# by launchd's 15 min tick jitter.
MAX_SLACK = 60.0
# A stopped job's process group gets this long between SIGTERM and SIGKILL.
STOP_GRACE = 5.0
# ``jobs exec`` finds the job lock its launcher took for it here ("<fd>:<name>").
LOCK_FD_ENV = "CODEAGENTS_JOB_LOCK_FD"
# A cron run later than this is a catch-up (launchd ticks every 15 min).
CATCHUP_GRACE = 30 * 60.0
_CLOCK_RE = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")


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
    # Defer (not skip) while on battery.
    require_ac: bool = False
    # A catch-up starts only before this local "HH:MM" (after the slot) ...
    catchup_before: str | None = None
    # ... or once the user has been idle this many seconds.
    catchup_idle: float | None = None

    def command_text(self) -> str:
        if isinstance(self.command, str):
            return self.command
        return shlex.join(self.command)


@dataclass(frozen=True)
class JobsPaths:
    jobs_file: Path  # the user's jobs (read by the scheduler, edited by GUI / CLI)
    state_dir: Path
    # Shipped default copied to ``jobs_file`` the first time it is needed.
    seed: Path | None = None

    @property
    def state_file(self) -> Path:
        return self.state_dir / "state.json"

    @property
    def run_lock(self) -> Path:
        return self.state_dir / "run.lock"

    @property
    def state_lock(self) -> Path:
        return self.state_dir / "state.lock"

    @property
    def jobs_lock(self) -> Path:
        """Guards read-modify-write of ``jobs_file``."""
        return self.state_dir / "jobs.lock"

    def job_lock(self, name: str) -> Path:
        return self.state_dir / "locks" / f"{name}.lock"

    def log_file(self, name: str) -> Path:
        return self.state_dir / "logs" / f"{name}.log"


def default_paths() -> JobsPaths:
    """``.codeagents/jobs/{jobs.toml,state.json,logs,locks}``, seeded from
    ``registry/jobs.toml``. ``CODEAGENTS_JOBS_DIR`` / ``CODEAGENTS_JOBS_FILE``
    / ``CODEAGENTS_JOBS_SEED`` point them elsewhere (tests)."""
    state_dir = Path(os.environ.get("CODEAGENTS_JOBS_DIR") or PROJECT_ROOT / ".codeagents" / "jobs")
    jobs_file = Path(os.environ.get("CODEAGENTS_JOBS_FILE") or state_dir / "jobs.toml")
    seed = Path(os.environ.get("CODEAGENTS_JOBS_SEED") or PROJECT_ROOT / "registry" / "jobs.toml")
    return JobsPaths(jobs_file=jobs_file, state_dir=state_dir, seed=seed)


def ensure_jobs_file(paths: JobsPaths) -> Path | None:
    """The file to read: the user's ``jobs_file``, created from ``seed`` (the
    shipped default, with its ``enabled`` flags) if it does not exist yet.
    None when neither exists."""
    return ensure_seeded(paths.jobs_file, paths.seed)


# Shared format order for the editor and accepted keys for the runner.
_JOB_FIELDS = (
    "name", "description", "command", "every", "cron", "timeout", "max_delay",
    "require_ac", "catchup_before", "catchup_idle", "cwd", "env", "enabled",
)
_JOB_KEYS = frozenset(_JOB_FIELDS)


def parse_clock(value: Any) -> str:
    """``"9:00"`` / ``"09:00"`` → ``"09:00"`` (``ValueError`` otherwise)."""
    match = _CLOCK_RE.match(str(value).strip())
    if not match:
        raise ValueError(f"bad time {value!r}: use HH:MM, e.g. 09:00")
    return f"{int(match.group(1)):02d}:{match.group(2)}"


def _no_timeout(value: Any) -> bool:
    return value in (0, "0", None, "none", "")


def parse_job(item: dict[str, Any], where: str = "[[job]]") -> Job:
    """One ``[[job]]`` table → :class:`Job` (``ValueError`` on bad input)."""
    unknown = sorted(set(item) - _JOB_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown keys {', '.join(unknown)}")
    name = str(item.get("name") or "").strip()
    if not name or not all(c.isalnum() or c in "-_." for c in name):
        raise ValueError(f"{where}: name must be non-empty [A-Za-z0-9-_.]")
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
    require_ac = item.get("require_ac", False)
    if not isinstance(require_ac, bool):
        raise ValueError(f"{where} {name}: require_ac must be true or false")
    try:
        catchup_before = parse_clock(item["catchup_before"]) if item.get("catchup_before") else None
        catchup_idle = parse_duration(item["catchup_idle"]) if item.get("catchup_idle") else None
    except ValueError as exc:
        raise ValueError(f"{where} {name}: {exc}") from exc
    return Job(
        name=name,
        command=command,
        schedule=schedule,
        enabled=bool(item.get("enabled", True)),
        description=str(item.get("description", "")),
        timeout=None if _no_timeout(timeout) else parse_duration(timeout),
        max_delay=parse_duration(item["max_delay"]) if item.get("max_delay") else None,
        cwd=str(item.get("cwd", "")),
        env={str(k): str(v) for k, v in (item.get("env") or {}).items()},
        require_ac=require_ac,
        catchup_before=catchup_before,
        catchup_idle=catchup_idle,
    )


def parse_jobs(raw: dict[str, Any]) -> list[Job]:
    jobs: list[Job] = []
    names: set[str] = set()
    for index, item in enumerate(raw.get("job") or []):
        job = parse_job(item, f"[[job]] #{index + 1}")
        if job.name.lower() in names:
            raise ValueError(f"[[job]] #{index + 1}: duplicate job name {job.name!r}")
        names.add(job.name.lower())
        jobs.append(job)
    return jobs


def _read_config(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_jobs(path: Path) -> list[Job]:
    return parse_jobs(_read_config(path))


def read_jobs(paths: JobsPaths) -> list[Job]:
    """The user's jobs (seeding the file from the shipped default if needed)."""
    return parse_jobs(_read_config(ensure_jobs_file(paths)))


def find_job(paths: JobsPaths, name: str) -> Job | None:
    return next((j for j in read_jobs(paths) if j.name == name), None)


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


def _write_state(paths: JobsPaths, state: dict[str, Any]) -> None:
    path = paths.state_file
    body = json.dumps({"jobs": state}, ensure_ascii=False, indent=2)
    replace_text(path, body)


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
        _write_state(paths, state)
        return entry


def drop_state(paths: JobsPaths, name: str) -> None:
    """Forget job ``name``'s run history (it was removed)."""
    if not paths.state_file.exists():
        return
    with wait_lock(paths.state_lock):
        state = load_state(paths)
        if state.pop(name, None) is not None:
            _write_state(paths, state)


def _started_fields(started: datetime, *, scheduled: datetime | None = None) -> dict[str, Any]:
    fields: dict[str, Any] = {"last_started": _iso(started), "last_status": "started"}
    if scheduled is None:
        return {**fields, "stop_requested": None}
    return {"last_scheduled": _iso(scheduled), **fields, "waiting": None}


def _finish_run(
    paths: JobsPaths, name: str, status: str, finished: datetime, *,
    result: tuple[int | None, float] | None = None,
) -> dict[str, Any]:
    """Record completion. A fallback stop has no fresh exit code or duration."""
    fields: dict[str, Any] = {"last_status": status}
    if result is not None:
        fields["exit_code"] = result[0]
    fields["last_finished"] = _iso(finished)
    if result is not None:
        fields["duration"] = round(result[1], 1)
    return update_state(
        paths, name, **fields, pid=None, child_pid=None, running_since=None, stop_requested=None,
        increment=["runs"] if status in {"ok", "stopped"} else ["runs", "failures"],
    )


# ── due evaluation ───────────────────────────────────────────────────


@dataclass(frozen=True)
class Decision:
    due: bool
    scheduled: datetime | None = None
    missed: datetime | None = None
    reason: str = ""
    # Due, but held back (on battery, user active): asked again next tick.
    waiting: str = ""


def system_on_ac() -> bool | None:
    """True on AC power, False on battery, None when unknown.
    ``CODEAGENTS_JOBS_ON_AC=1|0`` overrides (tests)."""
    raw = os.environ.get("CODEAGENTS_JOBS_ON_AC", "").strip()
    if raw in {"0", "1"}:
        return raw == "1"
    from codeagents.bench.power import read_power_source

    return read_power_source().on_ac


def parse_hid_idle(text: str) -> float | None:
    """Seconds since the last keyboard/mouse input from ``ioreg -c IOHIDSystem``."""
    match = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', text)
    return int(match.group(1)) / 1e9 if match else None


def system_idle_seconds() -> float | None:
    """How long the user has not touched keyboard or mouse; None when
    unknown. ``CODEAGENTS_JOBS_IDLE_SECONDS`` overrides (tests)."""
    raw = os.environ.get("CODEAGENTS_JOBS_IDLE_SECONDS", "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            return None
    if shutil.which("ioreg") is None:
        return None
    try:
        proc = subprocess.run(["ioreg", "-c", "IOHIDSystem", "-d", "4", "-r", "-k", "HIDIdleTime"],
                              capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_hid_idle(proc.stdout or "")


@dataclass(frozen=True)
class Conditions:
    """Probes a held-back job asks; called only when a job needs them."""

    on_ac: Callable[[], bool | None] = system_on_ac
    idle_seconds: Callable[[], float | None] = system_idle_seconds


# For listings: no probes (their answers would only explain a wait).
UNKNOWN_CONDITIONS = Conditions(on_ac=lambda: None, idle_seconds=lambda: None)


def _clock_after(fire: datetime, clock: str) -> datetime:
    """The first ``clock`` (HH:MM, fire's timezone) at or after ``fire``."""
    hour, minute = (int(part) for part in clock.split(":"))
    at = fire.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return at if at >= fire else at + timedelta(days=1)


def wait_reason(job: Job, fire: datetime, now: datetime, conditions: Conditions) -> str:
    """Why a due cron run must not start yet ("" = it may start)."""
    if job.require_ac and conditions.on_ac() is False:
        return "on battery: waits for AC power"
    late = (now - fire).total_seconds()
    if late <= CATCHUP_GRACE or (job.catchup_before is None and job.catchup_idle is None):
        return ""
    if job.catchup_before is not None and now < _clock_after(fire, job.catchup_before):
        return ""
    if job.catchup_idle is not None:
        idle = conditions.idle_seconds()
        if idle is not None and idle >= job.catchup_idle:
            return ""
        seen = "unknown" if idle is None else f"{int(idle // 60)} min"
        window = f"past {job.catchup_before}; " if job.catchup_before else ""
        return f"catch-up: {window}waits until the user is idle {format_duration(job.catchup_idle)} (idle {seen})"
    return f"catch-up: only before {job.catchup_before}"


def evaluate(
    job: Job, entry: dict[str, Any], now: datetime, conditions: Conditions | None = None
) -> Decision:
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
    waiting = wait_reason(job, fire, now, conditions or Conditions())
    if waiting:
        return Decision(False, scheduled=fire, waiting=waiting)
    return Decision(True, fire, reason="catch-up" if late > 120 else "on time")


def next_run(job: Job, entry: dict[str, Any], now: datetime) -> datetime | None:
    if not job.enabled:
        return None
    if job.schedule.every is not None:
        return job.schedule.next_after(_parse(entry.get("last_started")), now)
    decision = evaluate(job, entry, now, UNKNOWN_CONDITIONS)
    if decision.due or decision.waiting:
        return now
    return job.schedule.cron.next(now) if job.schedule.cron else None


# ── running ──────────────────────────────────────────────────────────


def job_env(job: Job) -> dict[str, str]:
    env = dict(os.environ)
    env.pop(LOCK_FD_ENV, None)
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


def _kill_group(proc: subprocess.Popen, term_grace: float = 10.0) -> None:
    """SIGTERM the job's process group, SIGKILL it after ``term_grace``."""
    for sig, grace in ((signal.SIGTERM, term_grace), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


class _StopSignals:
    """While active, SIGTERM / SIGINT / SIGHUP ask the running job to stop
    instead of killing ``jobs exec`` (which would orphan the job's process
    group and lose the outcome). Only the main thread can install handlers;
    elsewhere this is a no-op."""

    SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)

    def __init__(self) -> None:
        self.requested = False
        self._previous: dict[int, Any] = {}

    def _handle(self, signum: int, frame: Any) -> None:
        self.requested = True

    def __enter__(self) -> "_StopSignals":
        if threading.current_thread() is threading.main_thread():
            for sig in self.SIGNALS:
                try:
                    self._previous[sig] = signal.signal(sig, self._handle)
                except (ValueError, OSError):
                    pass
        return self

    def __exit__(self, *exc: Any) -> None:
        for sig, handler in self._previous.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError, TypeError):
                pass


def _wait(proc: subprocess.Popen, timeout: float | None, stop: _StopSignals) -> tuple[str, int | None]:
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        try:
            code = proc.wait(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            pass
        if stop.requested:
            _kill_group(proc, term_grace=STOP_GRACE)
            return "stopped", proc.returncode
        if deadline is not None and time.monotonic() >= deadline:
            _kill_group(proc)
            return "timeout", proc.returncode
    if stop.requested:
        return "stopped", code
    return ("ok" if code == 0 else "failed"), code


def _inherited_lock_fd(job: Job) -> int | None:
    """The job lock a launcher took for this process (see :func:`spawn_detached`)."""
    raw = os.environ.pop(LOCK_FD_ENV, None)
    if not raw:
        return None
    fd_text, _, name = raw.partition(":")
    if name != job.name or not fd_text.isdigit():
        return None
    fd = int(fd_text)
    try:
        os.fstat(fd)
    except OSError:
        return None
    return fd


def _job_lock(job: Job, paths: JobsPaths) -> ContextManager[None]:
    fd = _inherited_lock_fd(job)
    path = paths.job_lock(job.name)
    return adopt_lock(fd, path) if fd is not None else try_lock(path)


def execute_job(job: Job, paths: JobsPaths) -> dict[str, Any]:
    """Run ``job`` now (blocking) under its own lock; returns the outcome."""
    with ExitStack() as stack:
        try:
            stack.enter_context(_job_lock(job, paths))
        except LockBusyError:
            return {"job": job.name, "status": "busy", "note": "already running"}
        return _execute_locked(job, paths)


def _spawn_process(
    argv: list[str], cwd: Path, env: dict[str, str], *,
    log: TextIO | None = None, pass_fds: tuple[int, ...] = (),
) -> subprocess.Popen:
    return subprocess.Popen(
        argv, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL if log is None else log,
        stderr=subprocess.DEVNULL if log is None else subprocess.STDOUT,
        cwd=str(cwd), env=env, start_new_session=True, pass_fds=pass_fds,
    )


def _execute_locked(job: Job, paths: JobsPaths) -> dict[str, Any]:
    log_path = paths.log_file(job.name)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _rotate(log_path)
    env = job_env(job)
    cwd = Path(job.cwd) if job.cwd else PROJECT_ROOT
    if not cwd.is_absolute():
        cwd = PROJECT_ROOT / cwd
    started = time.time()
    update_state(paths, job.name, last_status="running", pid=os.getpid(),
                 running_since=_iso(_now()), child_pid=None)
    status = "failed"
    code: int | None = None
    with _StopSignals() as stop, log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n=== {_iso(_now())} {job.name}: {job.command_text()}\n")
        log.flush()
        proc: subprocess.Popen | None = None
        if stop.requested:  # stopped before the command started
            status = "stopped"
        else:
            try:
                proc = _spawn_process(command_argv(job, env), cwd, env, log=log)
            except OSError as exc:
                log.write(f"=== could not start: {exc}\n")
        if proc is not None:
            update_state(paths, job.name, child_pid=proc.pid)
            status, code = _wait(proc, job.timeout, stop)
        duration = time.time() - started
        log.write(f"=== {status} (exit {code}) after {duration:.1f}s\n")
    entry = _finish_run(paths, job.name, status, _now(), result=(code, duration))
    return {"job": job.name, "status": status, "exit_code": code, "duration": entry["duration"],
            "log": str(log_path)}


def spawn_detached(job: Job, paths: JobsPaths, lock_fd: int | None = None) -> int:
    """Start ``codeagents jobs exec <name>`` in its own session; returns the pid.

    ``lock_fd`` (from :func:`acquire_for_child`) is the job's lock, already
    held: the child inherits and keeps it, so no second run can start while
    this one is still booting.
    """
    env = dict(os.environ)
    env["CODEAGENTS_JOBS_FILE"] = str(paths.jobs_file)
    env["CODEAGENTS_JOBS_DIR"] = str(paths.state_dir)
    env.pop(LOCK_FD_ENV, None)
    pass_fds: tuple[int, ...] = ()
    if lock_fd is not None:
        env[LOCK_FD_ENV] = f"{lock_fd}:{job.name}"
        pass_fds = (lock_fd,)
    proc = _spawn_process(
        [sys.executable, "-m", "codeagents.cli", "jobs", "exec", job.name],
        PROJECT_ROOT, env, pass_fds=pass_fds,
    )
    if lock_fd is not None:
        set_owner(lock_fd, proc.pid)
    return proc.pid


Spawner = Callable[[Job, JobsPaths, int], int]


def launch_detached(
    job: Job,
    paths: JobsPaths,
    *,
    spawn: Spawner = spawn_detached,
    **state: Any,
) -> int:
    """Take ``job``'s lock, record ``state`` and start it detached.

    Raises :class:`LockBusyError` when the job is already running and
    ``OSError`` when it cannot be started (recorded as failed).
    """
    fd = acquire_for_child(paths.job_lock(job.name))
    try:
        update_state(paths, job.name, **state)
        try:
            pid = spawn(job, paths, fd)
        except OSError as exc:
            update_state(paths, job.name, last_status="failed", last_error=str(exc))
            raise
        update_state(paths, job.name, pid=pid, last_error=None)
        return pid
    finally:
        os.close(fd)


def run_due(
    paths: JobsPaths | None = None,
    *,
    now: datetime | None = None,
    wait: bool = False,
    only: list[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
    spawn: Spawner = spawn_detached,
    execute: Callable[[Job, JobsPaths], dict[str, Any]] = execute_job,
    conditions: Conditions | None = None,
) -> list[dict[str, Any]]:
    """Start every due job; raises :class:`LockBusyError` when another run is active."""
    paths = paths or default_paths()
    paths.state_dir.mkdir(parents=True, exist_ok=True)
    now = now or _now()
    actions: list[dict[str, Any]] = []
    with try_lock(paths.run_lock):
        jobs = read_jobs(paths)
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
            decision = (Decision(True, now, reason="forced") if force
                        else evaluate(job, entry, now, conditions))
            if decision.missed is not None:
                actions.append({"job": job.name, "action": "missed",
                                "scheduled": _iso(decision.missed), "reason": decision.reason})
                if not dry_run:
                    update_state(paths, job.name, last_scheduled=_iso(decision.missed),
                                 last_status="missed", waiting=None)
                continue
            if decision.waiting:
                actions.append({"job": job.name, "action": "waiting", "reason": decision.waiting})
                if not dry_run and entry.get("waiting") != decision.waiting:
                    update_state(paths, job.name, waiting=decision.waiting)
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
            started = _started_fields(now, scheduled=scheduled)
            if wait:
                update_state(paths, job.name, **started)
                result = execute(job, paths)
                actions.append({"action": "ran", "reason": decision.reason, **result})
                continue
            try:
                pid = launch_detached(job, paths, spawn=spawn, **started)
            except LockBusyError:
                actions.append({"job": job.name, "action": "busy", "reason": "still running"})
                continue
            except OSError as exc:
                actions.append({"job": job.name, "action": "failed", "error": str(exc)})
                continue
            actions.append({"job": job.name, "action": "started", "pid": pid,
                            "reason": decision.reason})
    return actions


# ── listing ──────────────────────────────────────────────────────────


def job_status(job: Job, entry: dict[str, Any], running: bool) -> str:
    """running | off | never | ok | failed | missed | stopped."""
    if running:
        return "running"
    if not job.enabled:
        return "off"
    last = entry.get("last_status")
    if not last:
        return "never"
    if last in {"ok", "missed", "stopped"}:
        return last
    # failed, timeout, or "started" / "running" without the lock: the run
    # was interrupted (the Mac shut down, ``jobs exec`` was killed).
    return "failed"


def describe_job(
    job: Job, paths: JobsPaths, entry: dict[str, Any], now: datetime
) -> dict[str, Any]:
    running = is_locked(paths.job_lock(job.name))
    upcoming = next_run(job, entry, now)
    schedule = job.schedule
    row: dict[str, Any] = {
        "name": job.name,
        "description": job.description,
        "schedule": schedule.describe(),
        "every": format_duration(schedule.every) if schedule.every is not None else None,
        "every_seconds": schedule.every,
        "cron": schedule.cron.expr if schedule.cron is not None else None,
        "command": job.command_text(),
        "timeout": format_duration(job.timeout) if job.timeout is not None else None,
        "max_delay": format_duration(job.max_delay) if job.max_delay is not None else None,
        "require_ac": job.require_ac,
        "catchup_before": job.catchup_before,
        "catchup_idle": format_duration(job.catchup_idle) if job.catchup_idle is not None else None,
        "cwd": job.cwd,
        "enabled": job.enabled,
        "status": job_status(job, entry, running),
        "running": running,
        "last_status": "running" if running else entry.get("last_status"),
        "last_started": entry.get("last_started"),
        "last_finished": entry.get("last_finished"),
        "duration": entry.get("duration"),
        "exit_code": entry.get("exit_code"),
        "runs": entry.get("runs", 0),
        "failures": entry.get("failures", 0),
        "next_run": _iso(upcoming) if upcoming else None,
        "pid": None,
        "running_since": None,
        "log": str(paths.log_file(job.name)),
    }
    if running:
        row["pid"] = lock_owner(paths.job_lock(job.name)) or entry.get("pid")
        row["running_since"] = entry.get("running_since") or entry.get("last_started")
    if entry.get("last_error"):
        row["last_error"] = entry["last_error"]
    if entry.get("waiting") and not running:
        row["waiting"] = entry["waiting"]
    return row


def describe_jobs(
    paths: JobsPaths | None = None, *, now: datetime | None = None
) -> list[dict[str, Any]]:
    """Rows for ``jobs list`` and ``GET /jobs``."""
    paths = paths or default_paths()
    now = now or _now()
    state = load_state(paths)
    return [describe_job(job, paths, state.get(job.name) or {}, now) for job in read_jobs(paths)]


def tail_log(paths: JobsPaths, name: str, lines: int = 40) -> str:
    path = paths.log_file(name)
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 512_000))
            data = handle.read()
    except OSError:
        return ""
    text = data.decode("utf-8", errors="replace").splitlines()
    return "\n".join(text[-max(1, lines):])


__all__ = [
    "CATCHUP_GRACE",
    "Conditions",
    "Decision",
    "Job",
    "JobsPaths",
    "LOCK_FD_ENV",
    "default_paths",
    "describe_job",
    "describe_jobs",
    "drop_state",
    "ensure_jobs_file",
    "evaluate",
    "execute_job",
    "find_job",
    "job_status",
    "launch_detached",
    "load_jobs",
    "load_state",
    "next_run",
    "parse_job",
    "parse_clock",
    "parse_hid_idle",
    "parse_jobs",
    "read_jobs",
    "run_due",
    "spawn_detached",
    "tail_log",
    "update_state",
    "wait_reason",
]
