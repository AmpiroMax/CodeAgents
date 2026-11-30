"""Manage the user's jobs: create, edit, enable/disable, remove, run now, stop.

Used by ``codeagents jobs add|edit|remove|enable|disable|start|stop`` and the
GUI's «Фоновые задачи» panel (``/jobs`` HTTP endpoints). Agents get no tool
for this: scheduled jobs run arbitrary commands, so only the user edits them.

The jobs live in the user's ``.codeagents/jobs/jobs.toml`` (seeded from the
shipped ``registry/jobs.toml``, which is never rewritten). Edits validate the
whole job with the scheduler's own parser and replace the file atomically
under ``jobs.lock``. The file is regenerated from its values: hand-written
comments next to jobs do not survive an edit.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from codeagents.jobs.runner import (
    Job,
    JobsPaths,
    _iso,
    _no_timeout,
    _now,
    default_paths,
    describe_job,
    drop_state,
    ensure_jobs_file,
    launch_detached,
    load_state,
    parse_clock,
    parse_job,
    parse_jobs,
    read_jobs,
    STOP_GRACE,
    tail_log,
    update_state,
)
from codeagents.jobs.schedule import CronSpec, parse_duration
from codeagents.platform.filelock import LockBusyError, is_locked, lock_owner, wait_lock
from codeagents.platform.fileio import replace_text

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# ``/jobs/scheduler`` is the launchd agent, not a job.
RESERVED_NAMES = frozenset({"scheduler"})
MIN_INTERVAL = 60.0
MAX_DESCRIPTION = 300
MAX_LOG_LINES = 2000
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_FIELDS = ("name", "description", "command", "every", "cron", "timeout", "max_delay",
           "require_ac", "catchup_before", "catchup_idle", "cwd", "env", "enabled")

HEADER = """\
# Your scheduled jobs for `codeagents jobs run` (launchd, every 15 min).
#
# Edited by the GUI («Фоновые задачи») and `codeagents jobs add|edit|remove|
# enable|disable`; hand edits are fine too, but comments next to jobs are not
# kept when the file is rewritten. Seeded from registry/jobs.toml.
#
# Keys: name, command (shell string or argv list; a leading `codeagents`
# resolves to this venv), every = "30m" | cron = "m h dom mon dow" (local
# time), enabled, timeout (default 1h; "0" = none), max_delay, require_ac,
# catchup_before = "HH:MM", catchup_idle, cwd (relative to the repo),
# env = { KEY = "value" }, description.
# Logs: logs/<name>.log · run state: state.json (next to this file)
"""


class JobError(ValueError):
    """A request about jobs that cannot be done; ``status`` is the HTTP code."""

    status = 400
    code = "invalid_job"

    def __init__(self, message: str, *, field: str | None = None, code: str | None = None,
                 status: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.field = field
        if code is not None:
            self.code = code
        if status is not None:
            self.status = status

    def payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"error": self.code, "message": self.message}
        if self.field:
            out["field"] = self.field
        return out


class JobNotFoundError(JobError):
    status = 404
    code = "job_not_found"


class JobConflictError(JobError):
    status = 409
    code = "job_conflict"


# ── the user's file ──────────────────────────────────────────────────


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        # JSON string escapes are valid TOML basic-string escapes; TOML
        # also forbids a raw DEL.
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        items = []
        for key, item in value.items():
            name = key if _BARE_KEY_RE.match(key) else _toml_value(key)
            items.append(f"{name} = {_toml_value(item)}")
        return "{ " + ", ".join(items) + " }" if items else "{}"
    raise TypeError(f"cannot write {type(value).__name__} to TOML")


def dump_jobs(items: list[dict[str, Any]]) -> str:
    parts = [HEADER]
    for item in items:
        lines = ["", "[[job]]"]
        for key in _FIELDS:
            if key in item and item[key] is not None:
                lines.append(f"{key} = {_toml_value(item[key])}")
        parts.append("\n".join(lines) + "\n")
    return "".join(parts)


def load_items(paths: JobsPaths) -> list[dict[str, Any]]:
    """The ``[[job]]`` tables of the user's file, as written."""
    source = ensure_jobs_file(paths)
    if source is None or not source.exists():
        return []
    with source.open("rb") as handle:
        raw = tomllib.load(handle)
    return [dict(item) for item in raw.get("job") or []]


def save_items(paths: JobsPaths, items: list[dict[str, Any]]) -> None:
    """Validate ``items`` as the scheduler would and replace the file atomically."""
    text = dump_jobs(items)
    parse_jobs(tomllib.loads(text))  # never write a file the scheduler cannot read
    path = paths.jobs_file
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_text(path, text)


@contextmanager
def _edit_items(paths: JobsPaths) -> Iterator[list[dict[str, Any]]]:
    with wait_lock(paths.jobs_lock):
        items = load_items(paths)
        yield items
        save_items(paths, items)


def _index(items: list[dict[str, Any]], name: str) -> int:
    for i, item in enumerate(items):
        if item.get("name") == name:
            return i
    raise JobNotFoundError(f"no job named {name!r}", field="name")


# ── validation ───────────────────────────────────────────────────────


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _duration(value: Any, field: str, *, minimum: float = 0.0) -> str | int | float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise JobError(f"{field} must be a duration such as 90s, 30m, 2h or 1d", field=field)
    try:
        seconds = parse_duration(value.strip() if isinstance(value, str) else value)
    except ValueError as exc:
        raise JobError(f"{field}: {exc}", field=field) from None
    if seconds < minimum:
        raise JobError(f"{field} must be at least {int(minimum)} s", field=field)
    return value.strip() if isinstance(value, str) else value


def validate_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise JobError("name is required", field="name")
    name = name.strip()
    if not NAME_RE.match(name):
        raise JobError(
            "name must be a slug: letters, digits, '-', '_' or '.', starting with a letter "
            "or digit (at most 64 characters)",
            field="name",
        )
    if name.lower() in RESERVED_NAMES:
        raise JobError(f"{name!r} is a reserved name", field="name")
    return name


def build_item(spec: dict[str, Any], base: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge ``spec`` (API / CLI fields) into ``base`` (the job as written,
    None to create one) and validate it; returns the new ``[[job]]`` table.

    Blank / null ``description``, ``timeout``, ``max_delay``, ``cwd`` and
    ``env`` reset them to the default. Giving ``every`` or ``cron`` replaces
    the schedule: exactly one of them must be set.
    """
    if not isinstance(spec, dict):
        raise JobError("expected a JSON object")
    unknown = sorted(set(spec) - set(_FIELDS))
    if unknown:
        raise JobError(f"unknown field(s): {', '.join(unknown)}", field=unknown[0])
    item = dict(base or {})
    if base is None or "name" in spec:
        name = validate_name(spec.get("name"))
        if base is not None and name != base.get("name"):
            raise JobError("a job cannot be renamed; remove it and add a new one", field="name")
        item["name"] = name

    if "description" in spec:
        text = spec["description"]
        if text is not None and not isinstance(text, str):
            raise JobError("description must be a string", field="description")
        text = (text or "").strip()
        if len(text) > MAX_DESCRIPTION:
            raise JobError(f"description is longer than {MAX_DESCRIPTION} characters",
                           field="description")
        if text:
            item["description"] = text
        else:
            item.pop("description", None)

    if base is None or "command" in spec:
        command = spec.get("command")
        if isinstance(command, str):
            command = command.strip()
            if not command:
                raise JobError("command is required", field="command")
            old = (base or {}).get("command")
            if isinstance(old, list) and command == shlex.join(old):
                command = old  # unchanged argv list shown as text
        elif isinstance(command, list) and command and all(
            isinstance(c, str) and c for c in command
        ):
            command = list(command)
        else:
            raise JobError("command is required (a shell command line)", field="command")
        item["command"] = command

    if base is None or "every" in spec or "cron" in spec:
        every = spec.get("every")
        cron = spec.get("cron")
        has_every, has_cron = not _blank(every), not _blank(cron)
        if has_every == has_cron:
            raise JobError("set exactly one schedule: every (an interval) or cron",
                           field="every" if not has_cron else "cron")
        item.pop("every", None)
        item.pop("cron", None)
        if has_every:
            item["every"] = _duration(every, "every", minimum=MIN_INTERVAL)
        else:
            if not isinstance(cron, str):
                raise JobError("cron must be a string like \"30 7 * * *\"", field="cron")
            try:
                CronSpec.parse(cron)
            except ValueError as exc:
                raise JobError(f"cron: {exc}", field="cron") from None
            item["cron"] = " ".join(cron.split())

    if "timeout" in spec:
        timeout = spec["timeout"]
        if _blank(timeout):
            item.pop("timeout", None)  # default (1 h)
        elif _no_timeout(timeout):
            item["timeout"] = "0"
        else:
            item["timeout"] = _duration(timeout, "timeout")

    if "max_delay" in spec:
        delay = spec["max_delay"]
        if _blank(delay):
            item.pop("max_delay", None)
        else:
            item["max_delay"] = _duration(delay, "max_delay")

    if "require_ac" in spec:
        if spec["require_ac"] in (None, False):
            item.pop("require_ac", None)
        elif spec["require_ac"] is True:
            item["require_ac"] = True
        else:
            raise JobError("require_ac must be true or false", field="require_ac")

    if "catchup_before" in spec:
        clock = spec["catchup_before"]
        if _blank(clock):
            item.pop("catchup_before", None)
        else:
            try:
                item["catchup_before"] = parse_clock(clock)
            except ValueError as exc:
                raise JobError(str(exc), field="catchup_before") from None

    if "catchup_idle" in spec:
        idle = spec["catchup_idle"]
        if _blank(idle):
            item.pop("catchup_idle", None)
        else:
            item["catchup_idle"] = _duration(idle, "catchup_idle")

    if "cwd" in spec:
        cwd = spec["cwd"]
        if cwd is not None and not isinstance(cwd, str):
            raise JobError("cwd must be a string", field="cwd")
        if _blank(cwd):
            item.pop("cwd", None)
        else:
            item["cwd"] = cwd.strip()

    if "env" in spec:
        env = spec["env"]
        if env is None or env == {}:
            item.pop("env", None)
        elif not isinstance(env, dict) or not all(
            isinstance(k, str) and _ENV_NAME_RE.match(k) and isinstance(v, str)
            for k, v in env.items()
        ):
            raise JobError("env must map variable names to strings", field="env")
        else:
            item["env"] = dict(env)

    if "enabled" in spec:
        if not isinstance(spec["enabled"], bool):
            raise JobError("enabled must be true or false", field="enabled")
        item["enabled"] = spec["enabled"]
    elif base is None:
        item["enabled"] = True

    try:
        parse_job(item, where="job")
    except ValueError as exc:  # pragma: no cover - the checks above come first
        raise JobError(str(exc)) from None
    return item


# ── operations ───────────────────────────────────────────────────────


def _paths(paths: JobsPaths | None) -> JobsPaths:
    return paths or default_paths()


def get_job_row(paths: JobsPaths | None, name: str) -> dict[str, Any]:
    """``name``'s row as listed by ``GET /jobs`` / ``jobs list``."""
    paths = _paths(paths)
    job = get_job(paths, name)
    return describe_job(job, paths, load_state(paths).get(name) or {}, _now())


def get_job(paths: JobsPaths | None, name: str) -> Job:
    paths = _paths(paths)
    for job in read_jobs(paths):
        if job.name == name:
            return job
    raise JobNotFoundError(f"no job named {name!r}", field="name")


def list_jobs(paths: JobsPaths | None = None) -> list[dict[str, Any]]:
    from codeagents.jobs.runner import describe_jobs

    return describe_jobs(_paths(paths))


def add_job(paths: JobsPaths | None, spec: dict[str, Any]) -> dict[str, Any]:
    paths = _paths(paths)
    item = build_item(spec)
    with _edit_items(paths) as items:
        if any(str(i.get("name", "")).lower() == item["name"].lower() for i in items):
            raise JobConflictError(f"a job named {item['name']!r} already exists",
                                   field="name", code="job_exists")
        items.append(item)
    # A fresh job has no history, even if one with this name existed before.
    drop_state(paths, item["name"])
    _skip_past_slots(paths, item)
    return get_job_row(paths, item["name"])


def _skip_past_slots(paths: JobsPaths, item: dict[str, Any]) -> None:
    """A cron job that is new, rescheduled or switched back on starts with
    its next slot: the scheduler's catch-up is for runs missed while the Mac
    slept, not for slots from before the job (or this schedule) existed."""
    if item.get("cron") and item.get("enabled", True):
        update_state(paths, item["name"], last_scheduled=_iso(_now()))


def update_job(paths: JobsPaths | None, name: str, changes: dict[str, Any]) -> dict[str, Any]:
    paths = _paths(paths)
    with _edit_items(paths) as items:
        index = _index(items, name)
        old = items[index]
        items[index] = new = build_item(changes, old)
    rescheduled = (old.get("cron"), old.get("every")) != (new.get("cron"), new.get("every"))
    switched_on = not old.get("enabled", True) and new.get("enabled", True)
    if rescheduled or switched_on:
        _skip_past_slots(paths, new)
    return get_job_row(paths, name)


def set_enabled(paths: JobsPaths | None, name: str, enabled: bool) -> dict[str, Any]:
    return update_job(paths, name, {"enabled": bool(enabled)})


def is_running(paths: JobsPaths, name: str) -> bool:
    return is_locked(paths.job_lock(name))


def remove_job(paths: JobsPaths | None, name: str) -> None:
    """Remove ``name`` with its state and logs; refused while it runs."""
    paths = _paths(paths)
    with _edit_items(paths) as items:
        index = _index(items, name)
        if is_running(paths, name):
            raise JobConflictError(f"{name} is running; stop it first", code="job_running")
        del items[index]
    drop_state(paths, name)
    log = paths.log_file(name)
    for path in (log, log.with_suffix(".log.1"), paths.job_lock(name)):
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def start_job(paths: JobsPaths | None, name: str) -> dict[str, Any]:
    """Run ``name`` now, detached, through ``jobs exec`` and the job's lock —
    exactly like the scheduler, so it never runs twice at once. Works for
    disabled jobs too."""
    paths = _paths(paths)
    job = get_job(paths, name)
    try:
        pid = launch_detached(job, paths, last_started=_iso(_now()), last_status="started",
                              stop_requested=None)
    except LockBusyError:
        raise JobConflictError(f"{name} is already running", code="job_running") from None
    except OSError as exc:
        raise JobError(f"could not start {name}: {exc}", code="start_failed",
                       status=500) from None
    return {"job": name, "pid": pid}


def _signal(pid: int | None, sig: int, *, group: bool = False) -> None:
    if not pid or pid == os.getpid() or (group and pid == os.getpgrp()):
        return
    try:
        if group:
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _wait_unlocked(lock: Path, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not is_locked(lock):
            return True
        time.sleep(0.05)
    return not is_locked(lock)


def stop_job(paths: JobsPaths | None, name: str, *, timeout: float | None = None) -> dict[str, Any]:
    """Stop a running job: its whole process group gets SIGTERM, then SIGKILL;
    the run is recorded as ``stopped`` and the lock released.

    ``jobs exec`` (the lock holder) does the killing and records the outcome
    when it gets SIGTERM. If it does not let go in time it is killed too,
    together with the job's process group, and the outcome is recorded here.
    """
    paths = _paths(paths)
    get_job(paths, name)
    lock = paths.job_lock(name)
    if not is_locked(lock):
        raise JobConflictError(f"{name} is not running", code="job_not_running")
    timeout = STOP_GRACE + 10.0 if timeout is None else timeout
    update_state(paths, name, stop_requested=_iso(_now()))
    # A launcher that has just taken the lock writes the child's pid a few
    # milliseconds later.
    owner = None
    deadline = time.monotonic() + 2.0
    while owner is None and time.monotonic() < deadline and is_locked(lock):
        owner = lock_owner(lock)
        if owner is None:
            time.sleep(0.02)
    _signal(owner, signal.SIGTERM)
    if owner is None:  # unknown holder: stop the job's process group directly
        _signal((load_state(paths).get(name) or {}).get("child_pid"), signal.SIGTERM, group=True)
    forced = False
    if not _wait_unlocked(lock, timeout):
        forced = True
        _signal((load_state(paths).get(name) or {}).get("child_pid"), signal.SIGKILL, group=True)
        _signal(owner, signal.SIGKILL)
        if not _wait_unlocked(lock, 3.0):
            raise JobError(f"could not stop {name}: its lock is still held", code="stop_failed",
                           status=500)
    # ``jobs exec`` records the outcome (and clears child_pid) before it lets
    # go of the lock. No outcome: it died first — killed while still
    # starting up, or by the SIGKILL above. Finish the job's group here.
    entry = load_state(paths).get(name) or {}
    if entry.get("last_status") in {"started", "running"} or entry.get("child_pid"):
        if entry.get("child_pid"):
            _kill_group_pid(entry["child_pid"])
        update_state(paths, name, last_status="stopped", last_finished=_iso(_now()), pid=None,
                     child_pid=None, running_since=None, stop_requested=None,
                     increment=["runs"])
    return {"job": name, "stopped": True, "forced": forced}


def _kill_group_pid(pgid: int) -> None:
    """SIGTERM process group ``pgid``, SIGKILL whatever is left after the grace."""
    _signal(pgid, signal.SIGTERM, group=True)
    deadline = time.monotonic() + STOP_GRACE
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.05)
    _signal(pgid, signal.SIGKILL, group=True)


def job_log(paths: JobsPaths | None, name: str, lines: int = 200) -> dict[str, Any]:
    paths = _paths(paths)
    get_job(paths, name)
    lines = max(1, min(int(lines), MAX_LOG_LINES))
    return {
        "job": name,
        "log": tail_log(paths, name, lines),
        "path": str(paths.log_file(name)),
        "running": is_running(paths, name),
    }


__all__ = [
    "HEADER",
    "JobConflictError",
    "JobError",
    "JobNotFoundError",
    "add_job",
    "build_item",
    "dump_jobs",
    "get_job",
    "get_job_row",
    "job_log",
    "list_jobs",
    "load_items",
    "remove_job",
    "save_items",
    "set_enabled",
    "start_job",
    "stop_job",
    "update_job",
    "validate_name",
]
