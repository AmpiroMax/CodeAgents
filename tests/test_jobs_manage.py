"""User jobs file: seeding, validation, edit/remove, run now, stop, logs.

Run-now and stop use real ``codeagents jobs exec`` processes running short
shell jobs; nothing about processes or locks is mocked.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from codeagents.jobs import manage
from codeagents.jobs.manage import JobConflictError, JobError, JobNotFoundError
from codeagents.jobs.runner import (
    JobsPaths,
    default_paths,
    execute_job,
    find_job,
    load_state,
    read_jobs,
    run_due,
    update_state,
)
from codeagents.platform.filelock import is_locked

SEED = """\
# shipped default
[[job]]
name = "fetch"
description = "Fetch things"
command = "echo fetch"
every = "30m"
timeout = "20m"
enabled = false

[[job]]
name = "nightly"
command = ["echo", "night"]  # argv form
cron = "0 2 * * *"
max_delay = "3h"
"""


@pytest.fixture()
def paths(tmp_path: Path) -> JobsPaths:
    seed = tmp_path / "registry" / "jobs.toml"
    seed.parent.mkdir()
    seed.write_text(SEED, encoding="utf-8")
    return JobsPaths(jobs_file=tmp_path / "data" / "jobs.toml", state_dir=tmp_path / "data",
                     seed=seed)


def _wait(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Zombies of an exited group still answer; ask for live members.
    import psutil

    return any(
        p.info["status"] != psutil.STATUS_ZOMBIE
        for p in psutil.process_iter(["status"])
        if _pgid(p.pid) == pgid
    )


def _pgid(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except (ProcessLookupError, PermissionError):
        return None


# ── seeding / migration ──────────────────────────────────────────────


def test_default_paths_live_in_the_jobs_dir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CODEAGENTS_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.delenv("CODEAGENTS_JOBS_FILE", raising=False)
    monkeypatch.delenv("CODEAGENTS_JOBS_SEED", raising=False)
    paths = default_paths()
    assert paths.jobs_file == tmp_path / "jobs" / "jobs.toml"
    assert paths.seed is not None and paths.seed.parts[-2:] == ("registry", "jobs.toml")
    monkeypatch.setenv("CODEAGENTS_JOBS_FILE", str(tmp_path / "other.toml"))
    assert default_paths().jobs_file == tmp_path / "other.toml"


def test_seeded_from_the_shipped_file_with_its_enabled_flags(paths: JobsPaths) -> None:
    assert not paths.jobs_file.exists()
    jobs = {j.name: j for j in read_jobs(paths)}
    # Copied verbatim on first use: comments, flags and all.
    assert paths.jobs_file.read_text(encoding="utf-8") == SEED
    assert jobs["fetch"].enabled is False and jobs["nightly"].enabled is True
    rows = {r["name"]: r for r in manage.list_jobs(paths)}
    assert rows["fetch"]["status"] == "off" and rows["nightly"]["status"] == "never"
    assert rows["fetch"]["every"] == "30m" and rows["fetch"]["timeout"] == "20m"
    assert rows["nightly"]["cron"] == "0 2 * * *" and rows["nightly"]["max_delay"] == "3h"

    # Edits go to the user's file; the shipped default is never rewritten.
    before = paths.seed.read_bytes()
    manage.set_enabled(paths, "fetch", True)
    assert paths.seed.read_bytes() == before
    text = paths.jobs_file.read_text(encoding="utf-8")
    assert text.startswith(manage.HEADER)
    jobs = {j.name: j for j in read_jobs(paths)}
    assert jobs["fetch"].enabled and jobs["nightly"].enabled
    assert jobs["nightly"].command == ("echo", "night")  # argv list kept
    assert jobs["nightly"].max_delay == 3 * 3600

    # Once the user's file exists the default no longer matters.
    paths.seed.write_text(SEED.replace('name = "fetch"', 'name = "other"'), encoding="utf-8")
    assert {j.name for j in read_jobs(paths)} == {"fetch", "nightly"}


def test_shipped_registry_seeds_every_job_with_its_flag(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CODEAGENTS_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.delenv("CODEAGENTS_JOBS_FILE", raising=False)
    monkeypatch.delenv("CODEAGENTS_JOBS_SEED", raising=False)
    paths = default_paths()
    with paths.seed.open("rb") as handle:
        shipped = {item["name"]: item.get("enabled", True) for item in tomllib.load(handle)["job"]}
    assert {j.name: j.enabled for j in read_jobs(paths)} == shipped
    assert paths.jobs_file.exists()


def test_no_seed_means_no_jobs(tmp_path: Path) -> None:
    paths = JobsPaths(jobs_file=tmp_path / "jobs.toml", state_dir=tmp_path, seed=None)
    assert read_jobs(paths) == [] and manage.list_jobs(paths) == []
    manage.add_job(paths, {"name": "first", "command": "true", "every": "1h"})
    assert [j.name for j in read_jobs(paths)] == ["first"]


# ── validation ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("spec", "field"),
    [
        ({"command": "true", "every": "1h"}, "name"),
        ({"name": "a b", "command": "true", "every": "1h"}, "name"),
        ({"name": "-x", "command": "true", "every": "1h"}, "name"),
        ({"name": "../x", "command": "true", "every": "1h"}, "name"),
        ({"name": "scheduler", "command": "true", "every": "1h"}, "name"),
        ({"name": "x" * 65, "command": "true", "every": "1h"}, "name"),
        ({"name": "ok", "command": "  ", "every": "1h"}, "command"),
        ({"name": "ok", "every": "1h"}, "command"),
        ({"name": "ok", "command": 5, "every": "1h"}, "command"),
        ({"name": "ok", "command": "true"}, "every"),
        ({"name": "ok", "command": "true", "every": "1h", "cron": "0 2 * * *"}, "cron"),
        ({"name": "ok", "command": "true", "every": "soon"}, "every"),
        ({"name": "ok", "command": "true", "every": "30s"}, "every"),
        ({"name": "ok", "command": "true", "cron": "61 * * * *"}, "cron"),
        ({"name": "ok", "command": "true", "cron": "* * *"}, "cron"),
        ({"name": "ok", "command": "true", "every": "1h", "timeout": "forever"}, "timeout"),
        ({"name": "ok", "command": "true", "every": "1h", "max_delay": "-1h"}, "max_delay"),
        ({"name": "ok", "command": "true", "every": "1h", "enabled": "yes"}, "enabled"),
        ({"name": "ok", "command": "true", "every": "1h", "env": {"1BAD": "x"}}, "env"),
        ({"name": "ok", "command": "true", "every": "1h", "color": "red"}, "color"),
    ],
)
def test_create_validation(paths: JobsPaths, spec: dict, field: str) -> None:
    with pytest.raises(JobError) as info:
        manage.add_job(paths, spec)
    assert info.value.status == 400 and info.value.field == field
    assert info.value.payload()["field"] == field and info.value.message
    assert not paths.jobs_file.exists() or "ok" not in {j.name for j in read_jobs(paths)}


def test_create_writes_a_valid_job(paths: JobsPaths) -> None:
    row = manage.add_job(paths, {
        "name": "backup.daily",
        "description": "  Копия «проекта»  ",
        "command": 'tar czf /tmp/x.tgz "dir with spaces" && echo "done\\tok"',
        "cron": "30  7 * * mon-fri",
        "timeout": "0",
        "env": {"LANG": "ru_RU.UTF-8"},
    })
    assert row["status"] == "never" and row["enabled"] is True
    assert row["cron"] == "30 7 * * mon-fri" and row["timeout"] is None
    assert row["description"] == "Копия «проекта»"
    job = find_job(paths, "backup.daily")
    assert job is not None and job.timeout is None and job.env == {"LANG": "ru_RU.UTF-8"}
    assert job.command == 'tar czf /tmp/x.tgz "dir with spaces" && echo "done\\tok"'
    # Names are unique regardless of case (log files would collide on macOS).
    with pytest.raises(JobConflictError) as info:
        manage.add_job(paths, {"name": "Backup.Daily", "command": "true", "every": "1h"})
    assert info.value.status == 409 and info.value.code == "job_exists"
    assert info.value.field == "name"


def test_edit_enable_disable_and_remove(paths: JobsPaths) -> None:
    row = manage.update_job(paths, "fetch", {"description": "", "timeout": None})
    assert row["description"] == "" and row["timeout"] == "1h"  # back to the default
    assert row["every"] == "30m" and row["command"] == "echo fetch"  # untouched
    # Giving a cron replaces the interval.
    row = manage.update_job(paths, "fetch", {"every": None, "cron": "0 7 * * *"})
    assert row["cron"] == "0 7 * * *" and row["every"] is None
    with pytest.raises(JobError) as info:
        manage.update_job(paths, "fetch", {"every": "1h", "cron": "0 7 * * *"})
    assert info.value.field == "cron"
    # The argv list survives an edit that sends its text back unchanged.
    manage.update_job(paths, "nightly", {"command": "echo night", "description": "x"})
    assert find_job(paths, "nightly").command == ("echo", "night")
    manage.update_job(paths, "nightly", {"command": "echo day"})
    assert find_job(paths, "nightly").command == "echo day"
    with pytest.raises(JobError) as info:
        manage.update_job(paths, "nightly", {"name": "renamed"})
    assert info.value.field == "name"
    with pytest.raises(JobNotFoundError):
        manage.update_job(paths, "nope", {"enabled": True})

    assert manage.set_enabled(paths, "nightly", False)["status"] == "off"
    assert manage.set_enabled(paths, "nightly", True)["status"] == "never"

    update_state(paths, "nightly", last_status="ok", runs=3)
    paths.log_file("nightly").parent.mkdir(parents=True, exist_ok=True)
    paths.log_file("nightly").write_text("old run\n", encoding="utf-8")
    manage.remove_job(paths, "nightly")
    assert [j.name for j in read_jobs(paths)] == ["fetch"]
    assert "nightly" not in load_state(paths) and not paths.log_file("nightly").exists()
    with pytest.raises(JobNotFoundError):
        manage.remove_job(paths, "nightly")
    # A new job with an old name starts without history.
    manage.add_job(paths, {"name": "nightly", "command": "true", "every": "1h"})
    assert manage.get_job_row(paths, "nightly")["runs"] == 0


def test_new_rescheduled_or_reenabled_cron_jobs_wait_for_their_next_slot(paths: JobsPaths) -> None:
    """No catch-up run for a slot from before the job (or schedule) existed."""
    def due() -> set[str]:
        return {a["job"] for a in run_due(paths, dry_run=True)}

    now = datetime.now().astimezone()
    earlier = (now - timedelta(minutes=5)).replace(second=0, microsecond=0)
    cron = f"{earlier.minute} {earlier.hour} * * *"  # its latest slot was 5 min ago
    row = manage.add_job(paths, {"name": "daily", "command": "true", "cron": cron})
    assert "daily" not in due()
    assert datetime.fromisoformat(row["next_run"]) > now + timedelta(hours=23)

    manage.add_job(paths, {"name": "other", "command": "true", "cron": "0 0 1 1 *"})
    update_state(paths, "other", last_scheduled=(now - timedelta(days=400)).isoformat())
    manage.update_job(paths, "other", {"cron": cron})
    assert "other" not in due()

    manage.set_enabled(paths, "daily", False)
    update_state(paths, "daily", last_scheduled=(now - timedelta(days=2)).isoformat())
    manage.set_enabled(paths, "daily", True)
    assert "daily" not in due()
    # Interval jobs still start at the next tick, as before.
    manage.add_job(paths, {"name": "often", "command": "true", "every": "30m"})
    assert "often" in due()


# ── run now / stop / concurrency / logs ──────────────────────────────


def test_run_now_completes_and_logs(paths: JobsPaths) -> None:
    manage.add_job(paths, {"name": "hello", "command": "echo hello-$CODEAGENTS_JOB; exit 3",
                           "every": "1h", "enabled": False})
    out = manage.start_job(paths, "hello")  # disabled jobs can still be run by hand
    assert out["pid"] > 0
    assert _wait(lambda: load_state(paths).get("hello", {}).get("last_status") == "failed")
    row = manage.get_job_row(paths, "hello")
    assert row["status"] == "off" and row["last_status"] == "failed" and row["exit_code"] == 3
    assert row["last_started"] and row["last_finished"] and row["duration"] is not None
    assert not row["running"] and row["pid"] is None
    log = manage.job_log(paths, "hello", lines=2)
    assert log["log"].splitlines()[0] == "hello-hello"
    assert log["log"].splitlines()[1].startswith("=== failed (exit 3)")
    assert log["running"] is False
    with pytest.raises(JobNotFoundError):
        manage.job_log(paths, "nope")


def test_run_now_stop_and_no_concurrent_runs(paths: JobsPaths) -> None:
    manage.add_job(paths, {"name": "sleepy", "command": "echo up; sleep 30 & sleep 30",
                           "every": "1h"})
    manage.start_job(paths, "sleepy")
    lock = paths.job_lock("sleepy")
    # The lock is held from before the child starts: no window for a second run.
    assert is_locked(lock)
    with pytest.raises(JobConflictError) as info:
        manage.start_job(paths, "sleepy")
    assert info.value.code == "job_running" and info.value.status == 409
    # Neither the scheduler nor `jobs exec` starts it a second time.
    actions = run_due(paths, force=True, only=["sleepy"])
    assert actions == [{"job": "sleepy", "action": "busy", "reason": "still running"}]
    assert execute_job(find_job(paths, "sleepy"), paths)["status"] == "busy"
    with pytest.raises(JobConflictError):
        manage.remove_job(paths, "sleepy")

    assert _wait(lambda: load_state(paths)["sleepy"].get("child_pid"))
    row = manage.get_job_row(paths, "sleepy")
    assert row["status"] == "running" and row["running_since"]
    child = load_state(paths)["sleepy"]["child_pid"]
    assert row["pid"] != child and _group_alive(child)

    started = time.monotonic()
    out = manage.stop_job(paths, "sleepy")
    assert out == {"job": "sleepy", "stopped": True, "forced": False}
    assert time.monotonic() - started < 8
    assert not is_locked(lock)
    assert _wait(lambda: not _group_alive(child), 5)  # both sleeps, the whole group
    row = manage.get_job_row(paths, "sleepy")
    assert row["status"] == "stopped" and row["last_status"] == "stopped" and row["failures"] == 0
    assert "child_pid" not in load_state(paths)["sleepy"]
    assert "=== stopped" in manage.job_log(paths, "sleepy")["log"]
    with pytest.raises(JobConflictError) as info:
        manage.stop_job(paths, "sleepy")
    assert info.value.code == "job_not_running"
    manage.remove_job(paths, "sleepy")  # allowed once stopped


def test_stop_kills_a_holder_that_ignores_sigterm(paths: JobsPaths) -> None:
    """A stuck ``jobs exec``: the job's group and the holder get SIGKILL and
    the stop is recorded here."""
    manage.add_job(paths, {"name": "stuck", "command": "true", "every": "1h"})
    lock = paths.job_lock("stuck")
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import signal, sys, time\n"
         "from pathlib import Path\n"
         "from codeagents.platform.filelock import try_lock\n"
         "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
         "with try_lock(Path(sys.argv[1])):\n"
         "    print('held', flush=True)\n"
         "    time.sleep(60)\n",
         str(lock)],
        stdout=subprocess.PIPE, text=True,
    )
    job = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        update_state(paths, "stuck", last_status="running", child_pid=job.pid,
                     duration=2.5, exit_code=3)
        out = manage.stop_job(paths, "stuck", timeout=0.5)
        assert out["forced"] is True
        assert holder.wait(5) == -signal.SIGKILL
        assert job.wait(5) in (-signal.SIGKILL, -signal.SIGTERM)
        row = manage.get_job_row(paths, "stuck")
        assert (row["status"], row["duration"], row["exit_code"]) == ("stopped", 2.5, 3)
        assert row["runs"] == 1 and row["failures"] == 0
        assert not is_locked(lock)
    finally:
        for proc in (holder, job):
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def test_log_tail_lines(paths: JobsPaths) -> None:
    log = paths.log_file("fetch")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(f"line {n}\n" for n in range(500)), encoding="utf-8")
    assert manage.job_log(paths, "fetch", lines=3)["log"] == "line 497\nline 498\nline 499"
    assert len(manage.job_log(paths, "fetch", lines=10_000)["log"].splitlines()) == 500
    assert manage.job_log(paths, "fetch", lines=0)["log"] == "line 499"


# ── CLI ──────────────────────────────────────────────────────────────


def test_cli_add_edit_enable_start_stop_remove(paths: JobsPaths, monkeypatch, capsys) -> None:
    from codeagents.cli import main

    monkeypatch.setenv("CODEAGENTS_JOBS_FILE", str(paths.jobs_file))
    monkeypatch.setenv("CODEAGENTS_JOBS_DIR", str(paths.state_dir))
    monkeypatch.setenv("CODEAGENTS_JOBS_SEED", str(paths.seed))

    def run(*argv: str) -> str:
        monkeypatch.setattr(sys, "argv", ["codeagents", "jobs", *argv])
        main()
        return capsys.readouterr().out

    out = run("add", "nap", "-c", "sleep 30", "--every", "2h", "-d", "a nap",
              "--env", "A=1", "--disabled")
    assert "added nap" in out and "off" in out
    job = find_job(paths, "nap")
    assert job.env == {"A": "1"} and not job.enabled and job.schedule.every == 7200
    assert "cron 0 9 * * mon" in run("edit", "nap", "--cron", "0 9 * * mon", "--max-delay", "1h")
    assert find_job(paths, "nap").max_delay == 3600
    run("edit", "nap", "--max-delay", "none")
    assert find_job(paths, "nap").max_delay is None
    assert "never" in run("enable", "nap")
    assert "started nap" in run("start", "nap")
    assert is_locked(paths.job_lock("nap"))
    assert "stopped nap" in run("stop", "nap")
    assert manage.get_job_row(paths, "nap")["status"] == "stopped"
    assert "removed nap" in run("remove", "nap")
    assert find_job(paths, "nap") is None

    for argv, message in (
        (("add", "bad name", "-c", "true", "--every", "1h"), "name must be a slug"),
        (("add", "x", "-c", "true", "--every", "10s"), "every must be at least 60 s"),
        (("edit", "fetch"), "nothing to change"),
        (("stop", "fetch"), "fetch is not running"),
        (("remove", "nope"), "no job named 'nope'"),
    ):
        monkeypatch.setattr(sys, "argv", ["codeagents", "jobs", *argv])
        with pytest.raises(SystemExit) as info:
            main()
        assert info.value.code == 2
        assert message in capsys.readouterr().err
    assert "jobs file: " + str(paths.jobs_file) in run("list")
