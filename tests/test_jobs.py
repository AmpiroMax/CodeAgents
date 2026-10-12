"""Scheduler: schedules, catch-up after sleep, locks, logs, launchd plist, CLI."""

from __future__ import annotations

import json
import plistlib
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from codeagents.jobs import launchd
from codeagents.jobs.runner import (
    Job,
    JobsPaths,
    command_argv,
    describe_jobs,
    evaluate,
    execute_job,
    load_jobs,
    load_state,
    run_due,
    update_state,
)
from codeagents.jobs.schedule import CronSpec, Schedule, parse_duration
from codeagents.platform.filelock import LockBusyError, try_lock

TZ = timezone(timedelta(hours=3))


def at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 10, day, hour, minute, tzinfo=TZ)


# ── schedules ────────────────────────────────────────────────────────


def test_parse_duration() -> None:
    assert parse_duration("30m") == 1800
    assert parse_duration("2h") == 7200
    assert parse_duration("1d") == 86400
    assert parse_duration("90s") == parse_duration(90) == 90
    assert parse_duration("0.5s") == 0.5
    for bad in ("soon", "-5m", "0"):
        with pytest.raises(ValueError):
            parse_duration(bad)


def test_cron_fields_and_prev_next() -> None:
    daily = CronSpec.parse("30 7 * * *")
    assert daily.prev(at(10, 9)) == at(10, 7, 30)
    assert daily.prev(at(10, 7, 30)) == at(10, 7, 30)
    assert daily.prev(at(10, 7, 29)) == at(9, 7, 30)
    assert daily.next(at(10, 7, 30)) == at(11, 7, 30)

    weekdays = CronSpec.parse("*/15 9-17 * * mon-fri")
    assert weekdays.next(at(10, 18)) == at(12, 9)  # Sat 10 Oct → Mon 12 Oct
    assert weekdays.prev(at(12, 9, 20)) == at(12, 9, 15)

    sunday = CronSpec.parse("0 2 * * 7")
    assert sunday.weekdays == frozenset({0})
    assert sunday.next(at(10, 0)) == at(11, 2)

    # Both day fields restricted: either matches (cron semantics).
    either = CronSpec.parse("0 0 1 * fri")
    assert either.next(at(10, 0)) == at(16, 0)
    assert CronSpec.parse("@daily").prev(at(10, 5)) == at(10, 0)
    for bad in ("* * *", "61 * * * *", "0 25 * * *", "*/0 * * * *"):
        with pytest.raises(ValueError):
            CronSpec.parse(bad)
    with pytest.raises(ValueError):
        Schedule.parse(every="5m", cron="* * * * *")


def _job(**kw) -> Job:
    base = {"name": "j", "command": "true", "schedule": Schedule.parse(every="30m")}
    base.update(kw)
    return Job(**base)


def test_interval_due_with_slack() -> None:
    job = _job()
    assert evaluate(job, {}, at(10, 12)).due
    last = {"last_started": at(10, 12).isoformat()}
    assert not evaluate(job, last, at(10, 12, 20)).due
    # launchd ticks every 15 min with jitter: 29.5 min later still counts.
    assert evaluate(job, last, at(10, 12, 29) + timedelta(seconds=30)).due


def test_cron_catch_up_after_sleep_and_max_delay() -> None:
    digest = _job(schedule=Schedule.parse(cron="30 7 * * *"), max_delay=12 * 3600)
    handled = {"last_scheduled": at(9, 7, 30).isoformat()}
    # Mac asleep 07:00-09:10: one catch-up run for the 07:30 slot.
    decision = evaluate(digest, handled, at(10, 9, 10))
    assert decision.due and decision.scheduled == at(10, 7, 30) and decision.reason == "catch-up"
    assert not evaluate(digest, {"last_scheduled": at(10, 7, 30).isoformat()}, at(10, 9, 30)).due
    # Asleep for three days: the missed runs coalesce into one.
    decision = evaluate(digest, handled, at(12, 8))
    assert decision.due and decision.scheduled == at(12, 7, 30)
    # Too late: recorded as missed instead of running at night.
    bench = _job(schedule=Schedule.parse(cron="0 2 * * *"), max_delay=3 * 3600)
    late = evaluate(bench, {"last_scheduled": at(9, 2).isoformat()}, at(10, 11))
    assert not late.due and late.missed == at(10, 2)


# ── running ──────────────────────────────────────────────────────────


@pytest.fixture()
def jobs_paths(tmp_path: Path) -> JobsPaths:
    return JobsPaths(jobs_file=tmp_path / "jobs.toml", state_dir=tmp_path / "state")


def _write(paths: JobsPaths, text: str) -> None:
    paths.jobs_file.write_text(text, encoding="utf-8")


def test_load_jobs_validation(jobs_paths: JobsPaths) -> None:
    _write(jobs_paths, '[[job]]\nname = "a"\ncommand = ["echo", "hi"]\ncron = "0 2 * * *"\n'
                       'timeout = "0"\nenabled = false\n')
    (job,) = load_jobs(jobs_paths.jobs_file)
    assert job.command == ("echo", "hi") and job.timeout is None and not job.enabled
    for body in ('[[job]]\nname = "a"\ncommand = "x"\n',  # no schedule
                 '[[job]]\nname = "a b"\ncommand = "x"\nevery = "1m"\n',
                 '[[job]]\nname = "a"\ncommand = "x"\nevery = "1m"\ncolor = "red"\n',
                 '[[job]]\nname = "a"\ncommand = 5\nevery = "1m"\n'):
        _write(jobs_paths, body)
        with pytest.raises(ValueError):
            load_jobs(jobs_paths.jobs_file)


def test_run_due_inline_writes_log_and_state(jobs_paths: JobsPaths) -> None:
    _write(jobs_paths, (
        '[[job]]\nname = "hello"\ncommand = "echo hello-$CODEAGENTS_JOB; exit 0"\nevery = "30m"\n'
        '[[job]]\nname = "broken"\ncommand = ["sh", "-c", "echo oops >&2; exit 3"]\nevery = "1h"\n'
        '[[job]]\nname = "off"\ncommand = "echo never"\nevery = "1m"\nenabled = false\n'
    ))
    actions = run_due(jobs_paths, wait=True)
    by_job = {a["job"]: a for a in actions}
    assert set(by_job) == {"hello", "broken"}
    assert by_job["hello"]["status"] == "ok" and by_job["broken"]["status"] == "failed"
    assert by_job["broken"]["exit_code"] == 3
    log = jobs_paths.log_file("hello").read_text()
    assert "hello-hello" in log and "=== ok (exit 0)" in log
    assert "oops" in jobs_paths.log_file("broken").read_text()
    state = load_state(jobs_paths)
    assert state["hello"]["runs"] == 1 and state["broken"]["failures"] == 1
    # Nothing is due right after.
    assert run_due(jobs_paths, wait=True) == []
    # --job + --force runs even a disabled job.
    forced = run_due(jobs_paths, wait=True, only=["off"], force=True)
    assert forced[0]["status"] == "ok"
    with pytest.raises(ValueError):
        run_due(jobs_paths, only=["nope"])
    rows = {r["name"]: r for r in describe_jobs(jobs_paths)}
    assert rows["hello"]["last_status"] == "ok" and rows["hello"]["next_run"]
    assert rows["off"]["next_run"] is None


def test_run_due_spawns_detached_and_respects_locks(jobs_paths: JobsPaths) -> None:
    _write(jobs_paths, '[[job]]\nname = "fetch"\ncommand = "true"\nevery = "30m"\n'
                       '[[job]]\nname = "bench"\ncommand = "true"\ncron = "0 2 * * *"\n'
                       'max_delay = "3h"\n')
    spawned = []
    now = at(10, 12)
    # The nightly slot (02:00) is 10 h old: recorded as missed, not run.
    with try_lock(jobs_paths.job_lock("fetch")):  # a previous fetch still running
        actions = run_due(jobs_paths, now=now, spawn=lambda job, p, fd: spawned.append(job.name) or 4242)
    assert {(a["job"], a["action"]) for a in actions} == {("fetch", "busy"), ("bench", "missed")}
    assert spawned == []
    actions = run_due(jobs_paths, now=now, spawn=lambda job, p, fd: spawned.append(job.name) or 4242)
    assert spawned == ["fetch"] and actions[0]["pid"] == 4242
    assert load_state(jobs_paths)["bench"]["last_status"] == "missed"
    assert run_due(jobs_paths, now=now + timedelta(minutes=10), dry_run=True) == []
    with try_lock(jobs_paths.run_lock):
        with pytest.raises(LockBusyError):
            run_due(jobs_paths, now=now)


def test_timeout_kills_the_process_group(jobs_paths: JobsPaths) -> None:
    job = _job(name="slow", command="sleep 30 & sleep 30", timeout=0.3)
    started = datetime.now()
    result = execute_job(job, jobs_paths)
    assert result["status"] == "timeout"
    assert (datetime.now() - started).total_seconds() < 15
    with try_lock(jobs_paths.job_lock("slow")):
        assert execute_job(job, jobs_paths)["status"] == "busy"


def test_update_state_merges_and_counts(jobs_paths: JobsPaths) -> None:
    update_state(jobs_paths, "a", last_status="ok", pid=1, increment=["runs"])
    entry = update_state(jobs_paths, "a", pid=None, increment=["runs"])
    assert entry == {"last_status": "ok", "runs": 2}


def test_codeagents_command_resolution(monkeypatch) -> None:
    job = _job(command="codeagents news fetch")
    argv = command_argv(job, {"PATH": "/nonexistent"})
    assert argv[:2] == ["/bin/sh", "-c"]
    assert argv[2].endswith("-m codeagents.cli news fetch")
    listed = command_argv(_job(command=("codeagents", "jobs", "list")), {"PATH": "/nonexistent"})
    assert listed[:3] == [sys.executable, "-m", "codeagents.cli"] and listed[3:] == ["jobs", "list"]


# ── launchd ──────────────────────────────────────────────────────────


def test_plist_and_install_uninstall(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(launchd.sys, "platform", "darwin")
    plist = launchd.build_plist(interval=900, python="/venv/bin/python", project_root=Path("/repo"))
    assert plist["ProgramArguments"] == ["/venv/bin/python", "-m", "codeagents.cli", "jobs", "run"]
    assert plist["StartInterval"] == 900 and plist["RunAtLoad"] and plist["AbandonProcessGroup"]
    assert plist["WorkingDirectory"] == "/repo"
    assert plist["EnvironmentVariables"]["PATH"].startswith("/venv/bin:")

    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    out = launchd.install(directory=tmp_path, run=fake_run, interval=600)
    path = tmp_path / "com.codeagents.jobs.plist"
    assert out == {"plist": str(path), "loaded": True}
    assert plistlib.loads(path.read_bytes())["StartInterval"] == 600
    assert calls[0][:2] == ["launchctl", "bootout"] and calls[1][:2] == ["launchctl", "bootstrap"]
    status = launchd.agent_status(directory=tmp_path, run=fake_run)
    assert status["installed"] and status["loaded"] and status["interval"] == 600

    removed = launchd.uninstall(directory=tmp_path, run=fake_run)
    assert removed["removed"] and not path.exists()
    with pytest.raises(ValueError):
        launchd.install(directory=tmp_path, run=fake_run, interval=10)


def test_install_falls_back_to_legacy_load(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(launchd.sys, "platform", "darwin")

    def fake_run(argv, **kw):
        code = 5 if argv[1] in {"bootstrap", "load"} else 0
        return subprocess.CompletedProcess(argv, code, "", "Bootstrap failed: 5")

    with pytest.raises(RuntimeError, match="could not load"):
        launchd.install(directory=tmp_path, run=fake_run)


# ── CLI ──────────────────────────────────────────────────────────────


def test_cli_jobs_list_and_run(jobs_paths: JobsPaths, monkeypatch, capsys) -> None:
    from codeagents.cli import main

    _write(jobs_paths, '[[job]]\nname = "hi"\ncommand = "echo hi"\nevery = "1h"\n')
    monkeypatch.setenv("CODEAGENTS_JOBS_FILE", str(jobs_paths.jobs_file))
    monkeypatch.setenv("CODEAGENTS_JOBS_DIR", str(jobs_paths.state_dir))
    monkeypatch.setattr(launchd, "launch_agents_dir", lambda: jobs_paths.state_dir / "la")

    monkeypatch.setattr(sys, "argv", ["codeagents", "jobs", "run", "--dry-run"])
    main()
    assert "hi: would_run" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["codeagents", "jobs", "run", "--wait"])
    main()
    assert "hi: ran" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["codeagents", "jobs", "list", "--json"])
    main()
    listed = json.loads(capsys.readouterr().out)
    assert listed["jobs"][0]["last_status"] == "ok"
    assert listed["launchd"]["installed"] is False
    monkeypatch.setattr(sys, "argv", ["codeagents", "jobs", "log", "hi"])
    main()
    assert "=== ok" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["codeagents", "jobs", "install", "--print"])
    main()
    assert "com.codeagents.jobs" in capsys.readouterr().out
