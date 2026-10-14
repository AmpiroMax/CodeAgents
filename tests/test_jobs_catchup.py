"""Catch-up rules for the nightly benchmark.

2026-10-14: the Mac slept on battery through 02:00 and woke at 07:51; with
``max_delay = "3h"`` the run was recorded as missed (351 min late) and never
ran that day. Now a late run waits for AC power and starts before 09:00, or
later once the user has been idle a while, up to ``max_delay``.
"""

from __future__ import annotations

import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from codeagents.jobs import manage
from codeagents.jobs.runner import (
    Conditions,
    Job,
    JobsPaths,
    describe_jobs,
    evaluate,
    load_state,
    parse_hid_idle,
    parse_job,
    run_due,
    update_state,
)
from codeagents.jobs.schedule import Schedule

TZ = timezone(timedelta(hours=3))
ROOT = Path(__file__).resolve().parents[1]


def at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 10, day, hour, minute, tzinfo=TZ)


def _nightly(**kwargs) -> Job:
    fields = dict(
        name="nightly", command="true", schedule=Schedule.parse(cron="0 2 * * *"),
        max_delay=16 * 3600, require_ac=True, catchup_before="09:00", catchup_idle=30 * 60,
    )
    fields.update(kwargs)
    return Job(**fields)


def _cond(on_ac: bool | None = True, idle: float | None = 0.0) -> Conditions:
    return Conditions(on_ac=lambda: on_ac, idle_seconds=lambda: idle)


HANDLED = {"last_scheduled": at(13, 2).isoformat()}


def test_on_time_run_on_ac_starts() -> None:
    decision = evaluate(_nightly(), HANDLED, at(14, 2, 1), _cond())
    assert decision.due and decision.reason == "on time"


def test_on_battery_it_waits_instead_of_failing() -> None:
    decision = evaluate(_nightly(), HANDLED, at(14, 2, 5), _cond(on_ac=False))
    assert not decision.due and decision.missed is None and "battery" in decision.waiting
    # Unknown power source (no pmset): not a reason to wait.
    assert evaluate(_nightly(), HANDLED, at(14, 2, 5), _cond(on_ac=None)).due


def test_morning_wake_catches_up_before_nine() -> None:
    decision = evaluate(_nightly(), HANDLED, at(14, 7, 51), _cond(idle=0.0))
    assert decision.due and decision.reason == "catch-up" and decision.scheduled == at(14, 2)


def test_after_nine_it_waits_for_an_idle_user() -> None:
    busy = evaluate(_nightly(), HANDLED, at(14, 10, 15), _cond(idle=120.0))
    assert not busy.due and "idle 30m" in busy.waiting and "past 09:00" in busy.waiting
    away = evaluate(_nightly(), HANDLED, at(14, 13, 0), _cond(idle=45 * 60.0))
    assert away.due and away.reason == "catch-up"


def test_too_late_is_still_missed() -> None:
    decision = evaluate(_nightly(), HANDLED, at(14, 18, 30), _cond(idle=3600.0))
    assert not decision.due and decision.missed == at(14, 2)


def test_without_catchup_rules_a_late_run_starts_as_before() -> None:
    plain = _nightly(require_ac=False, catchup_before=None, catchup_idle=None)
    assert evaluate(plain, HANDLED, at(14, 10, 15), _cond(on_ac=False, idle=0.0)).due


def test_only_before_without_idle_rule() -> None:
    job = _nightly(catchup_idle=None)
    assert evaluate(job, HANDLED, at(14, 8, 59), _cond()).due
    late = evaluate(job, HANDLED, at(14, 9, 1), _cond())
    assert not late.due and late.waiting == "catch-up: only before 09:00"


def test_hid_idle_parsing() -> None:
    assert parse_hid_idle('    |   "HIDIdleTime" = 1803000000000\n') == 1803.0
    assert parse_hid_idle("nothing here") is None


def test_parse_job_validates_the_new_keys() -> None:
    base = {"name": "n", "command": "true", "cron": "0 2 * * *"}
    job = parse_job({**base, "require_ac": True, "catchup_before": "9:00", "catchup_idle": "30m"})
    assert job.require_ac and job.catchup_before == "09:00" and job.catchup_idle == 1800
    for bad in ({"catchup_before": "25:00"}, {"catchup_idle": "soon"}, {"require_ac": "yes"}):
        with pytest.raises(ValueError):
            parse_job({**base, **bad})


@pytest.fixture()
def paths(tmp_path: Path) -> JobsPaths:
    return JobsPaths(jobs_file=tmp_path / "jobs.toml", state_dir=tmp_path / "state", seed=None)


def test_run_due_records_the_wait_and_starts_later(paths: JobsPaths) -> None:
    manage.add_job(paths, {"name": "nightly", "command": "true", "cron": "0 2 * * *", "max_delay": "16h",
                           "require_ac": True, "catchup_before": "09:00", "catchup_idle": "30m"})
    update_state(paths, "nightly", last_scheduled=at(13, 2).isoformat())
    actions = run_due(paths, now=at(14, 10, 15), conditions=_cond(idle=60.0), dry_run=False,
                      spawn=lambda job, p, fd: 4242)
    assert actions == [{"job": "nightly", "action": "waiting", "reason": actions[0]["reason"]}]
    entry = load_state(paths)["nightly"]
    assert entry["waiting"].startswith("catch-up") and entry["last_scheduled"] == at(13, 2).isoformat()
    row = next(r for r in describe_jobs(paths, now=at(14, 10, 20)) if r["name"] == "nightly")
    assert row["waiting"] == entry["waiting"] and row["catchup_before"] == "09:00"
    assert row["catchup_idle"] == "30m" and row["require_ac"] is True
    # The user leaves: the next tick starts it and clears the wait.
    actions = run_due(paths, now=at(14, 12, 0), conditions=_cond(idle=40 * 60.0), spawn=lambda job, p, fd: 4242)
    assert actions[0]["action"] == "started" and actions[0]["reason"] == "catch-up"
    assert "waiting" not in load_state(paths)["nightly"]


def test_edits_keep_and_clear_the_new_keys(paths: JobsPaths) -> None:
    manage.add_job(paths, {"name": "n", "command": "true", "cron": "0 2 * * *",
                           "require_ac": True, "catchup_before": "08:30", "catchup_idle": "20m"})
    manage.update_job(paths, "n", {"description": "x"})  # an unrelated edit keeps them
    text = paths.jobs_file.read_text(encoding="utf-8")
    assert 'require_ac = true' in text and 'catchup_before = "08:30"' in text and 'catchup_idle = "20m"' in text
    manage.update_job(paths, "n", {"catchup_before": None, "catchup_idle": "", "require_ac": False})
    text = paths.jobs_file.read_text(encoding="utf-8")
    assert "catchup" not in text.split("[[job]]", 1)[1] and "require_ac" not in text.split("[[job]]", 1)[1]
    with pytest.raises(manage.JobError) as caught:
        manage.update_job(paths, "n", {"catchup_before": "late"})
    assert caught.value.field == "catchup_before"


def test_shipped_nightly_catches_up() -> None:
    with (ROOT / "registry" / "jobs.toml").open("rb") as handle:
        items = {item["name"]: item for item in tomllib.load(handle)["job"]}
    job = parse_job(items["nightly-regression"])
    assert job.require_ac and job.catchup_before == "09:00" and job.catchup_idle == 1800
    assert job.max_delay is not None and job.max_delay >= 12 * 3600
    # The 2026-10-14 morning: woke at 07:51 on AC → the run starts.
    decision = evaluate(job, HANDLED, at(14, 7, 51), _cond())
    assert decision.due and decision.reason == "catch-up"
