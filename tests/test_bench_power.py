"""Laptop safety for overnight runs: pmset parsing, thermal pauses, caffeinate."""

from __future__ import annotations

import subprocess

from codeagents.bench import power

BATT_AC = """Now drawing from 'AC Power'
 -InternalBattery-0 (id=46399587)	100%; charged; 0:00 remaining present: true
"""
BATT_BATTERY = """Now drawing from 'Battery Power'
 -InternalBattery-0 (id=46399587)	83%; discharging; 5:12 remaining present: true
"""
BATT_DESKTOP = "Now drawing from 'AC Power'\n"

THERM_APPLE_SILICON = """Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded
"""
THERM_INTEL_COOL = """Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
2026-10-10 03:12:44 +0300 CPU Power notify
	CPU_Scheduler_Limit 	= 100
	CPU_Available_CPUs 	= 16
	CPU_Speed_Limit 	= 100
"""
THERM_INTEL_THROTTLED = """Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
2026-10-10 03:12:44 +0300 CPU Power notify
	CPU_Scheduler_Limit 	= 100
	CPU_Available_CPUs 	= 16
	CPU_Speed_Limit 	= 100
2026-10-10 03:20:02 +0300 CPU Power notify
	CPU_Scheduler_Limit 	= 100
	CPU_Available_CPUs 	= 16
	CPU_Speed_Limit 	= 62
"""
THERM_WARNING = """Thermal Warning Level = 5
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded
"""


def test_parse_pmset_batt() -> None:
    assert power.parse_pmset_batt(BATT_AC).on_ac is True
    battery = power.parse_pmset_batt(BATT_BATTERY)
    assert battery.on_ac is False and battery.percent == 83
    desktop = power.parse_pmset_batt(BATT_DESKTOP)
    assert desktop.on_ac is True and desktop.percent is None
    assert power.parse_pmset_batt("").on_ac is None


def test_parse_pmset_therm() -> None:
    silicon = power.parse_pmset_therm(THERM_APPLE_SILICON)
    assert silicon.speed_limit is None and not silicon.throttled
    assert power.parse_pmset_therm(THERM_INTEL_COOL).throttled is False
    hot = power.parse_pmset_therm(THERM_INTEL_THROTTLED)
    assert hot.speed_limit == 62 and hot.throttled  # the latest notification wins
    warned = power.parse_pmset_therm(THERM_WARNING)
    assert warned.thermal_warning == 5 and warned.throttled
    assert "thermal warning level 5" in warned.describe()


def test_readers_use_pmset_and_degrade_without_it() -> None:
    def run(argv, **kwargs):
        assert argv[:2] == ["pmset", "-g"]
        text = BATT_BATTERY if argv[2] == "batt" else THERM_INTEL_THROTTLED
        return subprocess.CompletedProcess(argv, 0, stdout=text)

    assert power.read_power_source(run).on_ac is False
    assert power.read_thermal_state(run).speed_limit == 62

    def missing(argv, **kwargs):
        raise FileNotFoundError("pmset")

    assert power.read_power_source(missing).on_ac is None
    assert power.read_thermal_state(missing).throttled is False


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_wait_until_cool_pauses_while_throttled() -> None:
    clock = _Clock()
    states = iter(
        [power.parse_pmset_therm(THERM_INTEL_THROTTLED)] * 3 + [power.parse_pmset_therm(THERM_INTEL_COOL)]
    )
    logs: list[str] = []
    waited = power.wait_until_cool(
        max_wait_seconds=1800,
        poll_seconds=60,
        read=lambda: next(states),
        sleep=clock.sleep,
        clock=clock,
        log=logs.append,
    )
    assert waited == 180.0
    assert "CPU_Speed_Limit=62" in logs[0] and "cool again" in logs[-1]


def test_wait_until_cool_gives_up_after_max_wait() -> None:
    clock = _Clock()
    hot = power.parse_pmset_therm(THERM_WARNING)
    logs: list[str] = []
    waited = power.wait_until_cool(
        max_wait_seconds=300, poll_seconds=120, read=lambda: hot, sleep=clock.sleep, clock=clock, log=logs.append
    )
    assert waited == 300.0 and "continuing anyway" in logs[-1]


def test_wait_until_cool_returns_immediately_when_cool() -> None:
    assert power.wait_until_cool(max_wait_seconds=60, read=power.ThermalState, sleep=None, log=None) == 0.0


def test_start_caffeinate(monkeypatch) -> None:
    started: list[list[str]] = []

    class FakePopen:
        def __init__(self, argv, **kwargs):
            started.append(argv)

    monkeypatch.setattr(power.shutil, "which", lambda name: "/usr/bin/caffeinate")
    monkeypatch.setattr(power.subprocess, "Popen", FakePopen)
    assert power.start_caffeinate(4242) is not None
    assert started == [["/usr/bin/caffeinate", "-i", "-s", "-w", "4242"]]
    monkeypatch.setattr(power.shutil, "which", lambda name: None)
    assert power.start_caffeinate() is None
