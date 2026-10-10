"""Keep a laptop awake, on AC and cool enough for an overnight run.

On 2026-10-10 the closed-lid MacBook slept after thermal events and the runs
stalled for 8 hours. The nightly runner therefore holds a ``caffeinate``
assertion for its whole lifetime, refuses to start on battery, and between
tasks waits while ``pmset -g therm`` reports CPU throttling.

Everything degrades to "unknown" on machines without ``pmset`` (Linux CI).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Callable

Runner = Callable[..., subprocess.CompletedProcess]


@dataclass(frozen=True)
class PowerSource:
    # None when unknown (no pmset).
    on_ac: bool | None
    percent: int | None = None
    raw: str = ""


@dataclass(frozen=True)
class ThermalState:
    speed_limit: int | None = None
    scheduler_limit: int | None = None
    thermal_warning: int | None = None
    performance_warning: int | None = None
    raw: str = ""

    @property
    def throttled(self) -> bool:
        if self.speed_limit is not None and self.speed_limit < 100:
            return True
        if self.scheduler_limit is not None and self.scheduler_limit < 100:
            return True
        return _warning_active(self.thermal_warning) or _warning_active(self.performance_warning)

    def describe(self) -> str:
        parts = []
        if self.speed_limit is not None:
            parts.append(f"CPU_Speed_Limit={self.speed_limit}")
        if self.scheduler_limit is not None and self.scheduler_limit < 100:
            parts.append(f"CPU_Scheduler_Limit={self.scheduler_limit}")
        if self.thermal_warning is not None:
            parts.append(f"thermal warning level {self.thermal_warning}")
        if self.performance_warning is not None:
            parts.append(f"performance warning level {self.performance_warning}")
        return ", ".join(parts) or "no thermal data"


def _warning_active(level: int | None) -> bool:
    # IOKit levels: 0 normal, 255 unknown; anything else is a warning.
    return level is not None and level not in (0, 255)


def parse_pmset_batt(text: str) -> PowerSource:
    """``pmset -g batt``: "Now drawing from 'AC Power'" / "'Battery Power'"."""
    source = re.search(r"drawing from '([^']+)'", text)
    percent = re.search(r"(\d{1,3})%", text)
    on_ac = None
    if source:
        on_ac = "battery" not in source.group(1).lower()
    return PowerSource(on_ac=on_ac, percent=int(percent.group(1)) if percent else None, raw=text.strip())


def parse_pmset_therm(text: str) -> ThermalState:
    """``pmset -g therm``. Intel Macs report ``CPU_Speed_Limit = 100``;
    Apple Silicon usually only prints "No ... has been recorded" notes, plus
    a warning level line once one has been raised."""

    def last_int(pattern: str) -> int | None:
        values = re.findall(pattern, text, flags=re.IGNORECASE)
        return int(values[-1]) if values else None

    return ThermalState(
        speed_limit=last_int(r"CPU_Speed_Limit\s*=\s*(\d+)"),
        scheduler_limit=last_int(r"CPU_Scheduler_Limit\s*=\s*(\d+)"),
        thermal_warning=last_int(r"thermal\s+warning\s+level\s*(?:=|:|set\s+to)?\s*(\d+)"),
        performance_warning=last_int(r"performance\s+warning\s+level\s*(?:=|:|set\s+to)?\s*(\d+)"),
        raw=text.strip(),
    )


def _pmset(args: list[str], run: Runner) -> str | None:
    if shutil.which("pmset") is None and run is subprocess.run:
        return None
    try:
        proc = run(["pmset", *args], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout or ""


def read_power_source(run: Runner = subprocess.run) -> PowerSource:
    text = _pmset(["-g", "batt"], run)
    return PowerSource(on_ac=None) if text is None else parse_pmset_batt(text)


def read_thermal_state(run: Runner = subprocess.run) -> ThermalState:
    text = _pmset(["-g", "therm"], run)
    return ThermalState() if text is None else parse_pmset_therm(text)


def wait_until_cool(
    *,
    max_wait_seconds: float,
    poll_seconds: float = 60.0,
    read: Callable[[], ThermalState] = read_thermal_state,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
) -> float:
    """Block while the CPU is throttled, up to ``max_wait_seconds``; returns
    the seconds spent waiting (0 when it was cool already)."""
    started = clock()
    state = read()
    if not state.throttled:
        return 0.0
    log(f"thermal: throttled ({state.describe()}); pausing")
    while state.throttled:
        waited = clock() - started
        if waited >= max_wait_seconds:
            log(f"thermal: still throttled after {waited / 60:.0f} min; continuing anyway")
            break
        sleep(min(poll_seconds, max(max_wait_seconds - waited, 1.0)))
        state = read()
    waited = clock() - started
    if not state.throttled:
        log(f"thermal: cool again after {waited / 60:.1f} min")
    return round(waited, 1)


def start_caffeinate(pid: int | None = None) -> subprocess.Popen | None:
    """Hold idle (-i) and system (-s, on AC) sleep assertions until ``pid``
    exits. Returns the caffeinate process, or None when unavailable."""
    binary = shutil.which("caffeinate")
    if binary is None:
        return None
    try:
        return subprocess.Popen(
            [binary, "-i", "-s", "-w", str(pid or os.getpid())],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None
