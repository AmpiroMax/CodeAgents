"""Schedules for ``registry/jobs.toml``: intervals and 5-field cron.

``every = "30m"`` runs a job when that long has passed since its last start.
``cron = "30 7 * * *"`` (minute hour day-of-month month day-of-week, local
time) supports ``*``, lists, ranges, ``*/n`` / ``a-b/n`` steps, month and
weekday names, and ``@hourly`` / ``@daily`` / ``@weekly`` / ``@monthly``.
As in cron, when both day fields are restricted a day matching either one
fires.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(s|sec|m|min|h|hr|d|day|w)?s?\s*$", re.I)
_UNITS = {"s": 1, "sec": 1, "m": 60, "min": 60, "h": 3600, "hr": 3600, "d": 86400,
          "day": 86400, "w": 604800}
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_DAYS = {d: i for i, d in enumerate(["sun", "mon", "tue", "wed", "thu", "fri", "sat"])}
_ALIASES = {
    "@hourly": "0 * * * *",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@weekly": "0 0 * * 0",
    "@monthly": "0 0 1 * *",
}
# Look this far for the previous / next fire time (covers "Feb 29" crons).
_SEARCH_DAYS = 366 * 5


def parse_duration(value: str | int | float) -> float:
    """``"30m"`` / ``"2h"`` / ``"1d"`` / ``90`` (seconds) → seconds."""
    if isinstance(value, (int, float)):
        if value <= 0:
            raise ValueError("duration must be positive")
        return float(value)
    match = _DURATION_RE.match(str(value))
    if not match:
        raise ValueError(f"bad duration {value!r}: use e.g. 90s, 30m, 2h, 1d")
    amount = float(match.group(1)) * _UNITS[(match.group(2) or "s").lower()]
    if amount <= 0:
        raise ValueError("duration must be positive")
    return amount


def format_duration(seconds: float) -> str:
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size and seconds % size == 0:
            return f"{int(seconds // size)}{unit}"
    return f"{int(seconds)}s"


def _field(text: str, lo: int, hi: int, names: dict[str, int] | None = None) -> frozenset[int]:
    values: set[int] = set()
    for part in text.lower().split(","):
        if not part:
            raise ValueError("empty cron list item")
        step = 1
        if "/" in part:
            part, step_text = part.split("/", 1)
            step = int(step_text)
            if step <= 0:
                raise ValueError("cron step must be positive")
        if part == "*":
            start, end = lo, hi
        elif "-" in part:
            a, b = part.split("-", 1)
            start, end = _value(a, names), _value(b, names)
        else:
            start = _value(part, names)
            end = hi if step > 1 else start
        if not (lo <= start <= hi and lo <= end <= hi) or start > end:
            raise ValueError(f"cron value out of range {lo}-{hi}: {part}")
        values.update(range(start, end + 1, step))
    return frozenset(values)


def _value(text: str, names: dict[str, int] | None) -> int:
    if names and text[:3] in names:
        return names[text[:3]]
    return int(text)


@dataclass(frozen=True)
class CronSpec:
    expr: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]  # 0 = Sunday
    dom_any: bool
    dow_any: bool

    @classmethod
    def parse(cls, expr: str) -> "CronSpec":
        text = _ALIASES.get(expr.strip().lower(), expr.strip())
        parts = text.split()
        if len(parts) != 5:
            raise ValueError(f"cron needs 5 fields (min hour dom month dow): {expr!r}")
        # 7 is Sunday too.
        weekdays = frozenset(0 if d == 7 else d for d in _field(parts[4], 0, 7, _DAYS))
        return cls(
            expr=expr.strip(),
            minutes=_field(parts[0], 0, 59),
            hours=_field(parts[1], 0, 23),
            days=_field(parts[2], 1, 31),
            months=_field(parts[3], 1, 12, _MONTHS),
            weekdays=weekdays,
            dom_any=parts[2] == "*",
            dow_any=parts[4] == "*",
        )

    def day_matches(self, day: date) -> bool:
        if day.month not in self.months:
            return False
        dom = day.day in self.days
        dow = (day.isoweekday() % 7) in self.weekdays
        if self.dom_any and self.dow_any:
            return True
        if self.dom_any:
            return dow
        if self.dow_any:
            return dom
        return dom or dow

    def _times(self) -> list[tuple[int, int]]:
        return sorted((h, m) for h in self.hours for m in self.minutes)

    def prev(self, now: datetime) -> datetime | None:
        """Latest fire time ``<= now`` (seconds dropped)."""
        now = now.replace(second=0, microsecond=0)
        times = self._times()
        for offset in range(_SEARCH_DAYS):
            day = now.date() - timedelta(days=offset)
            if not self.day_matches(day):
                continue
            for h, m in reversed(times):
                candidate = datetime(day.year, day.month, day.day, h, m, tzinfo=now.tzinfo)
                if candidate <= now:
                    return candidate
        return None

    def next(self, now: datetime) -> datetime | None:
        """Earliest fire time ``> now``."""
        base = now.replace(second=0, microsecond=0)
        times = self._times()
        for offset in range(_SEARCH_DAYS):
            day = base.date() + timedelta(days=offset)
            if not self.day_matches(day):
                continue
            for h, m in times:
                candidate = datetime(day.year, day.month, day.day, h, m, tzinfo=now.tzinfo)
                if candidate > now:
                    return candidate
        return None


@dataclass(frozen=True)
class Schedule:
    every: float | None = None  # seconds
    cron: CronSpec | None = None

    @classmethod
    def parse(
        cls, *, every: str | int | float | None = None, cron: str | None = None
    ) -> "Schedule":
        if (every is None) == (cron is None):
            raise ValueError("set exactly one of `every` or `cron`")
        if every is not None:
            return cls(every=parse_duration(every))
        return cls(cron=CronSpec.parse(str(cron)))

    def describe(self) -> str:
        if self.every is not None:
            return f"every {format_duration(self.every)}"
        assert self.cron is not None
        return f"cron {self.cron.expr}"

    def next_after(self, last_start: datetime | None, now: datetime) -> datetime | None:
        if self.every is not None:
            if last_start is None:
                return now
            return max(now, last_start + timedelta(seconds=self.every))
        assert self.cron is not None
        return self.cron.next(now)


__all__ = ["CronSpec", "Schedule", "format_duration", "parse_duration"]
