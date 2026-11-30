"""Nightly regression suite: tasks, graders, the serial runner and best-of-n.

    codeagents bench nightly [--models ...] [--tasks ...] [--attempts N]

Task definitions live in ``bench/tasks/*.toml``; results go to
``bench_runs/<date>-nightly/``. See :mod:`codeagents.bench.nightly`.
"""


from dataclasses import asdict
from typing import Any, Self


class Record:
    """A benchmark dataclass whose public dictionary is a detached snapshot."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SavedRecord(Record):
    """A persisted record, tolerating fields written by newer versions."""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        return cls(**{key: value for key, value in data.items() if key in cls.__dataclass_fields__})
