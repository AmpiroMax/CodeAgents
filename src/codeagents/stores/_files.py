"""Shared file primitives for the document stores."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from dataclasses import fields
from functools import cache
from itertools import chain
from pathlib import Path
from typing import Any, TextIO, TypeVar

from codeagents.platform.fileio import replace_text

_Lock = TypeVar("_Lock")


def path_locks(factory: Callable[[], _Lock]) -> Callable[[Path], _Lock]:
    locks: dict[Path, _Lock] = {}
    guard = threading.Lock()

    def lock_for(path: Path) -> _Lock:
        with guard:
            lock = locks.get(path)
            if lock is None:
                lock = locks[path] = factory()
            return lock

    return lock_for


@cache
def _field_names(schema: type) -> tuple[str, ...]:
    return tuple(item.name for item in fields(schema))


def document_fields(value: Any, schema: type) -> dict[str, Any]:
    """Project declared dataclass fields in storage order, without deep-copying."""
    return {name: getattr(value, name) for name in _field_names(schema)}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    replace_text(path, json.dumps(value, ensure_ascii=False, indent=2))


def _legacy_line_blocks(stream: TextIO) -> Iterator[list[str]]:
    # Keep historical str.splitlines() semantics without retaining the log.
    while chunk := stream.read(256 * 1024):
        yield (chunk + stream.readline()).splitlines()


def iter_jsonl(path: Path, *, legacy_line_breaks: bool = False) -> Iterator[Any]:
    try:
        stream = path.open(encoding="utf-8")
    except FileNotFoundError:
        return
    with stream:
        lines = chain.from_iterable(_legacy_line_blocks(stream)) if legacy_line_breaks else stream
        for line in lines:
            if line := line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
