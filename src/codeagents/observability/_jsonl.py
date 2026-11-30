"""Storage for append-only JSON Lines logs."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Generic, TypeVar
from uuid import uuid4

from pydantic import BaseModel, Field

from codeagents.core.config import PROJECT_ROOT


def append_line(path: Path, json_line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json_line if json_line.endswith("\n") else json_line + "\n")


class LogEntry(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


Entry = TypeVar("Entry", bound=LogEntry)


class JsonlLogger(Generic[Entry]):
    filename: str

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or PROJECT_ROOT / ".codeagents" / self.filename
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: Entry) -> None:
        append_line(self.path, entry.model_dump_json(exclude_none=True))

    def tail(self, limit: int = 50) -> list[dict[str, Any]]:
        try:
            with self.path.open("rb") as handle:
                end = handle.seek(0, os.SEEK_END)
                chunks: list[bytes] = []
                breaks = 0
                # One extra newline guarantees the first returned record is complete.
                while end and (limit <= 0 or breaks <= limit):
                    start = max(0, end - 65536)
                    handle.seek(start)
                    chunk = handle.read(end - start)
                    chunks.append(chunk)
                    breaks += chunk.count(b"\n")
                    end = start
        except FileNotFoundError:
            return []
        lines = b"".join(reversed(chunks)).splitlines()
        return [json.loads(line) for line in lines[-limit:]]
