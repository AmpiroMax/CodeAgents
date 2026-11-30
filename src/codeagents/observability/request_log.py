from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field

from codeagents.core.config import PROJECT_ROOT
from codeagents.observability._jsonl import JsonlLogger, LogEntry


class ServiceRequestLogEntry(LogEntry):
    service: str
    path: str
    method: str
    payload: dict[str, Any] = Field(default_factory=dict)
    status: int | None = None
    error: str | None = None
    elapsed_ms: float | None = None


class ServiceRequestLogger(JsonlLogger[ServiceRequestLogEntry]):
    def __init__(self, path: Path | None = None) -> None:
        super().__init__(path or PROJECT_ROOT / ".codeagents" / "service_requests.jsonl")
