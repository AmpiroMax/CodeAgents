from __future__ import annotations

from typing import Any

from pydantic import Field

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
    filename = "service_requests.jsonl"
